"""Attribute eager E1 cost on identical prefixes and replay the original draft decisions."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import wraps
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from bench_wavefront import ROOT
from convergence_infra_engine import InklingRunner, NativeRunner
from loop_wavefront import decode_wavefront
from results.supplement_pipeline.before_batching.engine.wavefront_cache import (
    NativeWave,
    RowCache,
)
from results.supplement_pipeline.before_batching.engine.wavefront_inkling import (
    InklingWave,
)


class Timings:
    """Record stream-timeline intervals without a device barrier inside the measured call."""

    def __init__(self):
        self.events = defaultdict(list)

    def timed(self, label, fn, *args, **kwargs):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        value = fn(*args, **kwargs)
        end.record()
        self.events[label].append((begin, end))
        return value

    def wrap(self, label, fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            return self.timed(label, fn, *args, **kwargs)

        return wrapped

    def summary(self):
        torch.cuda.synchronize()
        return {
            key: {"calls": len(pairs), "ms": sum(a.elapsed_time(b) for a, b in pairs)}
            for key, pairs in self.events.items()
        }


def grouped_inkling(engine, live, rounds, positions, span):
    """Use released layers on batches that share the first-pass or later-pass branch."""
    for off in range(span):
        after = list(live)
        for later in (False, True):
            ix = [j for j, r in enumerate(rounds) if bool(r + off) == later]
            if not ix:
                continue
            engine.full.bind([rounds[j] + off for j in ix], [positions[j] for j in ix])

            def cat(k):
                return torch.cat([live[j][k] for j in ix])

            pre, base = cat(0), cat(1)
            prior = (cat(3), cat(2)) if later else None
            h, past = engine.layers(
                pre, base, engine.begin, engine.end, engine.full, prior
            )
            bank = past[..., base.size(-2) + 1 :, :]
            for row, j in enumerate(ix):
                after[j] = (*live[j][:2], h[row : row + 1], bank[row : row + 1])
        live = after
    return live


def nonpipe(runner, ids, T, draft, tokens, trace_core=False):
    cap = len(ids) + len(tokens) + 2
    target, proposer = (runner.stream(k, len(ids), cap) for k in (T, draft))
    assert target.step(ids, last=True)[0] == tokens[0]
    proposer.step(ids, last=True)
    if hasattr(target, "enable_rollback"):
        target.enable_rollback()
    clock = Timings()
    hooks = []
    if trace_core:
        bounds = (runner.cfg.loop_layer_index_start, runner.cfg.loop_layer_index_end)
        layers = runner.model.model.language_model.layers
        starts = []

        def enter_core(_layer, _args):
            starts.append(torch.cuda.Event(enable_timing=True))
            starts[-1].record()

        def leave_core(_layer, _args, _result):
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            clock.events["recurrent_layers"].append((starts.pop(), end))

        hooks = [
            layers[bounds[0]].register_forward_pre_hook(enter_core),
            layers[bounds[1] - 1].register_forward_hook(leave_core),
        ]
    pending = tokens[:1]
    i = 1
    hits = proposed = mismatches = steps = 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    while i < len(tokens):
        if i + 1 == len(tokens):
            value = clock.timed("target_1", target.step, tokens[i - 1 : i])
            mismatches += int(value[0] != tokens[i])
            steps += T
            break
        guess = clock.timed(
            "draft_" + str(len(pending)), proposer.step, pending, last=True
        )[0]
        verdict, bonus = clock.timed("target_2", target.step, [tokens[i - 1], guess])
        hit = guess == tokens[i]
        target.finish_verify(not hit)
        mismatches += int(verdict != tokens[i])
        if hit:
            mismatches += int(bonus != tokens[i + 1])
        pending = tokens[i : i + 1 + int(hit)]
        i += len(pending)
        proposed += 1
        hits += hit
        steps += draft + T
    torch.cuda.synchronize()
    wall = 1000 * (time.perf_counter() - start)
    for hook in hooks:
        hook.remove()
    return dict(
        ms=wall,
        stages=clock.summary(),
        accepted=hits,
        proposed=proposed,
        steps=steps,
        full_mismatches=mismatches,
    )


def pipeline(runner, ids, T, d, tokens, kind, guesses=None, kernel_sample=None):
    ink = isinstance(runner, InklingRunner)
    engine_type = InklingWave if ink else NativeWave
    if kind == "formal":
        from wavefront_cache import NativeWave as PackedNativeWave
        from wavefront_inkling import InklingWave as PackedInklingWave

        engine_type = PackedInklingWave if ink else PackedNativeWave
    engine = engine_type(runner, ids, T, d, len(ids) + len(tokens) + 2)
    assert engine.first == tokens[0]
    recorded, shallow_changes = [], 0
    events = Timings()
    active = Counter()
    with ExitStack() as stack:
        if kind == "formal" or (not ink and kind != "packed_norm"):
            stack.enter_context(engine.decode_context())
        if kind == "grouped_layers":
            engine.advance = lambda live, rounds, positions, span: grouped_inkling(
                engine, live, rounds, positions, span
            )
        if kind == "detail" and ink:
            for layer in engine.tm.layers[engine.begin : engine.end]:
                expert = layer.mlp.experts
                stack.enter_context(
                    patch.object(
                        expert, "forward", events.wrap("experts_all", expert.forward)
                    )
                )
            stack.enter_context(
                patch.object(
                    engine,
                    "before_experts",
                    events.wrap("before_experts_multirow", engine.before_experts),
                )
            )
        if kind == "detail" and not ink:
            for fn in ("_write_prepared", "_attend_prepared"):
                stack.enter_context(
                    patch.object(RowCache, fn, events.wrap(fn, getattr(RowCache, fn)))
                )
            for layer in engine.model.modules():
                if type(layer).__name__ == "RMSNorm":
                    stack.enter_context(
                        patch.object(
                            layer, "forward", events.wrap("rmsnorm", layer.forward)
                        )
                    )
        advance, top = engine.advance, engine.top

        def advance_timed(live, rounds, positions, span):
            n = len(live)
            active[n] += span
            if kernel_sample is not None and not kernel_sample and n == 3:
                activities = [
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
                with torch.profiler.profile(activities=activities) as capture:
                    value = advance(live, rounds, positions, span)
                    torch.cuda.synchronize()
                records = capture.events()
                device_records = [
                    e
                    for e in records
                    if e.device_type == torch.autograd.DeviceType.CUDA
                ]
                kernels = [
                    e
                    for e in device_records
                    if not e.name.lower().startswith(("memcpy", "memset"))
                ]
                kernel_sample.update(
                    width=n,
                    rounds=rounds,
                    positions=positions,
                    span=span,
                    device_kernels=len(kernels),
                    copies_and_memsets=len(device_records) - len(kernels),
                    runtime_launches=sum(
                        e.name.startswith(("cudaLaunchKernel", "cuLaunchKernel"))
                        for e in records
                    ),
                )
                return value
            return events.timed(f"advance_{n}", advance, live, rounds, positions, span)

        def top_timed(h, pos, shallow):
            nonlocal shallow_changes
            value = events.timed(
                "shallow_readout" if shallow else "full_readout", top, h, pos, shallow
            )
            if shallow:
                v = guesses[len(recorded)] if guesses is not None else value
                shallow_changes += int(v != value)
                recorded.append(v)
                return v
            return value

        engine.advance, engine.top = advance_timed, top_timed
        engine.start = events.wrap("prelude", engine.start)
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = decode_wavefront(
            engine, engine.first, T, d, len(tokens), lambda _: None, forced=tokens
        )
        torch.cuda.synchronize()
        wall = 1000 * (time.perf_counter() - start)
    if guesses is not None:
        assert guesses == recorded
    return dict(
        ms=wall,
        stages=events.summary(),
        steps=result["decode_loop_steps"],
        active_rounds=dict(active),
        full_mismatches=sum(a != b for a, b in zip(result["predictions"], tokens[1:])),
        changed_shallow=shallow_changes,
        accepted=result["accepted"],
        proposed=result["proposed"],
    ), recorded


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("weights", type=Path)
    ap.add_argument(
        "--results", type=Path, default=ROOT / "results/supplement_pipeline"
    )
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument(
        "--formal-kernels",
        action="store_true",
        help="Compare the current and archived engines at identical three-position inputs",
    )
    ap.add_argument("--inkling-stages-only", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    src = ROOT / "results/supplement_pipeline/before_batching/e1"
    rows = {
        r["id"]: r
        for f in src.glob(f"wave-{a.model}-test*.jsonl")
        for s in f.read_text().splitlines()
        if (r := json.loads(s))
    }
    protocol = json.loads((ROOT / "results/draft_depth/protocol.json").read_text())
    tmpl = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    data = [
        json.loads(s) for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    T = protocol["target"][a.model]
    ink = a.model.startswith(("inkling", "tml-"))
    runner = (InklingRunner if ink else NativeRunner)(a.model, a.weights)
    tk = Tokenizer.from_file(str(a.weights / "tokenizer.json"))
    old = json.loads(
        (
            ROOT / f"results/draft_depth/single-{a.model}-decode-selection.json"
        ).read_text()
    )["selected"]
    outfile = a.results / "cost" / f"{a.model}.jsonl"
    outfile.parent.mkdir(parents=True, exist_ok=True)
    done = (
        {json.loads(s)["id"] for s in outfile.read_text().splitlines()}
        if outfile.exists()
        else set()
    )

    def encode(i):
        ids = tk.encode(
            tmpl["examples"] + tmpl["template"].format(question=data[i]["question"]),
            add_special_tokens=False,
        ).ids
        if runner.bos is not None:
            ids = [runner.bos] + ids
        return ids

    control = (
        "grouped_layers"
        if ink
        else "packed_norm"
        if a.model in ("huginn-0125", "parcae-770m", "ouro-2.6b")
        else None
    )
    d = rows[protocol["test"][0]]["arms"]["pipeline"]["draft"]
    if a.formal_kernels:
        item = protocol["test"][0]
        ids, tokens = encode(item), rows[item]["arms"]["serial"]["tokens"]
        runner.seed(item, len(ids) + len(tokens) + 2)
        _, guesses = pipeline(runner, ids, T, d, tokens, "reference")
        traces = {}
        for mode in ("reference", "formal"):
            pipeline(runner, ids, T, d, tokens, mode, guesses)
            trace = {}
            pipeline(runner, ids, T, d, tokens, mode, guesses, kernel_sample=trace)
            if not trace:
                raise ValueError(
                    "The selected depth never reaches three live positions"
                )
            traces[mode] = trace
        assert all(
            traces["reference"][k] == traces["formal"][k]
            for k in ("width", "positions", "rounds", "span")
        )
        (a.results / "cost" / f"{a.model}-formal-kernels.json").write_text(
            json.dumps(dict(item=item, draft=d, trace=traces), indent=2) + "\n"
        )
        return
    if a.inkling_stages_only:
        if not ink:
            raise ValueError("Layer-boundary trace requires Inkling")
        comparisons = []
        for j, i in enumerate([protocol["test"][4], *protocol["test"][:4]], -1):
            ids = encode(i)
            tokens = rows[i]["arms"]["serial"]["tokens"]
            if j < 0:
                tokens = tokens[:6]
            runner.seed(i, len(ids) + len(tokens) + 2)
            _, guesses = pipeline(runner, ids, T, d, tokens, "reference")
            modes = ["nonpipe", "pipeline", "grouped_layers"]
            k = max(j, 0) % len(modes)
            record = {}
            for mode in modes[k:] + modes[:k]:
                if mode == "nonpipe":
                    stats = nonpipe(runner, ids, T, old, tokens, trace_core=True)
                    core = stats["stages"]["recurrent_layers"]["ms"]
                else:
                    stats, _ = pipeline(runner, ids, T, d, tokens, mode, guesses)
                    core = sum(
                        v["ms"]
                        for label, v in stats["stages"].items()
                        if label.startswith("advance_")
                    )
                record[mode] = dict(
                    ms=stats["ms"], core_ms=core, outside_core_ms=stats["ms"] - core
                )
            if j >= 0:
                comparisons.append(dict(item=i, tokens=len(tokens) - 1, arms=record))
        (a.results / "cost" / f"{a.model}-layer-times.json").write_text(
            json.dumps(comparisons, indent=2) + "\n"
        )
        return
    profile_ids = [] if a.gate_only else [protocol["test"][4], *protocol["test"][:4]]
    for j, i in enumerate(profile_ids, -1):
        if i in done:
            continue
        ids = encode(i)
        tokens = rows[i]["arms"]["serial"]["tokens"]
        if j < 0:
            tokens = tokens[:6]
        runner.seed(i, len(ids) + len(tokens) + 2)
        arms = {}
        if j % 2 == 0:
            arms["nonpipe"] = nonpipe(runner, ids, T, old, tokens)
        # One untimed reference pass freezes every shallow decision, including rejected descendants.
        _, guesses = pipeline(runner, ids, T, d, tokens, "reference")
        modes = ["pipeline"] + ([control] if control else [])
        for kind in modes[::-1] if j % 2 else modes:
            arms[kind], _ = pipeline(runner, ids, T, d, tokens, kind, guesses)
        if j % 2:
            arms["nonpipe"] = nonpipe(runner, ids, T, old, tokens)
        if j == 0:
            arms["detail"], _ = pipeline(runner, ids, T, d, tokens, "detail", guesses)
        if j >= 0:
            with outfile.open("a") as out:
                print(
                    json.dumps(
                        dict(
                            model=a.model,
                            id=i,
                            draft=d,
                            nonpipe_draft=old,
                            target=T,
                            decode_tokens=len(tokens) - 1,
                            arms=arms,
                        )
                    ),
                    file=out,
                )
            print(i, {k: round(v["ms"]) for k, v in arms.items()}, flush=True)

    if control:
        path = a.results / "cost" / f"{a.model}-control-check.json"
        gate = []
        checks = (src / f"wave-{a.model}-check.jsonl").read_text().splitlines()
        for line in checks:
            row = json.loads(line)
            i, gold = row["id"], row["forced"]
            ids = encode(i)
            cap = len(ids) + len(gold) + 2
            runner.seed(i, cap)
            engine = (InklingWave if ink else NativeWave)(runner, ids, T, d, cap)
            if ink:
                engine.advance = lambda live, rounds, positions, span: grouped_inkling(
                    engine, live, rounds, positions, span
                )
            trial = decode_wavefront(
                engine, engine.first, T, d, len(gold), lambda _: None, forced=gold
            )
            gate.append(
                dict(
                    id=i,
                    mismatch_positions=[
                        j + 1
                        for j, (x, y) in enumerate(
                            zip(trial["predictions"], row["serial"])
                        )
                        if x != y
                    ],
                    positions=len(row["serial"]),
                )
            )
            del engine
        path.write_text(
            json.dumps(dict(control=control, draft=d, checks=gate), indent=2) + "\n"
        )

        # Trace only the first three-position recurrence, outside every reported timing run.
        item = protocol["test"][0]
        ids, tokens = encode(item), rows[item]["arms"]["serial"]["tokens"]
        runner.seed(item, len(ids) + len(tokens) + 2)
        _, guesses = pipeline(runner, ids, T, d, tokens, "reference")
        trace = {}
        for mode in ["pipeline", control]:
            sample = {}
            pipeline(runner, ids, T, d, tokens, mode, guesses, kernel_sample=sample)
            trace[mode] = sample
        (a.results / "cost" / f"{a.model}-kernels.json").write_text(
            json.dumps(dict(item=item, trace=trace), indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
