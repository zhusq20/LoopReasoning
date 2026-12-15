"""Measure greedy loop-model serving with an exclusive single-GPU memory budget."""

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from convergence_infra_engine import NativeRunner, InklingRunner
from kv_rounds import ROOT, score, stop_reason
from ouro_serving import ServingDecode

GIB = 1 << 30
CAP = 128
ARMS = ("static", "full", "spec", "shared", "joint")
OUT = ROOT / "results/serving_budget"
SEEDS = (61201, 61202, 61203)


# (full passes, shared generated-KV pass). Ties use the earlier pass.
POLICY = {
    "ouro-1.4b": (4, 2),
    "ouro-2.6b": (4, 2),
    "dory1.0-4b-bf16": (2, 2),
    "parcae-770m": (8, 3),
    "huginn-0125": (32, 16),
    "inkling-2-mini": (3, 3),
    "inkling-2-mini-base": (3, 3),
    "tml-d24-varloop-research": (5, 3),
}


def device_use():
    free, total = torch.cuda.mem_get_info()
    return total - free


class Memory:
    def __init__(self):
        torch.cuda.reset_peak_memory_stats()
        self.outside_allocator = 0
        self.sample()

    def sample(self):
        self.outside_allocator = max(
            self.outside_allocator, device_use() - torch.cuda.memory_reserved()
        )

    def bound(self):
        self.sample()
        return self.outside_allocator + torch.cuda.max_memory_reserved()


class Workload:
    def __init__(self, weights, bos=None):
        data = [
            json.loads(s)
            for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
        ]
        protocol = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
        ids = json.loads(
            (ROOT / "results/terminal_kv/gsm128/protocol.json").read_text()
        )
        pool = ids["inherited"] + ids["additional"]
        self.held = json.loads(
            (ROOT / "results/batch_kv/confirmation_ids.json").read_text()
        )
        self.tune = random.Random(61200).sample(pool, 48)
        self.warm = next(i for i in pool if i not in self.tune)
        assert set(pool).isdisjoint(self.held) and len(set(self.held)) == 64
        self.tk = Tokenizer.from_file(str(weights / "tokenizer.json"))
        self.eos = {1} if weights.name == "parcae-770m" else set()
        for filename in ("config.json", "generation_config.json"):
            path = weights / filename
            if path.exists():
                value = json.loads(path.read_text()).get("eos_token_id")
                if value is not None:
                    self.eos.update(value if isinstance(value, list) else [value])
        im_end = self.tk.token_to_id("<|im_end|>")
        if im_end is not None:
            self.eos.add(im_end)
        self.prompts, self.gold = {}, {}
        for i in self.held + self.tune + [self.warm]:
            prompt = protocol["examples"] + protocol["template"].format(
                question=data[i]["question"]
            )
            self.prompts[i] = ([] if bos is None else [bos]) + self.tk.encode(
                prompt, add_special_tokens=False
            ).ids
            self.gold[i] = (
                data[i]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            )
        self.width = 384
        assert max(map(len, self.prompts.values())) <= self.width

    def measure(self, server, order, static, memory):
        # The graph and empty-slot storage are warm. Every measured admission
        # runs prompt inference anew, including the first and final cohorts.
        b = server.engine.b
        live = {}
        waiting = iter(order)
        done = []
        proposed = accepted = 0
        torch.cuda.synchronize()
        start = time.perf_counter()
        vacant = list(range(b))
        while vacant or live:
            for row in vacant:
                for item in waiting:
                    first = server.admit(row, self.prompts[item], item)
                    words = [first]
                    reason = stop_reason(self.tk, words, self.eos)
                    if reason:
                        done.append((item, words, reason))
                        continue
                    live[row] = (item, words)
                    break
            if not live:
                break
            picked, hits = server.replay()
            vacant = []
            for row, (item, words) in list(live.items()):
                if picked[row] < 0:
                    continue
                words.append(picked[row])
                if hits is not None:
                    proposed += 1
                    accepted += hits[row]
                reason = stop_reason(self.tk, words, self.eos)
                if reason or len(words) == CAP:
                    done.append((item, words, reason or "limit"))
                    del live[row]
                    vacant.append(row)
            if static:
                vacant = [] if live else list(range(b))
            if vacant:
                memory.sample()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        assert sorted(i for i, _, _ in done) == sorted(order)
        records = []
        for item, words, reason in done:
            answer = score(self.tk.decode(words, skip_special_tokens=False), reason)
            records.append(
                dict(
                    item=item,
                    tokens=words,
                    reason=reason,
                    answer=answer,
                    correct=answer == self.gold[item],
                )
            )
        emitted = sum(len(words) for _, words, _ in done)
        assert proposed == (emitted - len(done) if server.speculate else 0)
        return dict(
            seconds=seconds,
            tokens=emitted,
            requests=len(done),
            accepted=accepted,
            proposed=proposed,
            correct=sum(r["correct"] for r in records),
            order=order,
            finished=records,
        )


def release():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=POLICY)
    ap.add_argument("weights", type=Path)
    ap.add_argument("budget", type=int)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check", action="store_true")
    jobs = ap.add_mutually_exclusive_group()
    jobs.add_argument("--backlog", action="store_true")
    jobs.add_argument("--peak-backlog", action="store_true",
                      help="Search uncapped concurrency on continuously replenished queues.")
    jobs.add_argument("--static-ablations", action="store_true")
    jobs.add_argument(
        "--continuous-only",
        action="store_true",
        help="Run the four continuous configurations (default).",
    )
    jobs.add_argument(
        "--include-fixed-baseline",
        action="store_true",
        help="Reproduce the historical Ouro scheduling control.",
    )
    ap.add_argument(
        "--expanded-grid",
        action="store_true",
        help="Also time 24, 36 and 48 continuous slots. Store the extended experiment separately.",
    )
    a = ap.parse_args()
    if a.expanded_grid and (
        a.check or a.backlog or a.peak_backlog or a.static_ablations or a.include_fixed_baseline
    ):
        ap.error("--expanded-grid extends the continuous finite-queue experiment")
    torch.set_num_threads(1)
    limit = a.budget * GIB
    torch.cuda.init()
    idle = device_use()
    if idle > GIB:
        raise RuntimeError(f"GPU must be exclusive, already using {idle / GIB:.2f} GiB")
    # Reserve headroom for CUDA context, loaded kernels and library workspaces.
    torch.cuda.set_per_process_memory_fraction(
        (limit - idle - GIB // 2) / torch.cuda.get_device_properties(0).total_memory
    )
    mem = Memory()
    card = str(torch.cuda.get_device_properties(0).uuid)
    initial_grid = a.out / a.model / f"{a.budget}GiB"
    out = initial_grid / "expanded-grid" if a.expanded_grid else initial_grid
    if a.peak_backlog:
        out = a.out / "peak_backlog" / a.model / f"{a.budget}GiB"
    out.mkdir(parents=True, exist_ok=True)

    def write(path, row):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, separators=(",", ":")) + "\n")
        tmp.replace(path)

    ink = a.model.startswith(("inkling", "tml-"))
    try:
        runner = (InklingRunner if ink else NativeRunner)(a.model, a.weights)
    except torch.OutOfMemoryError:
        write(
            out / "load-oom.json",
            dict(
                model=a.model,
                gpu=card,
                budget_gib=a.budget,
                feasible=False,
                reason="allocator OOM loading checkpoint",
            ),
        )
        return
    depth, donor = POLICY[a.model]
    runner.broadcast_warmup = a.peak_backlog
    workload = Workload(a.weights, runner.bos)

    def build(arm, b):
        shared = arm.removeprefix("static-") in ("joint", "shared")
        speculate = arm.removeprefix("static-") in ("joint", "spec")
        arguments = (
            runner,
            workload.prompts[workload.warm],
            workload.warm,
            b,
            shared,
            speculate,
            workload.width,
            CAP,
        )
        if a.model.startswith("ouro"):
            return ServingDecode(*arguments)
        from recurrent_serving import RecurrentServing

        return RecurrentServing(*arguments, depth=depth, donor=donor)

    if a.check:
        if a.model.startswith("ouro"):
            from check_serving_budget import check
        else:
            from check_recurrent_serving import check

        extra = {"head": runner.model.logit_softcap} if ink else {}
        write(out / "check.json", check(build, workload, **extra))
        return

    # Calibrate the non-slot cost using the longest prefill and a captured
    # graph for each mode. The end-to-end measured bound decides feasibility.
    def measure(arm, b, order, name, calibration=False):
        path = out / f"{name}.json"
        if (
            a.expanded_grid
            and not path.exists()
            and (initial_grid / path.name).exists()
        ):
            earlier = json.loads((initial_grid / path.name).read_text())
            assert (
                earlier["gpu"] == card
                and earlier["arm"] == arm
                and earlier["order"] == order
            )
            if earlier["batch"] == b:
                write(path, earlier)
        if path.exists():
            row = json.loads(path.read_text())
            assert (row["arm"], row["batch"], row["order"], row["gpu"]) == (
                arm,
                b,
                order,
                card,
            )
            return row
        release()
        memory = Memory()
        try:
            server = build(arm, b)
            memory.sample()
            per_slot = server.engine.bytes // b
            longest = max(workload.prompts, key=lambda i: len(workload.prompts[i]))
            server.admit(0, workload.prompts[longest], longest)
            memory.sample()
            if calibration:
                record = {}
            elif a.backlog or a.peak_backlog:
                from serving_backlog import saturated_window

                options = {}
                if a.peak_backlog:
                    confirm = name.startswith("confirm-")
                    options = dict(min_ticks=128 if confirm else 64,
                                   min_completions=16 if confirm else 8,
                                   collect_answers=confirm)
                record = saturated_window(server, workload, order, memory, CAP, **options)
            else:
                record = workload.measure(
                    server, order, arm.startswith("static"), memory
                )
            peak = max(mem_load, memory.bound())
            row = dict(
                model=a.model,
                budget_gib=a.budget,
                gpu=card,
                arm=arm,
                batch=b,
                order=order,
                peak_bytes=peak,
                slot_bytes=per_slot,
                reserved_bytes=torch.cuda.max_memory_reserved(),
                outside_bytes=memory.outside_allocator,
                feasible=peak <= limit,
                **{k: v for k, v in record.items() if k != "order"},
            )
            del server
        except torch.OutOfMemoryError:
            row = dict(
                model=a.model,
                budget_gib=a.budget,
                gpu=card,
                arm=arm,
                batch=b,
                order=order,
                feasible=False,
                reason="allocator OOM",
            )
        write(path, row)
        print(
            name,
            b,
            row["feasible"],
            round(row.get("tokens", 0) / row.get("seconds", 1), 1),
            flush=True,
        )
        return row

    mem_load = mem.bound()
    if a.peak_backlog:
        from peak_serving_search import search

        for arm in ARMS[1:]:
            path = out / f"result-{arm}.json"
            if path.exists():
                assert json.loads(path.read_text())["gpu"] == card
                continue
            result = search(arm, workload, measure, limit, SEEDS[:2])
            write(path, dict(model=a.model, budget_gib=a.budget, arm=arm, gpu=card, **result))
        return
    if a.backlog:
        for rep, seed in enumerate(SEEDS[:2]):
            order = random.Random(seed).sample(workload.held, len(workload.held))
            sequence = ARMS[1:] if rep == 0 else ARMS[:0:-1]
            for arm in sequence:
                selected = json.loads((out / f"held-0-{arm}.json").read_text())
                row = measure(arm, selected["batch"], order, f"backlog-{rep}-{arm}")
                assert row["feasible"]
        return
    winners = {}
    arms = (
        ["static-spec", "static-shared", "static-joint"]
        if a.static_ablations
        else list(ARMS if a.include_fixed_baseline else ARMS[1:])
    )
    for arm in arms:
        probe = measure(arm, 1, [], f"probe-{arm}", calibration=True)
        if not probe["feasible"]:
            continue
        seats = (
            math.floor((limit - probe["peak_bytes"] - GIB * 0.5) / probe["slot_bytes"])
            + 1
        )
        sizes = sorted(
            {max(1, min(len(workload.tune), int(seats * f))) for f in (0.5, 0.75, 1.0)}
        )
        if a.expanded_grid:
            original_sizes = [
                int(f.stem.rsplit("-", 1)[1])
                for f in initial_grid.glob(f"tune-{arm}-*.json")
            ]
            sizes = sorted(set(sizes).union(original_sizes, (24, 36, 48)))
        results = [measure(arm, b, workload.tune, f"tune-{arm}-{b}") for b in sizes]
        candidates = [r for r in results if r["feasible"]]
        if not candidates:
            single = measure(arm, 1, workload.tune, f"tune-{arm}-1")
            if not single["feasible"]:
                continue
            candidates = [single]
        # When the largest nominated batch fails, locate and time the feasible
        # sizes near the boundary. A coarse stride can penalize the baseline.
        low = max(r["batch"] for r in candidates if r["feasible"])
        failures = [
            r["batch"] for r in results if not r["feasible"] and r["batch"] > low
        ]
        if failures:
            high = min(failures)
            while high - low > 1:
                b = (low + high) // 2
                trial = measure(arm, b, workload.tune, f"tune-{arm}-{b}")
                if trial["feasible"]:
                    low = b
                    candidates.append(trial)
                else:
                    high = b
        winner = max(
            (r for r in candidates if r["feasible"]),
            key=lambda r: r["tokens"] / r["seconds"],
        )
        winners[arm] = winner["batch"]
    arms = [arm for arm in arms if arm in winners]
    for rep, seed in enumerate(SEEDS):
        order = random.Random(seed).sample(workload.held, len(workload.held))
        sequence = arms if rep == 0 else arms[::-1] if rep == 1 else arms[2:] + arms[:2]
        for arm in sequence:
            row = measure(arm, winners[arm], order, f"held-{rep}-{arm}")
            if not row["feasible"]:
                raise RuntimeError(
                    f"Selected concurrency exceeded budget on holdout: {arm}, {rep}"
                )


if __name__ == "__main__":
    main()
