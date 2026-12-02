"""Measure IFM depth trajectories and single-position interventions on frozen short-answer prompts."""

import argparse
import contextlib
import gzip
import json
import math
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from xllm.modules import causal_attention
from xllm.paper_part1 import native_inference

from early_late_inputs import prompt
from ifm_loop_vs_depth import MODELS, XLLM_COMMIT

OUT = Path(__file__).resolve().parent / "results/early_late_loop"


def json_dump(file, obj):
    tmp = file.with_name(file.name + f".{os.getpid()}.tmp")
    with gzip.open(tmp, "wt") if file.suffix == ".gz" else tmp.open("w") as f:
        json.dump(obj, f, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    tmp.replace(file)


def write_array(path, arr):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.save(f, arr)
    tmp.replace(path)


def records(split):
    with (OUT / "inputs" / (split + ".jsonl")).open() as f:
        return list(map(json.loads, f))


def encode(tk, r, variant):
    p = prompt(r, variant)
    ids = tk.encode(p, True, False)
    full = tk.encode(p + " " + r["answer"], True, False)
    assert full[: len(ids)] == ids and len(full) > len(ids), r["id"]
    return ids, full[len(ids) :]


def array(x):
    return torch.tensor([x], dtype=torch.long, device="cuda")


def norm(x):
    return x.float().norm(dim=-1)


def geometry(prev, new, first):
    p, n, f = prev[0].float(), new[0].float(), first[0].float()
    d = n - p
    a, b, c, step = norm(p), norm(n), norm(f), norm(d)
    parallel = (p * d).sum(-1) / a
    cosine = (p * n).sum(-1) / (a * b)
    orth = norm(d - (parallel / a)[:, None] * p)
    values = torch.stack(
        [
            step,
            a,
            b,
            step / a,
            step / c,
            cosine.clamp(-1, 1).acos().rad2deg(),
            parallel,
            orth,
        ]
    )
    # First six summaries are whole-prompt quantiles, including its final position.
    vals = values[:, -1].tolist()
    return dict(
        zip(
            (
                "absolute",
                "before",
                "after",
                "relative",
                "fixed",
                "angle_deg",
                "parallel",
                "orthogonal",
            ),
            [v if math.isfinite(v) else None for v in vals],
        )
    ), {
        "step_quantiles": torch.quantile(
            step, torch.tensor([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0], device=p.device)
        ).tolist(),
        "positions": len(a),
        "zero_before": int((a == 0).sum()),
        "zero_after": int((b == 0).sum()),
        "zero_first": int((c == 0).sum()),
    }


@contextlib.contextmanager
def read_entropy(active):
    # Tap the native eager softmax before BF16 casting. All IFM heads are global and causal.
    original = causal_attention.F
    result = []

    def softmax(x, *args, **kwargs):
        prob = original.softmax(x, *args, **kwargs)
        n = prob.shape[-2]
        assert prob.shape[0] == 1 and n == prob.shape[-1] and n >= 2
        divisor = torch.arange(2, n + 1, device=x.device).float().log()
        h = torch.special.entr(prob[:, :, 1:]).sum(-1) / divisor
        result.append(torch.stack((h.mean(), h[:, :, -1].mean())))
        return prob

    if active:
        causal_attention.F = SimpleNamespace(softmax=softmax)
    try:
        yield result
    finally:
        causal_attention.F = original


class Runner:
    def __init__(self, artifact, fp32=False):
        self.name = artifact.name
        revision, digest = MODELS[self.name]
        assert (
            json.loads((artifact / "artifact_manifest.json").read_text())[
                "manifest_sha256"
            ]
            == digest
        )
        code = Path(native_inference.__file__).parent
        assert (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=code, text=True
            ).strip()
            == XLLM_COMMIT
        )
        self.m, self.tk, cfg = native_inference.load_native_model(artifact)
        if fp32:
            self.m.float()
            torch.backends.cuda.matmul.allow_tf32 = False
        for att in self.m.modules():
            if isinstance(att, causal_attention.CausalSoftmaxAttention):
                att.backend = None
        self.order = list(range(cfg.num_layers)) * cfg.loop_times
        if hasattr(self.m, "execution_schedule"):
            assert self.order == list(self.m.execution_schedule)
        self.span = 7 if self.name == "d28" else 28
        self.meta = dict(
            model=self.name,
            revision=revision,
            manifest_sha256=digest,
            xllm=XLLM_COMMIT,
            dtype=str(next(self.m.parameters()).dtype),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            layer_order=self.order,
            attention="xLLM eager causal",
            tf32=torch.backends.cuda.matmul.allow_tf32,
        )

    def forward(
        self, tokens, depth=None, cache=None, new_cache=False, patch=None, observe=None
    ):
        order = self.order if depth is None else self.order[:depth]
        start = 0 if cache is None else cache[0][2]
        h = self.m.embed(tokens)
        freqs = self.m.rope.get_freqs_cis(start, start + tokens.shape[1], h.device)
        updated = []
        for i, physical in enumerate(order):
            kv = (
                cache[i]
                if cache is not None
                else ((None, None, 0) if new_cache else None)
            )
            prev = h
            h, _, kv = self.m.layers[physical](h, freqs, cache=kv)
            if patch and i + 1 == patch[0]:
                pos, delta = patch[1:]
                h = h.clone()
                h[:, pos] = (h[:, pos].float() - delta).to(h.dtype)
            if observe is not None:
                observe(i + 1, prev, h)
            if kv is not None:
                updated.append(kv)
        return h, updated

    def head(self, h):
        return self.m.output(h, None, None)

    def trace(self, ids, gold, capture, entropy, native_check):
        states, moves, layer_steps, sections, position_stats = [], [], [], {}, {}

        def observe(depth, prev, h):
            if capture:
                states.append(h[0, -1].detach().clone())
            layer_steps.append(norm(h[0, -1].float() - prev[0, -1].float()))
            if depth == 1:
                sections[0] = prev
            if depth % self.span == 0:
                sections[depth] = h

        x = array(ids)
        with read_entropy(entropy) as ent:
            h, _ = self.forward(x, observe=observe)
        depth_end = len(self.order)
        diag = {}
        for depth in range(self.span, depth_end + 1, self.span):
            previous = sections[depth - self.span]
            obj, pos = geometry(previous, sections[depth], sections[self.span])
            obj["depth"] = depth
            obj["path_length"] = float(
                torch.stack(layer_steps[depth - self.span : depth]).sum()
            )
            moves.append(obj)
            position_stats[depth] = pos
            z = self.head(sections[depth][:, -1:])[0, 0]
            diag[depth] = first_read(z, gold[0])
        item = dict(
            movement=moves,
            position_stats=position_stats,
            layer_steps=torch.stack(layer_steps).tolist(),
            readout=diag,
            entropy=torch.stack(ent).tolist() if ent else [],
        )
        if native_check:
            seen = []
            handles = [
                layer.register_forward_pre_hook(lambda m, a, i=i: seen.append(i))
                for i, layer in enumerate(self.m.layers)
            ]
            try:
                ref = self.m(x, multi_segments=False)[0][:, -1]
            finally:
                for handle in handles:
                    handle.remove()
            assert seen == self.order
            # Match the shape of the official output projection for the strict equality check.
            err = float((ref - self.head(h)[:, -1]).abs().max())
            item["native_max_logit_error"] = err
            assert err == 0, err
        return item, sections, states

    def full_score(self, ids, gold, patch=None, depth=None):
        pos = len(ids) - 1
        h, _ = self.forward(array(ids + gold[:-1]), depth=depth, patch=patch)
        z = self.head(h[:, pos:])[0]
        idx = torch.tensor(gold, device=z.device)
        return z.log_softmax(-1).gather(1, idx[:, None])[:, 0], z

    def cached_score(self, ids, gold, patch=None, depth=None):
        h, cache = self.forward(array(ids), depth, new_cache=True, patch=patch)
        logits = [self.head(h[:, -1:])[0, 0]]
        for token in gold[:-1]:
            h, cache = self.forward(array([token]), depth, cache=cache)
            logits.append(self.head(h)[0, 0])
        z = torch.stack(logits)
        idx = torch.tensor(gold, device=z.device)
        return z.log_softmax(-1).gather(1, idx[:, None])[:, 0], z


def first_read(z, gold):
    indices = z.topk(2).values
    return dict(
        top=int(z.argmax()),
        gold=gold,
        margin=float(indices[0] - indices[1]),
        gold_probability=float(z.softmax(-1)[gold]),
    )


def audit(runner, ids, gold, sections, pair):
    E, L = runner.span * 2, len(runner.order)
    deltas = {}
    for d in (E, L):
        deltas[d] = (
            sections[d][0, -1].float() - sections[d - runner.span][0, -1].float()
        )
    base = float(norm(sections[runner.span][0, -1]))
    rel = min(float(norm(v)) for v in deltas.values()) / base if base else None
    if pair is not None and rel is not None:
        rel = min(rel, pair)
    eta = 0.5 * rel * base if rel is not None else 0.0
    native, native_z = runner.full_score(ids, gold)
    runs = {}
    for label, d, write in [
        ("normal", E, None),
        ("zero_E", E, deltas[E] * 0),
        ("zero_L", L, deltas[L] * 0),
        *(
            (f"equal_{k}", d, v * (eta / float(norm(v))) if float(norm(v)) else v * 0)
            for k, d, v in (("E", E, deltas[E]), ("L", L, deltas[L]))
        ),
    ]:
        patch = (d, len(ids) - 1, write) if write is not None else None
        full, z = runner.full_score(ids, gold, patch) if patch else (native, native_z)
        cached, zc = runner.cached_score(ids, gold, patch)
        zero_err = (
            float((z - native_z).abs().max()) if label.startswith("zero") else None
        )
        if zero_err is not None:
            assert zero_err == 0
        runs[label] = dict(
            full_S=float(full.mean()),
            cached_S=float(cached.mean()),
            max_logit_diff=float((z - zc).abs().max()),
            zero_full_logit_error=zero_err,
            max_gold_logprob_diff=float((full - cached).abs().max()),
            token_argmax_equal=(z.argmax(-1) == zc.argmax(-1)).tolist(),
            actual_write=float(
                norm(
                    (sections[d][0, -1].float() - write).to(sections[d].dtype).float()
                    - sections[d][0, -1].float()
                )
            )
            if write is not None
            else 0.0,
        )
    return dict(relative_min=rel, eta=eta, runs=runs)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    runner = Runner(a.artifacts / a.model, a.fp32)
    part = (
        OUT
        / a.split
        / a.model
        / (
            a.phase
            + ("_fp32" if a.fp32 else "")
            + ("_" + a.variant if a.variant != "normal" else "")
        )
    )
    part.mkdir(parents=True, exist_ok=True)
    json_dump(part / "metadata.json", runner.meta)
    rows = records(a.split)
    if a.fp32 and a.split == "eval":
        from early_late_loop_data import rank

        rows = sorted(
            (r for r in rows if r["micro"]), key=lambda r: rank("micro", r["id"])
        )[:128]
    if a.dataset:
        rows = [r for r in rows if r["dataset"] == a.dataset]
    for index, r in enumerate(rows):
        if index % a.shards != a.shard or (a.limit is not None and index >= a.limit):
            continue
        key = r["id"]
        dest = part / (key + ".json.gz")
        if dest.exists():
            continue
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        ids, target = encode(runner.tk, r, a.variant)
        if a.variant != "normal":
            states = []

            def observe(depth, prev, h):
                states.append(h[0, -1].clone())

            runner.forward(array(ids), observe=observe)
            item, sections = {}, {}
        else:
            item, sections, states = runner.trace(
                ids,
                target,
                r["dataset"] != "GSM8K",
                r["dataset"] != "GSM8K",
                a.split == "pilot",
            )
        if a.phase == "audit":
            peer = (
                a.peer
                / a.split
                / ("d112" if a.model == "ouro" else "ouro")
                / "trace"
                / (key + ".json.gz")
            )
            with gzip.open(peer, "rt") as f:
                moves = json.load(f)["movement"]
            peer_min = min(moves[1]["fixed"], moves[-1]["fixed"])
            item["audit"] = audit(runner, ids, target, sections, peer_min)
        if states:
            arr = (
                torch.stack(states)
                .float()
                .cpu()
                .numpy()
                .astype(np.float32 if a.fp32 else np.float16)
            )
            write_array(part / (key + ".npy"), arr)
        torch.cuda.synchronize()
        item.update(
            id=key,
            dataset=r["dataset"],
            group=r["group"],
            prompt_ids=ids,
            gold_ids=target,
            seconds=time.perf_counter() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        json_dump(dest, item)
        if index // a.shards % 32 == 0:
            print(a.model, a.phase, index, key, item["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("artifacts", type=Path)
    p.add_argument("split", choices=["pilot", "train", "validation", "eval"])
    p.add_argument("phase", choices=["trace", "audit"])
    p.add_argument("--peer", type=Path, default=OUT)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--dataset")
    p.add_argument("--limit", type=int)
    p.add_argument("--fp32", action="store_true")
    p.add_argument(
        "--variant", choices=["normal", "reverse", "no_question"], default="normal"
    )
    run(p.parse_args())
