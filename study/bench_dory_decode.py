"""Diagnose Dory's 1/2 draft with matched eager, fixed-shape and CUDA Graph decoders."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from bench_convergence_infra import ROOT, LIMIT, run_arm
from bench_draft_depth import order_for
from convergence_infra_engine import NativeRunner

MODEL = "dory1.0-4b-bf16"
OUT = ROOT / "results/dory_decode"


class FixedBank:
    """Same per-pass KV as the paper runner. Indices and causal mask live on device."""

    def __init__(self, cache, cap):
        self.runner = cache.runner
        self.depth = cache.depth
        self.banks = {
            key: bank.new_zeros(2, cap, *bank.shape[2:])
            for key, bank in cache.storage.items()
        }
        self.columns = torch.arange(cap, device="cuda")
        self.shapes = {}
        self.cap = cap

    def _write_prepared(self, layer, meta, k, v):
        visit = self.loop if layer in self.runner.core else 0
        self.k, self.v = self.banks[layer, visit].unbind(0)
        self.k.index_copy_(0, meta.position_ids, k)
        self.v.index_copy_(0, meta.position_ids, v)

    def _attend_prepared(self, layer, meta, q, window=None):
        # The complete protocol (including its budget) fits Dory's local window.
        assert window is None or self.cap <= window
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            self.k.transpose(0, 1).unsqueeze(0),
            self.v.transpose(0, 1).unsqueeze(0),
            attn_mask=meta.mask,
            enable_gqa=q.shape[1] != self.k.shape[1],
        )
        return out[0].transpose(0, 1)

    def forward(self, ids, pos):
        meta = SimpleNamespace(
            position_ids=pos, mask=self.columns[None, :] <= pos[:, None]
        )
        m = self.runner.model
        self.loop = 0
        h = m.prelude_prepared(ids, meta, self)
        for self.loop in range(self.depth):
            h, _ = m.recurrent_prepared(h, meta, self, compute_gate=False)
        return m.coda_prepared(h, meta, self).argmax(-1)

    def capture(self):
        for width in (1, 2):
            ids = torch.zeros(width, device="cuda", dtype=torch.long)
            pos = torch.arange(width, device="cuda")
            # Warm the same device kernels and cache paths before capture.
            self.forward(ids, pos)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                picks = self.forward(ids, pos)
            self.shapes[width] = ids, pos, picks, graph


class FixedStream:
    def __init__(self, runner, depth, cap):
        self.runner = runner
        self.depth = depth
        self.cap = cap
        self.end = 0

    def step(self, tokens, last=False):
        if not self.end:
            eager = self.runner.native.stream(self.depth, len(tokens), self.cap)
            result = eager.step(tokens, last=True)
            bank = self.runner.banks.get(self.depth)
            if bank is None:
                bank = self.runner.banks[self.depth] = FixedBank(
                    eager, self.runner.capacity
                )
                bank.capture()
            for key, pair in eager.storage.items():
                bank.banks[key][:, : len(tokens)].copy_(pair[:, : len(tokens)])
            self.bank = bank
        else:
            buf, pos, picks, graph = self.bank.shapes[len(tokens)]
            buf.copy_(torch.tensor(tokens, device="cuda"))
            pos.copy_(torch.arange(self.end, self.end + len(tokens), device="cuda"))
            if self.runner.mode == "graph":
                graph.replay()
                result = picks.tolist()
            else:
                result = self.bank.forward(buf, pos).tolist()
        self.end += len(tokens)
        return result[-1:] if last else result

    def finish_verify(self, missed):
        self.end -= int(missed)


class FixedRunner:
    def __init__(self, native, capacity):
        self.native, self.capacity = native, capacity
        self.banks = {}
        self.mode = "graph"

    def stream(self, depth, prompt_length, capacity):
        assert capacity <= self.capacity
        return FixedStream(self, depth, capacity)


class MLPReplay:
    """Capture only position-independent MLP sublayers, preserving native attention shapes."""

    def __init__(self, model):
        self.active = False
        for layer in model.backbone.layers:
            if not layer.is_attention:
                layer.forward = self.wrap(layer, model.config.d_model)

    def wrap(self, layer, width):
        original = layer.forward
        shapes = {}
        for n in (1, 2):
            buf = layer.mlp_alpha.new_zeros((n, width))
            original(buf, None, None, None)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = original(buf, None, None, None)
            shapes[n] = buf, output, graph

        def forward(hidden, position_ids, batch, cache):
            if not self.active or len(hidden) not in shapes:
                return original(hidden, position_ids, batch, cache)
            buf, output, graph = shapes[len(hidden)]
            buf.copy_(hidden)
            graph.replay()
            return output

        return forward


def profile_original(native, ids, speculative):
    """Separate replay for timings. Original step already synchronizes at text readout."""
    events = defaultdict(list)
    calls = defaultdict(list)

    def instrument_method(original, name):
        def measured(*args, **kwargs):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            result = original(*args, **kwargs)
            end.record()
            events[name].append((start, end))
            return result

        return measured

    original_stream = native.stream

    def stream(depth, prompt_length, capacity):
        cache = original_stream(depth, prompt_length, capacity)
        step = cache.step

        def record_step(tokens, *args, **kwargs):
            if not cache.end:
                return step(tokens, *args, **kwargs)
            role = (
                "draft" if depth == 1 else ("verify" if len(tokens) == 2 else "single")
            )
            with ExitStack() as ctx:
                for attr, name in (
                    ("prelude_prepared", "input"),
                    ("recurrent_prepared", "loop"),
                    ("coda_prepared", "output"),
                ):
                    original = getattr(native.model, attr)
                    ctx.enter_context(
                        patch.object(
                            native.model,
                            attr,
                            instrument_method(original, role + "_" + name),
                        )
                    )
                t = time.perf_counter()
                result = step(tokens, *args, **kwargs)
                calls[role].append((time.perf_counter() - t) * 1000)
            return result

        cache.step = record_step
        finish = cache.finish_verify

        def record_finish(missed):
            t = time.perf_counter()
            finish(missed)
            calls["rollback_or_commit"].append((time.perf_counter() - t) * 1000)

        cache.finish_verify = record_finish
        return cache

    with patch.object(native, "stream", stream):
        result = run_arm(native, ids, 2, 1, speculative, LIMIT)
    return dict(
        wall_ms={k: sum(v) for k, v in calls.items()},
        counts={k: len(v) for k, v in calls.items()},
        stage_ms={k: sum(a.elapsed_time(b) for a, b in v) for k, v in events.items()},
        tokens=result["tokens"],
    )


def prompts(dataset, tokenizer):
    if dataset == "gsm":
        proto = json.loads((ROOT / "results/draft_depth/protocol.json").read_text())
        fmt = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
        data = [
            json.loads(s)
            for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
        ]
        indices = [proto["warmup"], *proto["test"]]
        texts = [
            fmt["examples"] + fmt["template"].format(question=data[i]["question"])
            for i in indices
        ]
    else:
        proto = json.loads(
            (ROOT / "results/math_draft_transfer/protocol.json").read_text()
        )
        test, warm = proto["items"][:-1], proto["items"][-1]
        items = [warm, *test]
        indices = [r["id"] for r in items]
        texts = [proto["prompt_prefix"] + r["question_and_answer_cue"] for r in items]
    return [
        (i, tokenizer.encode(text, add_special_tokens=False).ids)
        for i, text in zip(indices, texts)
    ]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("dataset", choices=["gsm", "math"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--mlp-control", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = prompts(
        args.dataset, Tokenizer.from_file(str(args.weights / "tokenizer.json"))
    )
    native = NativeRunner(MODEL, args.weights)
    cap = max(len(ids) for _, ids in rows) + LIMIT + 2
    assert cap <= native.model.config.sliding_window
    fixed = FixedRunner(native, cap)
    arms = [
        "native_ar",
        "native_spec",
        "static_ar",
        "static_spec",
        "graph_ar",
        "graph_spec",
    ]
    if args.mlp_control:
        mlp = MLPReplay(native.model)
        arms = ["native_ar", "native_spec", "mlp_ar", "mlp_spec"]
    args.out.mkdir(parents=True, exist_ok=True)
    prefix = "mlp-" if args.mlp_control else ""
    path = args.out / f"{prefix}{args.dataset}-{args.shard}.jsonl"
    done = (
        {json.loads(s)["id"] for s in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    for j, (i, ids) in enumerate(rows, -1):
        if j >= 0 and (j % args.shards != args.shard or i in done):
            continue
        row = dict(
            id=i,
            prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            prompt_tokens=len(ids),
            capacity=cap,
            gpu=str(torch.cuda.get_device_properties(0).uuid),
            arms={},
            profile={},
        )
        for arm in order_for(arms, max(0, j) // args.shards, 3187):
            mode, decoding = arm.split("_")
            fixed.mode = mode
            if args.mlp_control:
                mlp.active = mode == "mlp"
            row["arms"][arm] = run_arm(
                native if mode in ("native", "mlp") else fixed,
                ids,
                2,
                1,
                decoding == "spec",
                6 if j < 0 else LIMIT,
            )
        for decoding in ("ar", "spec"):
            modes = ("native", "mlp") if args.mlp_control else ("static", "graph")
            eager, graph = (row["arms"][mode + "_" + decoding] for mode in modes)
            for key in ("tokens", "proposed", "accepted", "decode_loop_steps"):
                assert graph[key] == eager[key], (i, key, decoding)
            if not args.mlp_control and 0 <= j < 8:
                profile = profile_original(native, ids, decoding == "spec")
                assert (
                    profile.pop("tokens") == row["arms"]["native_" + decoding]["tokens"]
                )
                row["profile"][decoding] = profile
        if j >= 0:
            with path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(args.dataset, i, flush=True)


if __name__ == "__main__":
    main()
