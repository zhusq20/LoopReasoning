"""Paired continuation of a fixed-eight-loop IFM model, varying depth and backward window."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from real_loop_corpus import BATCH, LENGTH, STEPS, corpus_windows
from real_loop_paths import ROOT
from xllm.modules.causal_attention import CausalSoftmaxAttention
from xllm.paper_part1.native_inference import load_native_model

OUT = ROOT / "results" / "pretraining_depth_window"
WIKI = ROOT.parent.parent / "LoopKnowledge/data/wikitext/wikitext-103-raw-v1/train-00000-of-00002.parquet"
DEPTHS = (4, 8, 12, 16, 32)


def start(model, tokens):
    x, _, _, ctx = model._begin_forward(tokens, False, None, None, None, False, True, None)
    fixed = model._recurrence_input(model._run_layers(range(model.loop_start_layer), x, ctx))
    return fixed, model.initialize_recurrent_state(fixed), ctx


def update(model, state, fixed, ctx):
    return model._recur(state, fixed, model.loop_start_layer, model.loop_end_layers, ctx)


def readout(model, state, ctx, ends=None):
    head = model._run_layers(range(model.loop_end_layers, model.num_layers), state, ctx)
    if ends is not None:
        head = head[torch.arange(len(ends), device=head.device), ends][:, None]
    return model._finish_forward(head, None, None)


def exams(tokenizer):
    items = []
    for filename in ("pilot", "natural_chains"):
        for line in (ROOT / "data" / (filename + ".jsonl")).read_text().splitlines():
            r = json.loads(line)
            task = r.get("arm", r["task"])
            if task not in ("arc", "composed", "bridge_given"):
                continue
            encode = lambda s: tokenizer.encode(s, bos=True, eos=False)
            ids = encode(r["prompt"])
            letters = []
            for c in "ABCDE"[:len(r["options"])]:
                joined = encode(r["prompt"] + " " + c)
                assert joined[:-1] == ids
                letters.append(joined[-1])
            assert len(set(letters)) == len(letters)
            items.append((task, r["id"], r["group"], r["gold"], ids, letters))
    assert len(items) == 640
    return items


@torch.no_grad()
def examine(model, tokenizer):
    all_rows = []
    # Keep batches homogeneous in the number of answers, and avoid padding where possible.
    items = sorted(exams(tokenizer), key=lambda item: (len(item[-1]), len(item[-2]), item[1]))
    for pos in range(0, len(items), 16):
        batch = items[pos:pos + 16]
        lens = [len(item[-2]) for item in batch]
        tokens = torch.full((len(batch), max(lens)), tokenizer.eos_id, device="cuda")
        for j, item in enumerate(batch):
            tokens[j, :lens[j]] = torch.tensor(item[-2], device="cuda")
        ends = torch.tensor(lens, device="cuda") - 1
        mask = torch.arange(tokens.size(1), device="cuda")[None, :, None] <= ends[:, None, None]
        letters = torch.tensor([item[-1] for item in batch], device="cuda")
        rows = [dict(task=t, id=i, group=g, gold=a, choice=[], residual=[], net_24_32=None)
                for t, i, g, a, _, _ in batch]
        fixed, state, ctx = start(model, tokens)
        for d in range(1, max(DEPTHS) + 1):
            prev, state = state, update(model, state, fixed, ctx)
            if d == 24:
                anchor = state
            if d in DEPTHS:
                scores = readout(model, state, ctx, ends)[:, 0].gather(1, letters)
                picks = scores.argmax(1).tolist()
                delta = ((state.float() - prev.float()) * mask).flatten(1).norm(dim=1)
                residual = (delta / (prev.float() * mask).flatten(1).norm(dim=1)).tolist()
                for row, pred, move in zip(rows, picks, residual, strict=True):
                    row["choice"].append(pred)
                    row["residual"].append(move)
            if d == 32:
                drift = (((state.float() - anchor.float()) * mask).flatten(1).norm(dim=1)
                         / (anchor.float() * mask).flatten(1).norm(dim=1)).tolist()
                for row, value in zip(rows, drift, strict=True):
                    row["net_24_32"] = value
        all_rows.extend(rows)
    return all_rows


def run(args):
    model, tokenizer, _ = load_native_model(args.artifact)
    assert model.loop_times == 8 and model.huginn_state_init == "input" and model.input_injection is not None
    for module in model.modules():
        if isinstance(module, CausalSoftmaxAttention):
            module.backend = None
    windows = corpus_windows(tokenizer, args.wiki, "wiki", args.repeat)
    tokens = torch.from_numpy(windows).to("cuda")
    with torch.no_grad():
        x = tokens[0, :1, :24]
        ref = model(x, multi_segments=False)[0]
        fixed, h, ctx = start(model, x)
        for _ in range(8):
            h = update(model, h, fixed, ctx)
        assert torch.equal(ref, readout(model, h, ctx))
    output = dict(manifest=json.loads((args.artifact / "artifact_manifest.json").read_text())["manifest_sha256"],
                  depths=DEPTHS, schedule=args.schedule, window=args.window, repeat=args.repeat,
                  data_sha256=hashlib.sha256(windows.tobytes()).hexdigest(), targets=STEPS * BATCH * LENGTH)
    if args.baseline:
        output["baseline"] = examine(model, tokenizer)
    depths = [8] * STEPS
    if args.schedule == "mixed":
        rng = np.random.default_rng(9021 + args.repeat)
        depths = np.concatenate([rng.permutation([4, 8, 8, 12]) for _ in range(STEPS // 4)]).tolist()
    assert sum(depths) == 8 * STEPS
    output["train_depths"] = depths
    model.layerwise_ckpt = True
    # Maintain FP32 master weights and optimizer states, as in real_loop_corpus.py.
    params = list(model.parameters())
    masters = [p.detach().float().clone().requires_grad_() for p in params]
    opt = torch.optim.AdamW(masters, lr=2e-5, betas=(0.9, 0.98), weight_decay=0.0, fused=True)
    output["train_losses"] = []
    for step, (batch, depth) in enumerate(zip(tokens, depths, strict=True), 1):
        opt.zero_grad(set_to_none=True)
        avg = 0.
        for chunk in batch.split(2):
            fixed, state, ctx = start(model, chunk[:, :-1].contiguous())
            for d in range(1, depth + 1):
                keep = args.window == "full" or d > depth - 2
                with torch.set_grad_enabled(keep):
                    state = update(model, state, fixed, ctx)
            logits = readout(model, state, ctx)
            loss = F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].reshape(-1))
            (loss * (len(chunk) / len(batch))).backward()
            avg += float(loss.detach()) * len(chunk) / len(batch)
            del logits, loss
        for p, master in zip(params, masters, strict=True):
            assert p.grad is not None
            master.grad, p.grad = p.grad.float(), None
        torch.nn.utils.clip_grad_norm_(masters, 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for p, master in zip(params, masters, strict=True):
                p.copy_(master)
        output["train_losses"].append(avg)
        if step % 8 == 0:
            print(args.schedule, args.window, args.repeat, step, flush=True)
    del masters, opt
    model.layerwise_ckpt = False
    output["after"] = examine(model, tokenizer)
    OUT.mkdir(exist_ok=True)
    target = OUT / f"{args.schedule}_{args.window}_{args.repeat}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False))
    tmp.replace(target)
    print(target, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("schedule", choices=["fixed", "mixed"])
    p.add_argument("window", choices=["full", "last2"])
    p.add_argument("repeat", type=int, choices=[0, 1])
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--wiki", type=Path, default=WIKI)
    p.add_argument("--baseline", action="store_true")
    run(p.parse_args())
