"""Short full-parameter continuation of two paired 1.5B middle-loop checkpoints on two corpora."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from real_loop_paths import OUT, questions
from xllm.modules.causal_attention import CausalSoftmaxAttention
from xllm.paper_part1.native_inference import load_native_model

STEPS, BATCH, LENGTH = 16, 8, 128


def corpus_windows(tokenizer, path, domain, repeat):
    if domain == "math":
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        docs = [r["question"].strip() + "\n" + r["answer"].strip() for r in rows]
    else:
        docs = []
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["text"]):
            docs.extend(s.strip() for s in batch.column(0).to_pylist() if len(s.strip()) >= 200)
            if len(docs) >= 12000:
                break
        docs = docs[:12000]
    docs = list(dict.fromkeys(docs))
    order = np.random.default_rng(24971).permutation(len(docs))[repeat::2]
    stream = []
    for i in order:
        stream.extend(tokenizer.encode(docs[i], bos=True, eos=True))
        if len(stream) >= STEPS * BATCH * (LENGTH + 1):
            break
    return np.array(stream[: STEPS * BATCH * (LENGTH + 1)], dtype=np.int64).reshape(
        STEPS, BATCH, LENGTH + 1
    )


@torch.inference_mode()
def probe(model, tokenizer):
    items = questions(32)
    measurements = {}
    for offset in range(0, len(items), 8):
        group = items[offset : offset + 8]
        ids = [tokenizer.encode(p, bos=True, eos=False) for _, p, _ in group]
        tokens = torch.full(
            (len(group), max(map(len, ids))), tokenizer.eos_id, device="cuda", dtype=torch.long
        )
        for j, seq in enumerate(ids):
            tokens[j, : len(seq)] = torch.tensor(seq, device="cuda")
        x, _, _, ctx = model._begin_forward(tokens, False, None, None, None, False, True, None)
        fixed = model._recurrence_input(model._run_layers(range(model.loop_start_layer), x, ctx))
        h = model.initialize_recurrent_state(fixed)
        recent = [[] for _ in group]
        for depth in range(1, 33):
            next_h = model._recur(h, fixed, model.loop_start_layer, model.loop_end_layers, ctx)
            if depth >= 29:
                for j, seq in enumerate(ids):
                    a, b = next_h[j, : len(seq)].float(), h[j, : len(seq)].float()
                    recent[j].append(float((a - b).norm() / b.norm()))
            h = next_h
        for (key, _, _), values in zip(group, recent, strict=True):
            measurements[key] = float(np.mean(values))
    return measurements


def run(args):
    folder = OUT / "continuation"
    if args.replay:
        folder = folder / "replay"
    dest = folder / f"{args.model}_{args.domain}_{args.repeat}.json"
    dest.parent.mkdir(exist_ok=True, parents=True)
    model, tokenizer, cfg = load_native_model(args.artifacts / args.model)
    assert (
        model.loop_times == 8
        and cfg.dropout == 0
        and cfg.attention_dropout == 0
        and cfg.hidden_dropout == 0
    )
    for module in model.modules():
        if isinstance(module, CausalSoftmaxAttention):
            module.backend = None
    path = args.math_train if args.domain == "math" else args.wiki_train
    windows = corpus_windows(tokenizer, path, args.domain, args.repeat)
    tokens = torch.from_numpy(windows).to("cuda")
    base = json.loads((OUT / f"ifm-{args.model}.json").read_text())["rows"]
    before = {
        r["id"]: float(np.mean([r["movement"][str(d)][0] for d in range(29, 33)]))
        for r in base
        if r["arm"] == "native"
    }
    start = probe(model, tokenizer)
    assert max(abs(start[k] - v) for k, v in before.items()) < 1e-6
    # Rebuild the positional cache outside inference mode so autograd can save it.
    model.rope.freqs = model.rope.freqs_cis = None
    params = list(model.parameters())
    masters = [p.detach().float().clone().requires_grad_() for p in params]
    opt = torch.optim.AdamW(masters, lr=2e-5, betas=(0.9, 0.98), weight_decay=0.0, fused=True)
    # Eval mode gives the identical deterministic 8-pass causal network with arbitrary short contexts.
    # Recompute layer activations for backward within the memory budget.
    model.layerwise_ckpt = True
    losses = []
    for i, batch in enumerate(tokens):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for chunk in batch.split(2):
            inputs = chunk[:, :-1].contiguous()
            targets = chunk[:, 1:].contiguous()
            logits, _, _ = model(inputs, multi_segments=False)
            loss = torch.nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)), targets.flatten()
            )
            (loss * (len(chunk) / len(batch))).backward()
            total += float(loss.detach()) * (len(chunk) / len(batch))
            del logits, loss
        for p, m in zip(params, masters, strict=True):
            assert p.grad is not None
            m.grad = p.grad.float()
            p.grad = None
        norm = torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for p, m in zip(params, masters, strict=True):
                p.copy_(m)
        losses.append([total, float(norm)])
        if i in (0, 7, 15):
            print(args.model, args.domain, args.repeat, i + 1, total, flush=True)
    del masters, opt
    model.layerwise_ckpt = False
    after = probe(model, tokenizer)
    result = {
        "model": args.model,
        "corpus": args.domain,
        "disjoint_sample": args.repeat,
        "steps": STEPS,
        "targets_per_step": BATCH * LENGTH,
        "window_sha256": hashlib.sha256(windows.tobytes()).hexdigest(),
        "loss_gradnorm": losses,
        "baseline": before,
        "after": after,
    }
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["middle", "middle-prelude-injection"])
    parser.add_argument("domain", choices=["math", "wiki"])
    parser.add_argument("repeat", type=int, choices=[0, 1])
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--math-train", type=Path, required=True)
    parser.add_argument("--wiki-train", type=Path, required=True)
    parser.add_argument(
        "--replay", action="store_true", help="independent re-execution of an identical branch"
    )
    run(parser.parse_args())
