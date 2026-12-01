"""Continue training released Inkling weights with two matched stopping schedules."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from inkling_jacobian import InklingModel
from loop_roles_engine import ROOT

OUT = ROOT / "results/inkling_schedule"
MODELS = ("inkling-2-mini", "tml-d24-varloop-research")
SEEDS = (117, 519)
STEPS, BATCH, LENGTH = 96, 2, 64
BLOCK = [1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5]
LR = 0.0003


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    tmp.replace(path)


def windows(tokenizer, path, seed, n, exclude=()):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    rng = np.random.default_rng(seed)
    selected, manifest = [], []
    seen = set(exclude)
    for idx in rng.permutation(len(rows)):
        row = rows[idx]
        question = row["question"].strip()
        if question in seen:
            continue
        text = question + "\nAnswer: " + row["answer"]
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) <= LENGTH:
            continue
        start = int(rng.integers(len(ids) - LENGTH))
        seq = ids[start : start + LENGTH + 1]
        selected.append(seq)
        manifest.append([int(idx), start])
        seen.add(question)
        if len(selected) == n:
            break
    assert len(selected) == n
    return torch.tensor(selected, device="cuda"), manifest


def scores(model, ids, depths):
    state = model.prefill(ids)
    for depth in range(1, max(depths) + 1):
        meta = SimpleNamespace(
            positions=range(ids.numel()),
            graph_variant="first" if depth == 1 else "later",
        )
        state, _ = model.recurrent_prepared(state, meta, None)
        if depth in depths:
            head = model.coda_hidden_prepared(state, meta, None)
            logits = model.lm.logit_softcap(model.lm.lm_head(head).float())
            yield depth, logits.view(*ids.shape, -1)


@torch.no_grad()
def heldout(model, blocks):
    by_depth = {i: [] for i in range(1, 6)}
    for batch in blocks.split(BATCH):
        for d, logits in scores(model, batch[:, :-1], by_depth):
            loss = F.cross_entropy(
                logits.transpose(1, 2), batch[:, 1:], reduction="none"
            )
            by_depth[d].extend(loss.mean(1).tolist())
    return by_depth


def trainable(model):
    params = {}
    for name, param in model.tm.named_parameters():
        parts = name.split(".")
        core = (
            parts[0] == "layers"
            and model.config.core_start <= int(parts[1]) < model.config.core_end
        )
        if (core or parts[0] == "message_input") and param.dtype == torch.float32:
            params[name] = param.requires_grad_(True)
    assert "message_input.query" in params
    return params


def run(args):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    folder = OUT / args.model
    engine = InklingModel(
        args.model, validation_dir=folder / "validation" / args.schedule
    )
    model, tokenizer = engine.model, engine.tokenizer
    params = trainable(model)
    original = {k: p.detach().cpu().clone() for k, p in params.items()}
    test = ROOT / "data/gsm8k_test.jsonl"
    test_questions = {
        json.loads(s)["question"].strip() for s in test.read_text().splitlines()
    }
    validation, val_manifest = windows(tokenizer, test, 8670, 32)
    ids = validation[:1, :24].contiguous()
    model.tm.config.loop_num_passes = 3
    with torch.no_grad():
        native = model.lm(input_ids=ids, use_cache=False).logits.float()
        reference = dict(scores(model, ids, [3]))[3]
        torch.testing.assert_close(native, reference, rtol=0, atol=0)
        check = {
            "max_logit_difference": float((native - reference).abs().max()),
            "positions": ids.numel(),
        }
    manifest = {
        "train_file_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
        "test_file_sha256": hashlib.sha256(test.read_bytes()).hexdigest(),
        "native_check": check,
        "test_windows": val_manifest,
        "torch": str(torch.__version__),
        "step_size": LR,
        "steps": STEPS,
        "batch": BATCH,
        "predictions_per_window": LENGTH,
        "parameters": {k: p.numel() for k, p in params.items()},
        "pretrained_heldout_loss": heldout(model, validation),
    }
    save(folder / f"baseline_{args.schedule}.json", manifest)
    print(
        args.model,
        args.schedule,
        "baseline",
        check,
        sum(manifest["parameters"].values()),
        flush=True,
    )
    for seed in args.seeds:
        stem = f"{args.schedule}_{seed}"
        weights = args.cache / args.model / (stem + ".pt")
        data, examples = windows(
            tokenizer, args.train, seed, STEPS * BATCH, test_questions
        )
        rng = np.random.default_rng(seed + 2000)
        depths = [
            int(d) for _ in range(STEPS // len(BLOCK)) for d in rng.permutation(BLOCK)
        ]
        if args.schedule == "three":
            depths = [3] * STEPS
        assert sum(depths) == 3 * STEPS
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(original[k])
        opt = torch.optim.AdamW(
            params.values(), lr=LR, betas=(0.9, 0.95), weight_decay=0.0
        )
        trace = []
        for i, (batch, d) in enumerate(zip(data.split(BATCH), depths, strict=True), 1):
            opt.zero_grad(set_to_none=True)
            _, logits = next(scores(model, batch[:, :-1], [d]))
            loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                params.values(), 1, error_if_nonfinite=True
            )
            opt.step()
            trace.append([d, float(loss.detach()), float(grad)])
            if i % 12 == 0:
                print(args.model, stem, i, flush=True)
        weights.parent.mkdir(exist_ok=True, parents=True)
        tmp = weights.with_suffix(".tmp")
        torch.save({k: p.detach().cpu() for k, p in params.items()}, tmp)
        tmp.replace(weights)
        save(
            folder / f"{stem}.json",
            {
                "train_windows": examples,
                "seed": seed,
                "schedule": args.schedule,
                "token_sha256": hashlib.sha256(
                    data.cpu().numpy().tobytes()
                ).hexdigest(),
                "depth_loss_gradnorm": trace,
                "heldout_loss": heldout(model, validation),
            },
        )
        print(args.model, stem, "finished", flush=True)

    if args.measure:
        from inkling_schedule_trajectory import run as measure

        with torch.no_grad():
            for k, p in params.items():
                p.copy_(original[k])
        del opt, logits, loss, original, params
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        measure(args, model=engine)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("schedule", choices=("three", "mixed"))
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument(
        "--cache", type=Path, default=Path("/tmp/inkling_schedule_weights")
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("/tmp/loop_corpus_attribution/gsm8k_train.jsonl"),
    )
    run(parser.parse_args())
