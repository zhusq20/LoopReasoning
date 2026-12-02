"""Extend the matched fixed/mixed runs on the released variable-depth model."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from inkling_jacobian import InklingModel
from inkling_schedule_training import BATCH, BLOCK, LR, OUT, ROOT, heldout, save, scores, trainable, windows
from inkling_schedule_trajectory import measure
from real_loop_paths import questions
from loop_roles_engine import PATHS

MODEL = "tml-d24-varloop-research"
START, MID, END = 96, 192, 384
DEST = OUT / "variable_longer"
WEIGHTS = DEST / "weights"
REVISION = "657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2"


def read(path):
    return json.loads(path.read_text())


def put_weights(params, weights):
    assert set(params) == set(weights)
    with torch.no_grad():
        for key, value in weights.items():
            assert params[key].shape == value.shape and value.dtype == torch.float32
            params[key].copy_(value)


def atomic_torch_save(path, state):
    tmp = path.with_suffix(".part")
    torch.save(state, tmp)
    os.replace(tmp, path)


def train(args, engine):
    label = f"{args.arm}_{args.seed}"
    old = OUT / MODEL
    base = read(old / f"baseline_{args.arm}.json")
    prior = read(old / f"{label}.json")
    model = engine.model
    params = trainable(model)
    assert {k: v.numel() for k, v in params.items()} == base["parameters"]
    test = ROOT / "data/gsm8k_test.jsonl"
    for filename, key in [(args.train, "train_file_sha256"), (test, "test_file_sha256")]:
        assert hashlib.sha256(filename.read_bytes()).hexdigest() == base[key]
    excluded = {json.loads(l)["question"].strip() for l in test.read_text().splitlines()}
    data, examples = windows(engine.tokenizer, args.train, args.seed, args.end * BATCH, excluded)
    assert examples[:START * BATCH] == prior["train_windows"]
    assert hashlib.sha256(data[:START * BATCH].cpu().numpy().tobytes()).hexdigest() == prior["token_sha256"]
    validation, val_examples = windows(engine.tokenizer, test, 8670, 32)
    assert val_examples == base["test_windows"]
    rng = np.random.default_rng(args.seed + 2000)
    depths = [int(d) for _ in range(args.end // len(BLOCK)) for d in rng.permutation(BLOCK)]
    if args.arm == "three":
        depths = [3] * args.end
    assert depths[:START] == [row[0] for row in prior["depth_loss_gradnorm"]]
    assert sum(depths) == 3 * args.end and sum(depths[:MID]) == 3 * MID

    args.weights.mkdir(parents=True, exist_ok=True)
    trace, start = [], START
    opt = torch.optim.AdamW(params.values(), lr=LR, betas=(0.9, 0.95), weight_decay=0.0)
    restart = args.weights / f"{label}_resume.pt"
    if restart.exists():
        ck = torch.load(restart, weights_only=True, map_location="cpu")
        start, trace = ck["step"], ck["trace"]
        put_weights(params, ck["weights"])
        if start > args.end:
            raise ValueError("Resume with --end at least as large as the saved step.")
        opt.load_state_dict(ck["optimizer"])
        del ck
    else:
        put_weights(params, torch.load(args.prior_weights / MODEL / f"{label}.pt", weights_only=True, map_location="cpu"))
    ids = validation[:1, :24].contiguous()
    model.tm.config.loop_num_passes = 3
    with torch.no_grad():
        expected = model.lm(input_ids=ids, use_cache=False).logits.float()
        actual = dict(scores(model, ids, [3]))[3]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        max_error = (actual - expected).abs().max().item()
    del actual, expected
    print(label, "loaded", start, "steps", flush=True)
    calibration = DEST / f"starting_predictions_{label}_96.json"
    if start == START and not calibration.exists():
        current_loss = heldout(model, validation)
        historical_loss = prior["heldout_loss"]
        save(calibration, {
            "model": MODEL, "revision": engine.revision, "schedule": args.arm, "seed": args.seed,
            "updates": START, "device": torch.cuda.get_device_name(), "test_windows": val_examples,
            "heldout_loss": current_loss, "historical_heldout_loss": historical_loss,
            "max_abs_historical_difference": max(abs(a-b) for d, values in current_loss.items()
                for a, b in zip(values, historical_loss[str(d)], strict=True)),
            "native_logit_max_abs": max_error,
        })
        print(label, "96-step predictions recalibrated on this host", flush=True)
    for i in range(start + 1, args.end + 1):
        batch = data[(i - 1) * BATCH:i * BATCH]
        depth = depths[i - 1]
        opt.zero_grad(set_to_none=True)
        _, logits = next(scores(model, batch[:, :-1], [depth]))
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params.values(), 1, error_if_nonfinite=True)
        opt.step()
        trace.append([depth, float(loss.detach()), float(grad)])
        del logits, loss
        if i == start + 1 or i % 12 == 0:
            print(label, "step", i, "loss", trace[-1][1], flush=True)
        if i % 12 == 0:
            checkpoint = {k: v.detach().cpu() for k, v in params.items()}
            if i in (MID, END, args.end):
                atomic_torch_save(args.weights / f"{label}_{i}.pt", checkpoint)
            atomic_torch_save(restart, {"weights": checkpoint, "optimizer": opt.state_dict(), "step": i, "trace": trace})
    for i in sorted({MID, END, args.end}):
        put_weights(params, torch.load(args.weights / f"{label}_{i}.pt", weights_only=True, map_location="cpu"))
        print(label, "scoring held-out predictions", i, flush=True)
        save(DEST / f"{label}_{i}.json", {
            "model": MODEL, "revision": engine.revision, "schedule": args.arm, "seed": args.seed,
            "continued_from": START, "updates": i, "train_file_sha256": base["train_file_sha256"],
            "train_windows": examples[:i*BATCH], "token_sha256": hashlib.sha256(data[:i*BATCH].cpu().numpy().tobytes()).hexdigest(),
            "step_size": LR, "optimizer_reset_at": START, "trainable_parameters": sum(base["parameters"].values()),
            "previous_trace": prior["depth_loss_gradnorm"], "extension_trace": trace[:i-START], "test_windows": val_examples,
            "heldout_loss": heldout(model, validation), "device": torch.cuda.get_device_name(), "native_logit_max_abs": max_error,
        })


def evaluate(args, engine):
    label = "baseline"
    if args.arm != "released":
        label = f"{args.arm}_{args.seed}_{args.step}"
        weights = torch.load(args.weights / f"{label}.pt", weights_only=True, map_location="cpu")
        put_weights(trainable(engine.model), weights)
    else:
        calibration = DEST / "starting_predictions_released_0.json"
        if not calibration.exists():
            blocks, examples = windows(engine.tokenizer, ROOT / "data/gsm8k_test.jsonl", 8670, 32)
            save(calibration, {"model": MODEL, "revision": engine.revision, "updates": 0,
                 "device": torch.cuda.get_device_name(), "test_windows": examples,
                 "heldout_loss": heldout(engine.model, blocks)})
    engine.model.requires_grad_(False)
    with torch.no_grad():
        ids = engine.tokenizer.encode(questions(16)[0][1], add_special_tokens=False).ids[:24]
        engine.prepare(torch.tensor([ids], device="cuda"))
    folder = DEST / args.panel / label
    if args.panel == "fresh":
        items = [json.loads(l) for l in (DEST / "fresh_test_questions.jsonl").read_text().splitlines()]
        prompts = [(r["key"], r["prompt"]) for r in items]
    else:
        prompts = [(key, prompt) for key, prompt, _ in questions(16)]
    for key, prompt in prompts:
        path = folder / f"{key}.json"
        if not path.exists():
            save(path, measure(engine, key, prompt))
            print(key, "64 passes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "evaluate"))
    p.add_argument("arm", choices=("three", "mixed", "released"))
    p.add_argument("--seed", type=int, default=117)
    p.add_argument("--step", type=int, choices=(MID, END, 1536), default=END)
    p.add_argument("--end", type=int, choices=(END, 1536), default=END)
    p.add_argument("--panel", choices=("original", "fresh"), default="original")
    p.add_argument("--model-dir", type=Path, help="Local directory of the pinned variable-depth release")
    p.add_argument("--train", type=Path, default=ROOT / "data/gsm8k_train.jsonl")
    p.add_argument("--prior-weights", type=Path, default=ROOT.parent / "inputs/inkling_schedule_weights")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    args = p.parse_args()
    if args.action == "train" and args.arm == "released":
        p.error("Use three or mixed for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if args.model_dir:
        PATHS[MODEL] = args.model_dir.resolve()
    engine = InklingModel(MODEL, validation_dir=DEST / "validation" / f"{args.arm}_{args.seed}_{args.step}")
    if engine.revision != REVISION:
        raise ValueError(f"Expected {REVISION}, loaded {engine.revision}")
    (train if args.action == "train" else evaluate)(args, engine)
