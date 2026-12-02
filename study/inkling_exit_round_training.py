"""Continue training released fixed-loop Inkling with a different fixed exit round.

Same data, trainable parameters, optimizer and seeds as inkling_schedule_training.py.
Only the round at which the output layer reads the state changes: 2, 3 or 4 (or the
1-5 mixture). One run of N updates saves checkpoints at the requested update counts;
the first 96 updates of a 192-update run read exactly the windows of a 96-update run.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from inkling_jacobian import InklingModel
from inkling_schedule_training import BATCH, BLOCK, LR, OUT, save, scores, trainable, windows
from loop_roles_engine import ROOT

NAME = "inkling-2-mini"
FIXED = {"two": 2, "three": 3, "four": 4}
DEST = OUT / "exit_round"


def depth_schedule(schedule, seed, steps):
    if schedule == "mixed":
        rng = np.random.default_rng(seed + 2000)
        return [int(d) for _ in range(steps // len(BLOCK)) for d in rng.permutation(BLOCK)]
    return [FIXED[schedule]] * steps


def run(args):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    engine = InklingModel(NAME, validation_dir=DEST / "validation" / "training")
    model, tokenizer = engine.model, engine.tokenizer
    params = trainable(model)
    original = {k: p.detach().cpu().clone() for k, p in params.items()}
    test = ROOT / "data/gsm8k_test.jsonl"
    test_questions = {json.loads(s)["question"].strip() for s in test.read_text().splitlines()}
    steps = max(args.save_at)
    for schedule in args.schedules:
        for seed in args.seeds:
            targets = {
                n: (args.cache / NAME / f"{schedule}_{seed}_{n}.pt", DEST / f"{schedule}_{seed}_{n}.json")
                for n in args.save_at
            }
            if all(w.exists() and j.exists() for w, j in targets.values()):
                continue
            data, examples = windows(tokenizer, args.train, seed, steps * BATCH, test_questions)
            depths = depth_schedule(schedule, seed, steps)
            with torch.no_grad():
                for k, p in params.items():
                    p.copy_(original[k])
            opt = torch.optim.AdamW(params.values(), lr=LR, betas=(0.9, 0.95), weight_decay=0.0)
            trace = []
            for i, (batch, d) in enumerate(zip(data.split(BATCH), depths, strict=True), 1):
                opt.zero_grad(set_to_none=True)
                _, logits = next(scores(model, batch[:, :-1], [d]))
                loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(params.values(), 1, error_if_nonfinite=True)
                opt.step()
                trace.append([d, float(loss.detach()), float(grad)])
                if i in targets:
                    weights, record = targets[i]
                    weights.parent.mkdir(exist_ok=True, parents=True)
                    tmp = weights.with_suffix(".tmp")
                    torch.save({k: p.detach().cpu() for k, p in params.items()}, tmp)
                    tmp.replace(weights)
                    used = data[: i * BATCH]
                    save(
                        record,
                        {
                            "schedule": schedule,
                            "seed": seed,
                            "updates": i,
                            "train_file_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
                            "train_windows": examples[: i * BATCH],
                            "token_sha256": hashlib.sha256(used.cpu().numpy().tobytes()).hexdigest(),
                            "rounds_computed": int(sum(depths[:i])),
                            "depth_loss_gradnorm": trace,
                        },
                    )
                    print(NAME, schedule, seed, i, "saved", flush=True)
                elif i % 24 == 0:
                    print(NAME, schedule, seed, i, f"loss={np.mean([t[1] for t in trace[-24:]]):.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedules", nargs="+", choices=(*FIXED, "mixed"), default=["two", "three", "four"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[117, 519])
    parser.add_argument("--save-at", type=int, nargs="+", default=[96, 192])
    parser.add_argument("--cache", type=Path, default=Path("/tmp/inkling_schedule_weights"))
    parser.add_argument("--train", type=Path, default=Path("/tmp/loop_corpus_attribution/gsm8k_train.jsonl"))
    run(parser.parse_args())
