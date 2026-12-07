"""Measure late-loop motion before/after fixed-depth RL using the same MATH-500 prompts."""

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "rl_checkpoint_dynamics"
EVAL = ROOT.parent.parent / "LoopRL/results/ouro14b-base-rl/early-exit/runs"
MODELS = ("base", "grpo@150", "trunc2@150", "trunc1@150")
SEED, COUNT = 113025, 48


def save_csv(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_motion():
    rows = []
    for name in MODELS:
        with (OUTPUT / f"{name}.csv").open() as f:
            data = list(csv.DictReader(f))
        by_depth = {}
        for row in data:
            by_depth.setdefault(int(row["depth"]), []).append(row)
        for depth, batch in sorted(by_depth.items()):
            assert len({r["id"] for r in batch}) == len(batch) == COUNT
            rows.append(
                dict(
                    model=name,
                    depth=depth,
                    prompts=len(batch),
                    median_relative_last=np.median(
                        [float(r["relative_last"]) for r in batch]
                    ),
                    recent_steps_under_five_percent=sum(
                        float(r["max_recent"]) < 0.05 for r in batch
                    ),
                )
            )
    save_csv(OUTPUT / "motion_summary.csv", rows)


def samples(name, d):
    with (EVAL / name / f"fixed-d{d}" / "samples.jsonl").open() as f:
        return {row["id"]: row for row in map(json.loads, f)}


def accuracy():
    rng = np.random.default_rng(SEED)
    draws = rng.integers(500, size=(10000, 500))
    base = {d: samples("base", d) for d in (2, 3, 4)}
    keys = sorted(base[4])
    assert len(keys) == 500
    rows = []
    for name in MODELS:
        two_loop_scores = None
        for d in (2, 3, 4):
            data = base[d] if name == "base" else samples(name, d)
            assert base[4].keys() == data.keys()
            assert all(base[4][k]["input_ids"] == data[k]["input_ids"] for k in keys)
            y = np.array([data[k]["score"]["reward"] for k in keys], int)
            assert all(data[k]["score"]["reward"] in (0, 1) for k in keys)
            old = np.array([base[d][k]["score"]["reward"] for k in keys], int)
            diff = y - old
            ci = np.quantile(diff[draws].mean(1) * 100, [0.025, 0.975])
            if d == 2:
                two_loop_scores = y
            delta = y - two_loop_scores
            rows.append(
                dict(
                    model=name,
                    depth=d,
                    n=len(y),
                    correct=int(y.sum()),
                    fixed_vs_2=int((delta > 0).sum()),
                    damaged_vs_2=int((delta < 0).sum()),
                    fixed_vs_base_same_depth=int((diff > 0).sum()),
                    damaged_vs_base_same_depth=int((diff < 0).sum()),
                    net_vs_base_lo_pp=ci[0],
                    net_vs_base_hi_pp=ci[1],
                    truncated=sum(data[k]["truncated"] for k in keys),
                )
            )
    save_csv(OUTPUT / "answers.csv", rows)


@torch.inference_mode()
def probe(
    name, batch_size, *, checkpoint=None, output_dir=OUTPUT, depths=(4, 16, 32, 64, 128),
    device="cuda",
):
    if checkpoint is None:
        folder = EVAL / name / "fixed-d4"
        checkpoint = json.loads((folder / "protocol.json").read_text())["checkpoint"]
    data = samples("base", 4)
    ids = (
        np.random.default_rng(SEED).choice(sorted(data), COUNT, replace=False).tolist()
    )
    ids.sort(key=lambda k: (len(data[k]["input_ids"]), k))
    lm = (
        AutoModelForCausalLM.from_pretrained(
            checkpoint,
            local_files_only=True,
            trust_remote_code=True,
            attn_implementation="sdpa",
            torch_dtype=torch.bfloat16,
        )
        .to(device)
        .eval()
    )
    core = lm.model
    assert core.total_ut_steps == 4
    rows = []
    for pos in range(0, len(ids), batch_size):
        keys = ids[pos : pos + batch_size]
        prompts = [data[k]["input_ids"] for k in keys]
        lengths = [len(x) for x in prompts]
        toks = torch.tensor(
            [x + [0] * (max(lengths) - len(x)) for x in prompts], device=device
        )
        if pos == 0:
            core.total_ut_steps = 4
            native = core(toks, use_cache=False)[0].last_hidden_state
        core.total_ut_steps = max(4, max(depths))
        output, states, gates = core(toks, use_cache=False)
        del output, gates
        if pos == 0:
            assert torch.equal(native, states[3])
        for i, key in enumerate(keys):
            n = lengths[i]

            def state(depth):
                return states[depth - 1][i, :n].float()

            for d in depths:
                late = max(2, d - 3)
                steps = torch.stack(
                    [
                        (state(k) - state(k - 1)).norm() / state(k - 1).norm()
                        for k in range(late, d + 1)
                    ]
                )
                last = state(d - 1)
                curr = state(d)
                row = dict(
                    model=name,
                    id=key,
                    depth=d,
                    tokens=n,
                    relative_last=float(steps[-1]),
                    mean_recent=float(steps.mean()),
                    max_recent=float(steps.max()),
                    last_position=float((curr[-1] - last[-1]).norm() / last[-1].norm()),
                    lag2=(
                        float((curr - state(d - 2)).norm() / state(d - 2).norm())
                        if d > 2
                        else None
                    ),
                )
                rows.append(row)
        del states
    save_csv(output_dir / f"{name}.csv", rows)
    print(name, "saved", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    if args.answers:
        accuracy()
    elif args.summarize:
        summarize_motion()
    else:
        for name in args.models:
            probe(name, args.batch)
            gc.collect()
            torch.cuda.empty_cache()
