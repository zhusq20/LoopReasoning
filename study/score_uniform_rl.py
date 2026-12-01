"""Compare final-answer accuracy and recurrent state motion after uniform 1–4 loop RL."""

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np
import torch

from rl_checkpoint_dynamics import EVAL, SEED, probe, save_csv


def audit_training(run):
    status = json.loads((run / "status.json").read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    steps = protocol["total_steps"]
    if status.get("status") != "completed" or status["completed_steps"] != steps:
        raise ValueError("Training has not completed")
    counts = protocol["prompt_depths"]["prompts_per_depth"]
    expected = {str(d): (counts if isinstance(counts, int) else counts[str(d)]) * protocol["group_size"]
                for d in range(1, 5)}
    layout_change = run / "training-upgrade.json"
    if not layout_change.exists():
        layout_change = run / "continuation.json"
    stages = [(run, 0, steps)]
    if layout_change.exists():
        change = json.loads(layout_change.read_text())
        next_step = int(change["boundary"]) + 1
        stages = [(Path(change["source_run"]), 0, next_step), (run, next_step, steps)]
    def history(name):
        rows = []
        for directory, start, stop in stages:
            with (directory / name).open() as stream:
                rows.extend(r for r in map(json.loads, stream) if start <= r["step"] < stop)
        return rows
    metrics = history("rollout-metrics.jsonl")
    if ([m["step"] for m in metrics] != list(range(steps))
            or any(m["depth_counts"] != expected for m in metrics)):
        raise ValueError("Incomplete or unbalanced rollout history")
    audits = history("consistency.jsonl")
    if ([m["step"] for m in audits] != list(range(steps))
            or any(not m["reference_finite"] or m["samples"] != sum(expected.values()) for m in audits)):
        raise ValueError("Incomplete sampler/replay audit")
    return stages[0][0]


def load_answers(folder):
    with (folder / "samples.jsonl").open() as stream:
        rows = {row["id"]: row for row in map(json.loads, stream)}
    if len(rows) != 500 or not all(
        r["score"]["reward"] in (0, 1) for r in rows.values()
    ):
        raise ValueError(f"Incomplete MATH-500 evaluation in {folder}")
    return rows


def evaluate(run, controls_run=None, label="uniform"):
    first_stage = audit_training(run)
    controls_run = controls_run or first_stage
    output = run / "analysis"
    output.mkdir(exist_ok=True)
    folders = {
        "base": EVAL / "base",
        "fixed4": EVAL / "grpo@150",
        label: run / "math500" / f"{label}@150",
    }
    answer_rows, comparisons, motion = [], [], []
    per_question = {}
    reference = load_answers(folders["base"] / "fixed-d4")
    keys = sorted(reference)
    draws = np.random.default_rng(SEED).integers(500, size=(10000, 500))
    for model, folder in folders.items():
        scores = {}
        for depth in range(1, 5):
            answer_dir = folder / f"fixed-d{depth}"
            if depth == 1 and model != label:
                arm = "base" if model == "base" else "grpo@150"
                answer_dir = controls_run / "one-loop-controls" / arm / "fixed-d1"
            data = load_answers(answer_dir)
            if data.keys() != reference.keys() or any(
                data[k]["input_ids"] != reference[k]["input_ids"] for k in keys
            ):
                raise ValueError(
                    "All depths and checkpoints must see identical test prompts"
                )
            y = scores[depth] = np.array(
                [data[k]["score"]["reward"] for k in keys], dtype=int
            )
            answer_rows.append(
                dict(
                    model=model,
                    depth=depth,
                    questions=len(y),
                    correct=y.sum(),
                    accuracy=y.mean(),
                    truncated=sum(r["truncated"] for r in data.values()),
                )
            )
        delta = scores[4] - scores[3]
        per_question[model] = scores
        lo, hi = np.quantile(delta[draws].mean(1) * 100, [0.025, 0.975])
        comparisons.append(
            dict(
                model=model,
                questions=len(keys),
                three_loop_correct=int(scores[3].sum()),
                three_loop_wrong=int(len(keys)-scores[3].sum()),
                three_wrong_four_right=sum(delta == 1),
                three_right_four_wrong=sum(delta == -1),
                net_gain_pp=delta.mean() * 100,
                paired_ci95_lo_pp=lo,
                paired_ci95_hi_pp=hi,
            )
        )
        checkpoint = json.loads((folder / "fixed-d4" / "protocol.json").read_text())[
            "checkpoint"
        ]
        depths = (2, 3, 4, 16, 32, 64, 128)
        cached = controls_run / "control-motion" / f"{model}.csv"
        motion_file = output / f"{model}.csv"
        if model != label and cached.is_file():
            motion_file.write_bytes(cached.read_bytes())
        else:
            probe(model, 8, checkpoint=checkpoint, output_dir=output, depths=depths)
        gc.collect()
        torch.cuda.empty_cache()
        with motion_file.open() as stream:
            positions = list(csv.DictReader(stream))
        if len(positions) != 48 * len(depths) or {int(r["depth"]) for r in positions} != set(depths):
            raise ValueError("Incomplete dynamics probe")
        for depth in depths:
            rows = [r for r in positions if int(r["depth"]) == depth]
            steps = [float(r["relative_last"]) for r in rows]
            motion.append(
                dict(
                    model=model,
                    depth=depth,
                    questions=len(steps),
                    median_relative_change=np.median(steps),
                    all_recent_changes_below_5pct=sum(
                        float(r["max_recent"]) < 0.05 for r in rows
                    ),
                )
            )
    save_csv(output / "accuracy.csv", answer_rows)
    save_csv(output / "three_to_four.csv", comparisons)
    save_csv(output / "motion.csv", motion)
    contrasts = []
    mixed = per_question[label]
    for control in ("base", "fixed4"):
        ref = per_question[control]
        quantities = {f"accuracy_depth_{d}": mixed[d] - ref[d] for d in range(1, 5)}
        quantities["added_value_of_fourth_loop"] = (mixed[4] - mixed[3]) - (ref[4] - ref[3])
        for outcome, values in quantities.items():
            lo, hi = np.quantile(values[draws].mean(1)*100, [.025, .975])
            contrasts.append(dict(comparison=f"{label}_minus_{control}", measure=outcome,
                                  questions=len(keys), difference_pp=values.mean()*100,
                                  paired_ci95_lo_pp=lo, paired_ci95_hi_pp=hi))
    save_csv(output / "paired_differences.csv", contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--controls-run", type=Path)
    parser.add_argument("--label", default="uniform")
    args = parser.parse_args()
    evaluate(args.run, args.controls_run, args.label)
