"""Compare the fourth loop under two training depth schedules and three gradient lengths."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from rl_checkpoint_dynamics import COUNT, EVAL, OUTPUT, SEED, save_csv
from score_uniform_rl import load_answers


def summarize(first, wait):
    output = first / "depth-and-gradient-comparison"
    output.mkdir(exist_ok=True)
    reference = load_answers(EVAL / "base/fixed-d4")
    ids = sorted(reference)
    draws = np.random.default_rng(SEED).integers(len(ids), size=(10000, len(ids)))
    arms = []
    for name, fixed, mixed in (("full", "grpo@150", first),
            ("last_two", "trunc2@150", first.with_name(first.name.removesuffix("-c1") + "-trunc2")),
            ("last_one", "trunc1@150", first.with_name(first.name.removesuffix("-c1") + "-trunc1"))):
        arms.extend([("fixed_four", name, EVAL / fixed, OUTPUT / f"{fixed}.csv"),
                     ("mixed_1_to_4", name, mixed / "math500/uniform@150", mixed / "analysis/uniform.csv")])
    completed = set()
    rows, gains = [], {}
    prompt_ids = None
    while len(completed) < len(arms):
        for schedule, gradient, folder, motion in arms:
            key = schedule, gradient
            if key in completed or not motion.exists():
                continue
            if schedule == "mixed_1_to_4" and not (motion.parent / "motion.csv").is_file():
                continue
            scores = []
            for depth in (3, 4):
                answers = load_answers(folder / f"fixed-d{depth}")
                if answers.keys() != reference.keys() or any(answers[i]["input_ids"] != reference[i]["input_ids"] for i in ids):
                    raise ValueError(f"Test prompts differ for {key} at {depth} loops")
                scores.append(np.array([answers[i]["score"]["reward"] for i in ids], dtype=int))
            three, four = scores
            gains[key] = delta = four - three
            with motion.open() as stream:
                moves = {r["id"]: float(r["relative_last"]) for r in csv.DictReader(stream) if int(r["depth"]) == 4}
            if len(moves) != COUNT or (prompt_ids is not None and set(moves) != prompt_ids):
                raise ValueError(f"State probe prompts differ for {key}")
            prompt_ids = set(moves)
            rows.append(dict(training_depth=schedule, backpropagation=gradient, test_questions=len(ids),
                             three_loop_correct=int(three.sum()), four_loop_correct=int(four.sum()),
                             three_wrong_four_right=int((delta > 0).sum()), three_right_four_wrong=int((delta < 0).sum()),
                             fourth_loop_net_questions=int(delta.sum()), probe_prompts=len(moves),
                             median_relative_state_change_3_to_4=float(np.median(list(moves.values())))))
            completed.add(key)
            save_csv(output / "conditions.csv", rows)
        if len(completed) < len(arms):
            if not wait:
                return
            time.sleep(30)
    interactions = []
    for gradient in ("last_two", "last_one"):
        mixed = gains["mixed_1_to_4", gradient] - gains["mixed_1_to_4", "full"]
        fixed = gains["fixed_four", gradient] - gains["fixed_four", "full"]
        difference = mixed - fixed
        lo, hi = np.quantile(100 * difference[draws].mean(1), [.025, .975])
        interactions.append(dict(backpropagation_compared_to_full=gradient, test_questions=len(ids),
                                 effect_on_fourth_loop_gain_mixed_pp=100*mixed.mean(),
                                 effect_on_fourth_loop_gain_fixed_pp=100*fixed.mean(),
                                 mixed_minus_fixed_effect_pp=100*difference.mean(),
                                 paired_question_ci95_low_pp=lo, paired_question_ci95_high_pp=hi))
    save_csv(output / "interactions.csv", interactions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    summarize(args.first.resolve(), args.wait)
