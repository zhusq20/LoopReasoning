"""Compare MATH-500 answers after concentrating Ouro RL at two and three loops."""

import argparse
import csv
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from rl_checkpoint_dynamics import SEED, save_csv
from score_uniform_rl import load_answers


def compare(first):
    arms = [("2:2:2:2", "uniform", first)]
    for mixture in ("1:3:3:1", "0:4:4:0"):
        label = "mix-" + mixture.replace(":", "-")
        run = first.with_name(first.name.replace("uniform2222", label).removesuffix("-c1"))
        arms.append((mixture, label, run))
    for _, _, run in arms:
        if not (run / "analysis/paired_differences.csv").is_file():
            return False

    output = first / "depth-mixture-comparison"
    output.mkdir(exist_ok=True)
    prompts, scores, conditions = {}, {}, []
    for mixture, label, run in arms:
        by_depth = {}
        for d in (3, 4):
            answers = load_answers(run / "math500" / f"{label}@150" / f"fixed-d{d}")
            inputs = {qid: row["input_ids"] for qid, row in answers.items()}
            if prompts and inputs != prompts:
                raise ValueError("The MATH-500 prompts differ across training or test depths")
            prompts = inputs
            by_depth[d] = np.array([answers[q]["score"]["reward"] for q in sorted(prompts)], dtype=int)
        scores[mixture] = by_depth
        three, four = by_depth[3], by_depth[4]
        with (run / "analysis/motion.csv").open() as stream:
            motion = next(r for r in csv.DictReader(stream) if r["model"] == label and r["depth"] == "4")
        with (run / "rollout-metrics.jsonl").open() as stream:
            metrics = list(map(json.loads, stream))
        conditions.append(dict(questions_at_depths_1_to_4=mixture, test_questions=len(prompts),
            three_loop_correct=three.sum(), four_loop_correct=four.sum(), three_wrong_four_right=(four > three).sum(),
            three_right_four_wrong=(four < three).sum(), net_additional_correct=(four - three).sum(),
            probe_questions=int(motion["questions"]), median_relative_state_change_3_to_4=motion["median_relative_change"],
            rollout_loop_tokens_including_prefill=round(sum(m["samples"]*m["mean_executed_loop_tokens"] for m in metrics)),
            completions_with_nonzero_advantage=sum(m["nonzero_advantages"] for m in metrics)))
    save_csv(output / "conditions.csv", conditions)
    draws = np.random.default_rng(SEED).integers(len(prompts), size=(10000, len(prompts)))
    contrasts = []
    for before, after in combinations(scores, 2):
        three = scores[after][3] - scores[before][3]
        four = scores[after][4] - scores[before][4]
        for measure, delta in (("three_loop_accuracy", three), ("four_loop_accuracy", four),
                               ("added_value_of_fourth_loop", four - three)):
            lo, hi = np.quantile(delta[draws].mean(1)*100, [.025, .975])
            contrasts.append(dict(reference_mixture=before, comparison_mixture=after, measure=measure,
                test_questions=len(prompts), difference_pp=delta.mean()*100,
                paired_question_ci95_lo_pp=lo, paired_question_ci95_hi_pp=hi))
    save_csv(output / "paired_differences.csv", contrasts)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    while not compare(args.first.resolve()) and args.wait:
        time.sleep(45)
