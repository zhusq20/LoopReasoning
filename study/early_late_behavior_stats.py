"""Tabulate early/late decision changes on a fixed word prefix and complete greedy responses."""

import argparse
import json

import numpy as np

from early_late_coverage import MODELS
from early_late_report import inputs, transitions
from score_early_late import ROOT, interval, load, table


def main(dataset):
    rows = [r for r in inputs("eval") if r["dataset"] == dataset]
    ids = {r["id"] for r in rows}
    free, changes, closed, flips = [], [], [], []
    groups = [r["group"] for r in rows]
    for model in MODELS:
        source = ROOT / "eval" / model
        if ids <= {p.name[:-8] for p in (source / "reference").glob("*.gz")}:
            ref = load(source / "reference", rows)
            observations = {
                "answer_start": [r["positions"][:1] for r in ref],
                "all_reference_positions": [r["positions"] for r in ref],
            }
            whitespace = ROOT / "summary" / ("whitespace_" + model + ".json")
            if whitespace.is_file():
                excluded = set(json.loads(whitespace.read_text()))
                observations["first_piece_with_answer_text"] = [
                    [next(p for p in r["positions"] if p["target"] not in excluded)]
                    for r in ref
                ]
            for where, obs in observations.items():
                rounds = len(obs[0][0]["rounds"])
                for k in range(1, rounds):
                    before, after = [], []
                    pairs = []
                    for positions in obs:
                        rr = [
                            (pos["rounds"][k - 1], pos["rounds"][k])
                            for pos in positions
                        ]
                        pairs.extend(rr)
                        before.append(np.mean([a["gold_probability"] for a, b in rr]))
                        after.append(np.mean([b["gold_probability"] for a, b in rr]))
                    iv = interval(np.subtract(after, before), groups)
                    for label in ("all", "previous_top_correct", "previous_top_wrong"):
                        pp = [
                            (a, b)
                            for a, b in pairs
                            if label == "all"
                            or (
                                (a["top"] == a["gold"])
                                == (label == "previous_top_correct")
                            )
                        ]
                        closed.append(
                            dict(
                                model=model,
                                positions=where,
                                previous=k,
                                current=k + 1,
                                previous_condition=label,
                                questions=len(rows),
                                position_denominator=len(pp),
                                top1_repeat=sum(a["top"] == b["top"] for a, b in pp),
                                higher_gold_p=sum(
                                    b["gold_probability"] > a["gold_probability"]
                                    for a, b in pp
                                ),
                                same_top_larger_margin=sum(
                                    a["top"] == b["top"] and b["margin"] > a["margin"]
                                    for a, b in pp
                                ),
                                original_top_strengthened=sum(
                                    b["previous_top_probability"] > a["top_probability"]
                                    for a, b in pp
                                )
                                if all("previous_top_probability" in b for a, b in pp)
                                else None,
                                correct_after=sum(b["top"] == b["gold"] for a, b in pp),
                                gold_p_difference_question_mean=iv["estimate"]
                                if label == "all"
                                else None,
                                ci_low=iv["lo"] if label == "all" else None,
                                ci_high=iv["hi"] if label == "all" else None,
                            )
                        )
        if ids <= {p.name[:-8] for p in (source / "answers").glob("*.gz")}:
            ans = load(source / "answers", rows)
            depths = sorted(
                int(k.split("_")[1])
                for k in ans[0]["answers"]
                if k.startswith("depth_")
            )
            previous = None
            ever = np.zeros(len(ans), dtype=bool)
            for index, d in enumerate(depths):
                rr = [r["answers"][f"depth_{d}"] for r in ans]
                correct = np.array([v["em"] for v in rr])
                free.append(
                    dict(
                        model=model,
                        depth=d,
                        depth_unit="executed_layers"
                        if model in ("ouro", "d112", "d28")
                        else "rounds",
                        n=len(ans),
                        correct=int(correct.sum()),
                        em=correct.mean(),
                        f1=np.mean([v["f1"] for v in rr])
                        if dataset != "GSM8K"
                        else None,
                        capped=sum(v["stop"] == "limit" for v in rr),
                        eos=sum(v["stop"] == "eos" for v in rr),
                        newline=sum(v["stop"] == "newline" for v in rr),
                        generated_tokens_including_stop_mean=np.mean(
                            [len(v["tokens"]) for v in rr]
                        ),
                    )
                )
                if previous is not None:
                    changes.append(
                        dict(
                            model=model,
                            from_depth=depths[index - 1],
                            to_depth=d,
                            denominator=len(rr),
                            **transitions(previous, correct, ever),
                        )
                    )
                ever |= correct
                previous = correct
            micro = [v for v, row in zip(ans, rows) if row["micro"]]
            if micro:
                base = np.array(
                    [v["answers"][f"depth_{depths[-1]}"]["em"] for v in micro]
                )
                for arm in (
                    k for k in micro[0]["answers"] if not k.startswith("depth_")
                ):
                    after = np.array([v["answers"][arm]["em"] for v in micro])
                    fixed = ~base & after
                    lost = base & ~after
                    group = [r["group"] for r in micro]
                    rf, rl = interval(fixed, group), interval(lost, group)
                    flips.append(
                        dict(
                            model=model,
                            condition=arm,
                            n=len(micro),
                            prior_correct=int(base.sum()),
                            prior_wrong=int((~base).sum()),
                            gained=int(fixed.sum()),
                            lost=int(lost.sum()),
                            gained_fraction=rf["estimate"],
                            gained_ci_low=rf["lo"],
                            gained_ci_high=rf["hi"],
                            lost_fraction=rl["estimate"],
                            lost_ci_low=rl["lo"],
                            lost_ci_high=rl["hi"],
                        )
                    )
    dest = ROOT / "summary" / dataset
    for name, data in (
        ("model_answers", free),
        ("model_answer_changes", changes),
        ("model_next_piece", closed),
        ("model_answer_interventions", flips),
    ):
        if data:
            table(dest / (name + ".csv"), data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    main(p.parse_args().dataset)
