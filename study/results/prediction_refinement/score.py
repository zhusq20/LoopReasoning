"""Recompute descriptive statistics from the frozen per-question measurements."""

import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEPTHS = {
    "ouro-1.4b": 4,
    "ouro-2.6b": 4,
    "huginn-0125": 32,
    "parcae-770m": 8,
    "dory1.0-4b-bf16": 2,
    "inkling-2-mini": 3,
    "tml-d24-varloop-research": 3,
    "inkling-2-mini-base": 3,
}


def load():
    models = defaultdict(dict)
    with gzip.open(ROOT / "measurements.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            model, key, gold = row["model"], row["key"], row["gold"]
            assert key not in models[model]
            answers = row["answers"].split("|")
            mid = set(row["intermediates"].split("|"))
            p = list(map(float, row["trajectory"].split("|")))
            assert len(answers) == len(p) == DEPTHS[model]
            assert gold not in mid and all(0 <= x <= 1 for x in p)
            assert len(set(row["first_five"].split("|"))) == 5
            # Keep the prefix-matched comparison separate from the depth sweep.
            early = float(row["matched_first"]) - float(row["control"])
            assert int(row["donors"]) > 0
            row.update(
                corrected=answers[0] != gold and answers[-1] == gold,
                always_correct=all(a == gold for a in answers),
                mid_first=gold in answers
                and bool(mid.intersection(answers[: answers.index(gold)])),
                early=early,
                gain=p[-1] - p[0],
                first=p[0],
                last=p[-1],
            )
            models[model][key] = row
    assert set(models) == set(DEPTHS)
    labels = [
        {k: (r["gold"], r["intermediates"]) for k, r in rows.items()}
        for rows in models.values()
    ]
    assert len(labels[0]) == 714 and all(x == labels[0] for x in labels)
    return models


def interval(values, rng):
    samples = rng.choice(values, size=(5000, len(values))).mean(axis=1)
    return [round(x, 3) for x in np.percentile(samples, [2.5, 97.5])]


def summarize(model, cohort, rows, rng):
    def col(key):
        return np.array([r[key] for r in rows])

    s, g = 100 * col("early"), 100 * col("gain")
    positive = (s > 0) & (g > 0)
    mid = col("mid_first")
    lo, hi = interval(s, rng)
    gl, gh = interval(g, rng)
    return dict(
        model=model,
        cohort=cohort,
        n=len(rows),
        first_pct=round(col("first").mean() * 100, 3),
        last_pct=round(col("last").mean() * 100, 3),
        early_pp=round(s.mean(), 3),
        early_lo=lo,
        early_hi=hi,
        gain_pp=round(g.mean(), 3),
        gain_lo=gl,
        gain_hi=gh,
        rising=(g > 0).sum(),
        both_positive=positive.sum(),
        mid_before_gold=mid.sum(),
        overlap=(positive & mid).sum(),
        gold_in_first_five=sum(r["gold"] in r["first_five"].split("|") for r in rows),
    )


def two_step(model, rows, rng):
    # One intermediate and one final value. Match the digit lengths of both.
    groups = defaultdict(list)
    for r in rows:
        if "|" not in r["intermediates"]:
            key = r["key"].split(":")[0], len(r["gold"]), len(r["intermediates"])
            groups[key].append(r)
    for k in (3, 5):
        scores = []
        for group in groups.values():
            if len(group) < 2:
                continue
            for r in group:
                if not r["corrected"]:
                    continue
                targets = r["gold"], r["intermediates"]

                def hits(other):
                    top = other["first_five"].split("|")[:k]
                    return [int(t in top) for t in targets]

                controls = [hits(o) for o in group if o is not r]
                scores.append(hits(r) - np.mean(controls, axis=0))
        gold, mid = np.asarray(scores).T * 100
        lo, hi = interval(gold - mid, rng)
        yield dict(
            model=model,
            top=k,
            n=len(scores),
            gold_excess_pp=round(gold.mean(), 3),
            mid_excess_pp=round(mid.mean(), 3),
            gap_pp=round((gold - mid).mean(), 3),
            gap_lo=lo,
            gap_hi=hi,
        )


def write(name, data):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    rng = np.random.default_rng(20261215)
    summary, checks = [], []
    for model, records in load().items():
        rows = list(records.values())
        for cohort in ("all", "corrected", "always_correct"):
            subset = [r for r in rows if cohort == "all" or r[cohort]]
            if subset:
                summary.append(summarize(model, cohort, subset, rng))
        checks.extend(two_step(model, rows, rng))
    write("summary.csv", summary)
    write("two_step.csv", checks)
