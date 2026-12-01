"""Score natural questions, with all training conditions and depths paired by question."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

from loop_roles_data import load_items

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "pretraining_depth_window"


def write(name, rows):
    with (OUT / name).open("w") as f:
        dest = csv.DictWriter(f, fieldnames=rows[0].keys())
        dest.writeheader()
        dest.writerows(rows)


def paired_interval(values, groups):
    # Resample matched subject pairs on MQuAKE and individual questions on ARC / math.
    _, idx = np.unique(groups, return_inverse=True)
    n = np.bincount(idx)
    sums = np.bincount(idx, weights=values)
    draw = np.random.default_rng(20261129).integers(len(n), size=(10000, len(n)))
    return np.quantile(sums[draw].sum(1) / n[draw].sum(1), [.025, .975]).tolist()


def inkling():
    items = load_items()
    results, vectors = [], {}
    for name in ["inkling-2-mini", "tml-d24-varloop-research"]:
        with gzip.open(ROOT / "results/loop_roles" / name / "greedy.json.gz", "rt") as f:
            answers = json.load(f)
        correct = np.array([[a["answer"] == q["values"][-1] for a in answers[q["key"]]] for q in items])
        vectors[name] = correct
        for d, e in [(3, 5), (5, 10), (3, 10)]:
            a, b = correct[:, d-1], correct[:, e-1]
            delta = b.astype(int) - a
            lo, hi = paired_interval(delta, [q["key"] for q in items])
            results.append(dict(model=name, d=d, e=e, n=len(a), correct_d=a.sum(),
                                correct_e=b.sum(), fix=(delta == 1).sum(), damage=(delta == -1).sum(),
                                net_pp=100*delta.mean(), lo_pp=100*lo, hi_pp=100*hi))
    write("inkling_answers.csv", results)
    a, b = vectors.values()
    common = []
    for val in [False, True]:
        mask = (a[:, 2] == val) & (b[:, 2] == val)
        y, z = a[mask, 4], b[mask, 4]
        lo, hi = paired_interval(z.astype(int)-y, np.array([q["key"] for q in items])[mask])
        common.append(dict(both_correct_at_3=val, n=mask.sum(), fixed_correct_at_5=y.sum(),
                           mixed_correct_at_5=z.sum(), difference_pp=100*(z.mean()-y.mean()),
                           lo_pp=100*lo, hi_pp=100*hi))
    write("inkling_same_start.csv", common)


def continuation():
    results, comparisons = [], []
    vectors, fingerprint = {}, {}
    for p in sorted(OUT.glob("*_*.json")):
        run = json.loads(p.read_text())
        name = (run["schedule"], run["window"], run["repeat"])
        sig = (run["manifest"], run["data_sha256"])
        assert fingerprint.setdefault(run["repeat"], sig) == sig
        for when in ("baseline", "after"):
            if when not in run:
                continue
            label = ("original", "original", -1) if when == "baseline" else name
            for task in ("arc", "composed", "bridge_given"):
                batch = sorted((r for r in run[when] if r["task"] == task), key=lambda r: r["id"])
                groups = [r["group"] for r in batch]
                choices = np.array([r["choice"] for r in batch])
                correct = choices == np.array([r["gold"] for r in batch])[:, None]
                moves = np.array([r["residual"] for r in batch])
                for d, e in [(8, 12), (8, 16), (12, 16), (8, 32)]:
                    i, j = (run["depths"].index(k) for k in [d, e])
                    delta = correct[:, j].astype(int) - correct[:, i]
                    lo, hi = paired_interval(delta, groups)
                    results.append(dict(schedule=label[0], window=label[1], repeat=label[2],
                                        task=task, d=d, e=e, n=len(groups), correct_d=correct[:, i].sum(),
                                        correct_e=correct[:, j].sum(), fix=(delta==1).sum(),
                                        damage=(delta==-1).sum(), net_pp=100*delta.mean(),
                                        lo_pp=100*lo, hi_pp=100*hi, most_selected_at_e="ABCDE"[np.bincount(choices[:, j]).argmax()],
                                        most_selected_count_at_e=np.bincount(choices[:, j]).max(),
                                        median_step_at_e_pct=100*np.median(moves[:, j]),
                                        count_step_at_e_below_1pct=np.sum(moves[:, j] < .01),
                                        median_drift_24_32_pct=100*np.median([r["net_24_32"] for r in batch])))
                    vectors[label, task, d, e] = (delta, groups)
    write("continuation.csv", results)
    for task in ("arc", "composed", "bridge_given"):
        for d, e in [(8, 12), (8, 16), (12, 16), (8, 32)]:
            deltas = {}
            for schedule in ["fixed", "mixed"]:
                for window in ["full", "last2"]:
                    x, groups = vectors[(schedule, window, 0), task, d, e]
                    y, groups2 = vectors[(schedule, window, 1), task, d, e]
                    assert groups == groups2
                    deltas[schedule, window] = (x+y)/2
            mixed = deltas["mixed","full"]-deltas["fixed","full"]
            short = deltas["fixed","last2"]-deltas["fixed","full"]
            interaction = deltas["mixed","last2"]-deltas["fixed","last2"]-mixed
            for effect, a in [("mixed_at_full",mixed),("last2_at_fixed",short),
                              ("last2_at_mixed",short+interaction),("mixed_at_last2",mixed+interaction),
                              ("interaction",interaction)]:
                lo, hi = paired_interval(a, groups)
                comparisons.append(dict(task=task, d=d, e=e, effect=effect, net_pp=100*a.mean(),
                                        lo_pp=100*lo, hi_pp=100*hi))
    write("paired_effects.csv", comparisons)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    inkling()
    continuation()
