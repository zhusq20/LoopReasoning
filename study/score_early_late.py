"""Question-paired early/late estimates, cluster intervals and depth-curve correlations."""

import argparse
import csv
import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results/early_late_loop"


def getrow(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def load(folder, rows):
    with ThreadPoolExecutor(24) as pool:
        return list(pool.map(getrow, [folder / (r["id"] + ".json.gz") for r in rows]))


def interval(values, groups, stat="mean"):
    a = np.asarray(values, dtype=np.float64)
    g = np.asarray(groups)
    good = np.isfinite(a)
    a, g = a[good], g[good]
    if not len(a):
        return dict(n=0, groups=0, estimate=None, lo=None, hi=None)
    labels, codes, counts = np.unique(g, return_inverse=True, return_counts=True)
    sums = np.bincount(codes, weights=a)
    rng = np.random.default_rng(20261202)
    reps = []
    if stat == "median" and counts.max() > 1:
        sorted_idx = np.argsort(a)
        ordered = a[sorted_idx]
    for _ in range(100):
        ix = rng.integers(len(labels), size=(100, len(labels)))
        if stat == "mean":
            vals = sums[ix].sum(1) / counts[ix].sum(1)
        elif counts.max() == 1:
            vals = np.median(sums[ix], axis=1)
        else:
            weights = np.stack(
                [np.bincount(draw, minlength=len(labels)) for draw in ix]
            )[:, codes[sorted_idx]]
            cs = weights.cumsum(1)
            n = cs[:, -1]
            low = (cs > ((n - 1) // 2)[:, None]).argmax(1)
            high = (cs > (n // 2)[:, None]).argmax(1)
            vals = (ordered[low] + ordered[high]) / 2
        reps.extend(vals.tolist())
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return dict(
        n=len(a),
        groups=len(labels),
        estimate=float(np.mean(a) if stat == "mean" else np.median(a)),
        lo=lo,
        hi=hi,
    )


def corr(a, b):
    varying = (np.ptp(a, axis=-1) > 0) & (np.ptp(b, axis=-1) > 0)
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.divide(
        (a * b).sum(-1), den, out=np.full_like(den, np.nan), where=(den != 0) & varying
    )


def residual(a, x):
    centered = x - x.mean()
    return a - (a * centered).sum(-1, keepdims=True) * centered / (centered @ centered)


def alignment(o, d):
    n = len(o)
    x = np.arange(28)
    xx = np.linspace(0, 111, 28)
    whole = d[:, np.floor(xx).astype(int)] * (1 - xx % 1) + d[
        :, np.ceil(xx).astype(int)
    ] * (xx % 1)
    avg = d.reshape(n, 28, 4).mean(-1)
    blocks = d.reshape(n, 4, 28)
    o = o.reshape(n, 4, 28)
    out = {}
    for name, small in (("linear", whole), ("average4", avg), ("detrended", whole)):
        a, b, p = o, blocks, small
        if name == "detrended":
            a, b, p = (residual(t, x) for t in (a, b, p))
        all_corr = corr(a[:, :, None, :], b[:, None, :, :])
        entire = corr(a, p[:, None, :])
        diff = all_corr.diagonal(axis1=1, axis2=2) - entire
        out[name] = (all_corr, entire, diff)
    return out, corr(o[:, :, None, :], o[:, None, :, :])


def table(path, rows):
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with temporary.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    temporary.replace(path)


def summarize(dataset, intervention):
    rows = [
        r
        for r in map(json.loads, (ROOT / "inputs/eval.jsonl").open())
        if r["dataset"] == dataset and (not intervention or r["micro"])
    ]
    dest = ROOT / "summary" / dataset
    dest.mkdir(parents=True, exist_ok=True)
    groups = [r["group"] for r in rows]
    phase = "intervention" if intervention else "trace"
    lookup = {m: load(ROOT / "eval" / m / phase, rows) for m in ("ouro", "d112")}
    for arr in lookup.values():
        assert all(
            r["id"] == s["id"] and r["group"] == s["group"]
            for r, s in zip(rows, arr, strict=True)
        )
    stats = []

    def report(model, metric, values, stat="mean"):
        stats.append(
            dict(
                model=model, metric=metric, stat=stat, **interval(values, groups, stat)
            )
        )

    if intervention:
        q = []
        for j, r in enumerate(rows):
            v = dict(id=r["id"], group=r["group"])
            for m, arr in lookup.items():
                item = arr[j]
                for a, res in item["conditions"].items():
                    v[m + "_" + a] = res["H"]
                v[m + "_eta"] = item["eta"]
                v[m + "_relative_dose"] = item["eta"] / item["h1"]
                v[m + "_late_minus_early"] = v[m + "_equal_L"] - v[m + "_equal_E"]
            assert np.isclose(
                v["ouro_relative_dose"], v["d112_relative_dose"], rtol=2e-6
            )
            v["paired_difference"] = (
                v["ouro_late_minus_early"] - v["d112_late_minus_early"]
            )
            q.append(v)
        for m, arr in lookup.items():
            for a in arr[0]["conditions"]:
                v = [r[m + "_" + a] for r in q]
                report(m, a + "_H", v)
                report(m, a + "_abs_H", np.abs(v))
            report(m, "late_minus_early", [r[m + "_late_minus_early"] for r in q])
        report("ouro_minus_d112", "primary", [r["paired_difference"] for r in q])
        table(dest / "per_question_causal.csv", q)
    else:
        for m, arr in lookup.items():
            measures = [r["movement"] for r in arr]
            for key in (
                "relative",
                "absolute",
                "before",
                "fixed",
                "angle_deg",
                "path_length",
            ):
                for i in (1, 3):
                    report(
                        m,
                        f"{key}_segment_{i + 1}",
                        [r[i][key] for r in measures],
                        "median",
                    )
                report(
                    m,
                    key + "_late_minus_early",
                    [r[-1][key] - r[1][key] for r in measures],
                    "median",
                )
            report(
                m,
                "late_shorter",
                [r[-1]["absolute"] < r[1]["absolute"] for r in measures],
            )
        if dataset != "GSM8K":
            q = [dict(id=r["id"], group=r["group"]) for r in rows]
            for col, label in enumerate(("all", "answer_position")):
                o, d = (
                    np.asarray([r["entropy"] for r in lookup[m]])[:, :, col]
                    for m in ("ouro", "d112")
                )
                for model, curves in (("ouro", o), ("d112", d)):
                    for i, block in enumerate(np.split(curves, 4, axis=1), 1):
                        report(
                            model,
                            f"{label}_segment{i}_entropy_amplitude",
                            np.ptp(block, axis=1),
                            "median",
                        )
                align, within = alignment(o, d)
                for method, (mat, whole, diff) in align.items():
                    for i in range(4):
                        for j in range(4):
                            report(
                                "pair",
                                f"{label}_{method}_ouro{i + 1}_d112seg{j + 1}",
                                mat[:, i, j],
                            )
                        report(
                            "pair", f"{label}_{method}_ouro{i + 1}_whole", whole[:, i]
                        )
                        report(
                            "pair",
                            f"{label}_{method}_difference_round{i + 1}",
                            diff[:, i],
                        )
                    avg = diff.mean(1)
                    report("pair", f"{label}_{method}_difference_mean4", avg)
                    for r, num in zip(q, avg):
                        r[label + "_" + method + "_difference_mean4"] = num
                for i in range(4):
                    for j in range(i + 1, 4):
                        report("ouro", f"{label}_r{i + 1}_r{j + 1}", within[:, i, j])
            table(dest / "per_question_alignment.csv", q)
        curves = []
        for m, arr in lookup.items():
            for j in range(112):
                curves.append(
                    dict(
                        model=m,
                        depth=j + 1,
                        number=len(arr),
                        layer_step=np.mean([r["layer_steps"][j] for r in arr]),
                        entropy=np.mean([r["entropy"][j][0] for r in arr])
                        if dataset != "GSM8K"
                        else "",
                        entropy_last=np.mean([r["entropy"][j][1] for r in arr])
                        if dataset != "GSM8K"
                        else "",
                    )
                )
        table(dest / "layers.csv", curves)
    table(dest / (phase + ".csv"), stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("2Wiki", "MuSiQue", "GSM8K"))
    p.add_argument("--intervention", action="store_true")
    a = p.parse_args()
    summarize(a.dataset, a.intervention)
