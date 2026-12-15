"""Report complete model-by-corpus measurements and multiplicity-adjusted paired contrasts."""

import argparse
import json

import numpy as np

from early_late_coverage import MODELS
from early_late_report import inputs, round_end_layers
from score_early_late import ROOT, interval, load, table


def signflip(values, groups, statistic="mean"):
    v = np.asarray(values, dtype=float)
    den = len(v)
    _, g = np.unique(groups, return_inverse=True)
    totals = np.bincount(g, weights=v)
    observed = abs(np.median(v) if statistic == "median" else v.mean())
    rng = np.random.default_rng(20261202)
    extreme = 0
    for _ in range(100):
        flips = 2 * rng.integers(2, size=(100, len(totals))) - 1
        permuted = (
            np.median(flips[:, g] * v, axis=1)
            if statistic == "median"
            else flips @ totals / den
        )
        extreme += (np.abs(permuted) >= observed - 1e-12).sum()
    return (1 + extreme) / 10001


def holm(rows, field):
    eligible = sorted([r for r in rows if r[field] is not None], key=lambda r: r[field])
    bound = 0
    for i, r in enumerate(eligible):
        # Count the entire prespecified family even when reporting an in-progress snapshot.
        bound = max(bound, min(1, (11 - i) * r[field]))
        r[field + "_holm"] = bound


def main(ds, include_partial):
    rows = [r for r in inputs("eval") if r["dataset"] == ds]
    micro = [r for r in rows if r["micro"]]
    out = []
    rounds, attention = [], []
    windows = json.loads((ROOT / "attention_windows.json").read_text())
    dest = ROOT / "summary" / ds
    for m in MODELS:
        folder = ROOT / "eval" / m
        files = set(p.name[:-8] for p in (folder / "trace").glob("*.json.gz"))
        if not all(r["id"] in files for r in rows):
            if include_partial:
                continue
            raise ValueError(f"{m} trajectory incomplete for {ds}")
        data = load(folder / "trace", rows)
        for k, block in enumerate(zip(*(r["movement"] for r in data), strict=True)):
            rec = dict(model=m, update_ends_at_round=k + 1, n=len(block))
            for field in (
                "before",
                "absolute",
                "relative",
                "fixed",
                "angle_deg",
                "parallel",
                "orthogonal",
            ):
                valid = [v[field] for v in block if v[field] is not None]
                rec[field + "_median"] = np.median(valid) if valid else None
                rec[field + "_undefined"] = len(block) - len(valid)
            rounds.append(rec)
        if ds != "GSM8K":
            physical = data[0].get("physical")
            if physical is None:
                physical = list(range(len(data[0]["entropy"])))
                if m == "ouro":
                    physical = [i % 28 for i in physical]
            ends = round_end_layers(m, data[0])
            core_start = physical[ends[0]] if m not in ("ouro", "d112", "d28") else 0
            scope = windows.get(m)
            for j, obs in enumerate(zip(*(r["entropy"] for r in data), strict=True)):
                valid = [v for v in obs if v is not None]
                kind = (
                    scope["physical_layers"][physical[j]] if scope else "full_attention"
                )
                attention.append(
                    dict(
                        model=m,
                        executed_layer=j + 1,
                        physical_layer=physical[j] + 1,
                        stage="prelude"
                        if j < core_start
                        else "coda"
                        if j >= ends[-1]
                        else "segment"
                        if m in ("d112", "d28")
                        else "loop",
                        round_or_segment=next(
                            (i + 1 for i, end in enumerate(ends) if j < end), None
                        )
                        if j >= core_start
                        else None,
                        attention_type=kind,
                        window_tokens=scope["window_tokens"]
                        if "sliding" in kind
                        else None,
                        valid_questions=len(valid),
                        entropy_all_positions=np.mean([v[0] for v in valid])
                        if valid
                        else None,
                        entropy_answer_position=np.mean([v[1] for v in valid])
                        if valid
                        else None,
                    )
                )
        g = [r["group"] for r in data]
        e = [r["movement"][1] for r in data]
        late = [r["movement"][-1] for r in data]
        single = m.startswith("dory")
        values = (
            np.array([b["fixed"] - a["fixed"] for a, b in zip(e, late)])
            if not single
            else None
        )
        rec = dict(
            model=m,
            dataset=ds,
            n=len(data),
            groups=len(set(g)),
            observed_median_seconds_per_question=np.median(
                [r["seconds"] for r in data]
            ),
            peak_allocated_GiB=max(r["peak_bytes"] for r in data) / 2**30,
            max_prompt_tokens=max(len(r["prompt_ids"]) for r in data),
            single_update=single,
            early_absolute=np.median([r["absolute"] for r in e]),
            late_absolute=np.median([r["absolute"] for r in late]),
            early_relative=np.median([r["relative"] for r in e]),
            late_relative=np.median([r["relative"] for r in late]),
            late_shorter=None
            if single
            else sum(b["absolute"] < a["absolute"] for a, b in zip(e, late)),
            fixed_diff=None,
            ci_low=None,
            ci_high=None,
            p_fixed=None,
            p_fixed_holm=None,
        )
        if values is not None:
            iv = interval(values, g, "median")
            rec.update(fixed_diff=iv["estimate"], ci_low=iv["lo"], ci_high=iv["hi"])
            if m not in ("ouro", "d112"):
                rec["p_fixed"] = signflip(values, g, "median")
        out.append(rec)
    if out:
        holm(out, "p_fixed")
        table(dest / "model_geometry.csv", out)
        table(dest / "model_rounds.csv", rounds)
        if attention:
            table(dest / "model_attention.csv", attention)
    if not micro:
        return
    out = []
    for m in MODELS:
        folder = ROOT / "eval" / m
        ready = set(p.name[:-8] for p in (folder / "intervention").glob("*.json.gz"))
        if not all(r["id"] in ready for r in micro):
            if include_partial:
                continue
            raise ValueError(f"{m} interventions incomplete for {ds}")
        data = load(folder / "intervention", micro)
        g = [r["group"] for r in data]
        cond = [r["conditions"] for r in data]
        for arm in cond[0]:
            if arm in ("normal", "zero_E", "zero_L"):
                continue
            v = [c[arm]["H"] for c in cond]
            iv = interval(v, g)
            out.append(
                dict(
                    model=m,
                    condition=arm,
                    n=len(v),
                    groups=iv["groups"],
                    signed=iv["estimate"],
                    ci_low=iv["lo"],
                    ci_high=iv["hi"],
                    mean_absolute=np.mean(np.abs(v)),
                    zero_write=sum(c[arm]["actual_write"] == 0 for c in cond),
                    p_effect=None,
                    p_effect_holm=None,
                )
            )
        if "equal_L" in cond[0]:
            v = [c["equal_L"]["H"] - c["equal_E"]["H"] for c in cond]
            iv = interval(v, g)
            out.append(
                dict(
                    model=m,
                    condition="equal_L_minus_E",
                    n=len(v),
                    groups=iv["groups"],
                    signed=iv["estimate"],
                    ci_low=iv["lo"],
                    ci_high=iv["hi"],
                    mean_absolute=np.mean(np.abs(v)),
                    zero_write=None,
                    p_effect=signflip(v, g) if m not in ("ouro", "d112") else None,
                    p_effect_holm=None,
                )
            )
    if out:
        holm(out, "p_effect")
        table(dest / "model_interventions.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument(
        "--complete-models",
        action="store_true",
        help="Report only models covering every requested question.",
    )
    a = p.parse_args()
    main(a.dataset, a.complete_models)
