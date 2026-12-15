"""Summarize inkling_gate_intervention.py."""

import csv
from pathlib import Path

import numpy as np
from score_phase_probe import question_states, residue_accuracy, write

OUT = Path(__file__).resolve().parent / "results/inkling_schedule/phase_probe/gate_intervention"


def shift(C, norm, rounds):
    """Per question: is perturbed round t closest to baseline round t-1, t or t+1?"""
    m = {s: np.median(C[rounds - 1, rounds - 1 + s] / norm[rounds - 1]) for s in (-1, 0, 1)}
    return min(m, key=m.get), m[0]


def states(path):
    z = np.load(path)
    rows = []
    for i, item in enumerate(z["items"]):
        r = {"question": str(item)}
        r.update(question_states(z["distance"][i], z["state_norm"][i], z["route_overlap"][i]))
        r["late_shift"], r["late_same_round_distance"] = shift(
            z["cross_to_baseline"][i], z["state_norm"][i], np.arange(35, 64)
        )
        r["early_shift"], r["early_same_round_distance"] = shift(
            z["cross_to_baseline"][i], z["state_norm"][i], np.arange(6, 13)
        )
        rows.append(r)
    s = {
        "step_over_state": np.median([r["step_over_state"] for r in rows]),
        "closest3": sum(r["closest3"] for r in rows),
        "no_period": sum(r["period"] == 1 for r in rows),
        "period3": sum(r["period"] == 3 for r in rows),
        "route_lag1": np.median([r["route_lag1"] for r in rows]),
        "route_lag3": np.median([r["route_lag3"] for r in rows]),
        "late_distance_to_baseline_same_round": np.median([r["late_same_round_distance"] for r in rows]),
    }
    for name in ("late_shift", "early_shift"):
        for v in (-1, 0, 1):
            s[f"{name}_{v:+d}"] = sum(r[name] == v for r in rows)
    g = z["gates"][..., 1, 0]  # message gate mean
    for k in range(2, 13):
        s[f"gate_{k}"] = np.nanmean(g[:, k - 1])
    for res in (1, 2, 0):
        s[f"gate_late_r{res}"] = np.nanmean(g[:, [k - 1 for k in range(34, 64) if k % 3 == res]])
    return s, rows


def outputs(path):
    z = np.load(path)
    loss = z["heldout_loss"].mean(1)
    correct = z["option_probs"].argmax(-1) == z["gold"][:, None]
    s = {f"loss_{k}": loss[k - 1] for k in range(1, 13)}
    s.update({f"acc_{k}": correct[:, k - 1].mean() for k in range(1, 13)})
    acc = residue_accuracy(correct, 3, 34)
    for r in (1, 2, 0):
        s[f"late_r{r}"] = acc[r]
    s["late_gap"] = max(acc.values()) - min(acc.values())
    rounds = np.arange(34, 64)
    per_q = np.stack([correct[:, rounds[rounds % 3 == r] - 1].mean(1) for r in range(3)], 1)
    hi, lo = per_q.mean(0).argmax(), per_q.mean(0).argmin()
    ix = np.random.default_rng(9882).integers(64, size=(10000, 64))
    s["late_gap_ci"] = "{:.3f}-{:.3f}".format(*np.quantile((per_q[:, hi] - per_q[:, lo])[ix].mean(1), [0.025, 0.975]))
    s["late_mean"] = correct[:, rounds - 1].mean()
    return s


def main():
    summary, by_q = [], []
    for p in sorted(OUT.glob("states_*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        weights, rule = p.stem.removeprefix("states_").split("__")
        s, rows = states(p)
        o = OUT / f"outputs_{weights}__{rule}.npz"
        row = {"weights": weights, "intervention": rule, **s, **(outputs(o) if o.exists() else {})}
        summary.append(row)
        by_q.extend({"weights": weights, "intervention": rule, **r} for r in rows)
    write(OUT / "summary.csv", summary)
    write(OUT / "by_question.csv", by_q)
    return summary


if __name__ == "__main__":
    for r in main():
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
