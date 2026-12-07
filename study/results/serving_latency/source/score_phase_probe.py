"""Summarize inkling_phase_probe.py: cycle length, phase lock, routes, gates, losses, answers."""

import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results/inkling_schedule/phase_probe"
LATE = np.arange(33, 63)  # 0-indexed rounds 34..63, the endpoints used by the earlier study
MAXLAG = 8


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def lag_profile(D, norm):
    """Median over endpoints 34..63 of |x_t - x_{t-L}| / |x_t|, for L = 1..MAXLAG."""
    return np.array([np.median(D[LATE, LATE - L] / norm[LATE]) for L in range(1, MAXLAG + 1)])


def period_of(med):
    """Smallest lag whose return distance is within 25% of the best lag among 1..8."""
    return int(np.flatnonzero(med <= 1.25 * med.min())[0] + 1)


def question_states(D, norm, overlap):
    med = lag_profile(D, norm)
    P = period_of(med)
    row = {
        "step_over_state": med[0],
        "closest_lag_1to5": int(med[:5].argmin() + 1),
        "closest3": int(med[2] < np.delete(med[:5], 2).min()),
        "period": P,
        "return_over_step": med[P - 1] / med[0],
    }
    for L in range(1, 6):
        row[f"lag{L}_over_state"] = med[L - 1]
        row[f"route_lag{L}"] = np.median(overlap[LATE, LATE - L])
    # Phase lock: which state of the last full late cycle is closest to early round k?
    late = np.arange(64 - P, 64)
    for k in range(2, 13):
        best = late[D[k - 1, late].argmin()] + 1
        row[f"phase_ok_{k}"] = int((best - k) % P == 0) if P > 1 else None
        rbest = late[overlap[k - 1, late].argmax()] + 1
        row[f"route_phase_ok_{k}"] = int((rbest - k) % P == 0) if P > 1 else None
    return row


def states(label, path):
    z = np.load(path)
    rows = []
    for i, item in enumerate(z["items"]):
        r = {"condition": label, "question": str(item)}
        r.update(question_states(z["distance"][i], z["state_norm"][i], z["route_overlap"][i]))
        rows.append(r)
    cyclic = [r for r in rows if r["period"] > 1 and r["return_over_step"] < 0.5]
    s = {
        "condition": label,
        "questions": len(rows),
        "step_over_state": np.median([r["step_over_state"] for r in rows]),
        "closest3": sum(r["closest3"] for r in rows),
        "return_over_step": np.median([r["return_over_step"] for r in rows]),
        "cyclic_questions": len(cyclic),
    }
    for P in range(1, MAXLAG + 1):
        s[f"period_{P}"] = sum(r["period"] == P for r in rows)
    for k in range(2, 13):
        s[f"phase_ok_{k}"] = f"{sum(r[f'phase_ok_{k}'] for r in cyclic)}/{len(cyclic)}"
        s[f"route_phase_ok_{k}"] = f"{sum(r[f'route_phase_ok_{k}'] for r in cyclic)}/{len(cyclic)}"
    for L in range(1, 6):
        s[f"route_lag{L}"] = np.median([r[f"route_lag{L}"] for r in rows])
    ov = z["route_overlap"].mean(0)
    early = [{"condition": label, "round": k, **{f"vs_{j}": ov[k - 1, j - 1] for j in range(1, 13)}} for k in range(1, 13)]
    g = z["gates"]  # [Q, rounds, layers, kinds, (forget, message), (mean, last, abs)]
    gates = []
    for k in range(2, 65):
        gates.append(
            {
                "condition": label,
                "round": k,
                "forget_mean": np.nanmean(g[:, k - 1, :, :, 0, 0]),
                "message_mean": np.nanmean(g[:, k - 1, :, :, 1, 0]),
                "message_abs": np.nanmean(g[:, k - 1, :, :, 1, 2]),
                "forget_last": np.nanmean(g[:, k - 1, :, :, 0, 1]),
                "message_last": np.nanmean(g[:, k - 1, :, :, 1, 1]),
            }
        )
    return s, rows, early, gates


def residue_accuracy(correct, P, first):
    """Late rounds first..63 split by round mod P; each class has the same number of rounds."""
    rounds = np.arange(first, 64)
    assert len(rounds) % P == 0
    return {r: correct[:, rounds[rounds % P == r] - 1].mean() for r in range(P)}


def outputs(label, path):
    z = np.load(path)
    loss = z["heldout_loss"].mean(1)
    correct = z["option_probs"].argmax(-1) == z["gold"][:, None]  # [64, 63]
    s = {"condition": label}
    for k in range(1, len(loss) + 1):
        s[f"loss_{k}"] = loss[k - 1]
    for k in range(1, 13):
        s[f"acc_{k}"] = correct[:, k - 1].mean()
    for P, first in ((2, 34), (3, 34), (4, 32), (5, 34)):
        acc = residue_accuracy(correct, P, first)
        for r, a in acc.items():
            s[f"late_mod{P}_r{r}"] = a
        s[f"late_mod{P}_gap"] = max(acc.values()) - min(acc.values())
    # Bootstrap over questions for the largest mod-3 and mod-4 gaps.
    rng = np.random.default_rng(9882)
    ix = rng.integers(64, size=(10000, 64))
    for P, first in ((3, 34), (4, 32)):
        rounds = np.arange(first, 64)
        per_q = np.stack([correct[:, rounds[rounds % P == r] - 1].mean(1) for r in range(P)], 1)  # [64, P]
        hi, lo = per_q.mean(0).argmax(), per_q.mean(0).argmin()
        diff = per_q[:, hi] - per_q[:, lo]
        s[f"late_mod{P}_best_minus_worst_ci"] = "{:.3f}-{:.3f}".format(*np.quantile(diff[ix].mean(1), [0.025, 0.975]))
    per_round = [{"condition": label, "round": k, "accuracy": correct[:, k - 1].mean()} for k in range(1, 64)]
    return s, per_round


def main():
    S, Q, E, G, O, A = [], [], [], [], [], []
    for model in ("inkling-2-mini", "tml-d24-varloop-research"):
        folder = OUT / model
        prefix = "" if model == "inkling-2-mini" else "variable:"
        for p in sorted(folder.glob("states_*.npz")):
            if p.name.endswith(".tmp.npz"):
                continue
            s, q, e, g = states(prefix + p.stem.removeprefix("states_"), p)
            S.append(s), Q.extend(q), E.extend(e), G.extend(g)
        for p in sorted(folder.glob("outputs_*.npz")):
            if p.name.endswith(".tmp.npz"):
                continue
            o, a = outputs(prefix + p.stem.removeprefix("outputs_"), p)
            O.append(o), A.extend(a)
    for name, rows in (
        ("summary_states.csv", S),
        ("by_question_states.csv", Q),
        ("route_overlap_rounds1_12.csv", E),
        ("gates_by_round.csv", G),
        ("summary_outputs.csv", O),
        ("accuracy_by_round.csv", A),
    ):
        if rows:
            write(OUT / name, rows)
    return S, O


if __name__ == "__main__":
    S, O = main()
    for s in S:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    for o in O:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()})
