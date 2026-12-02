"""Compare late-pass cycles across looped models on the same 32 prompts."""

from pathlib import Path

import numpy as np
from score_phase_probe import period_of, write

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "loop_period_models"
LATE = np.arange(33, 63)  # 0-indexed passes 34..63
MODELS = [
    ("inkling-2-mini", ROOT / "inkling_schedule/phase_probe/inkling-2-mini/states_released.npz"),
    ("tml-d24-varloop-research", ROOT / "inkling_schedule/phase_probe/tml-d24-varloop-research/states_released.npz"),
    ("ouro-1.4b", OUT / "ouro-1.4b.npz"),
    ("ouro-2.6b", OUT / "ouro-2.6b.npz"),
    ("dory1.0-4b-bf16", OUT / "dory1.0-4b-bf16.npz"),
    ("parcae-770m", OUT / "parcae-770m.npz"),
    ("huginn-0125", OUT / "huginn-0125.npz"),
]


def per_question(D, N):
    med = np.array([np.median(D[LATE, LATE - L] / N[LATE]) for L in range(1, 9)])
    P = period_of(med)
    return {
        "step_over_state": med[0],
        "closest_lag_1to5": int(med[:5].argmin() + 1),
        "period": P,
        "return_over_step": med[P - 1] / med[0],
        **{f"lag{L}_over_state": med[L - 1] for L in range(1, 9)},
    }


def main():
    summary, rows = [], []
    for name, path in MODELS:
        if not path.exists():
            continue
        z = np.load(path)
        qs = [per_question(z["distance"][i], z["state_norm"][i]) for i in range(len(z["items"]))]
        for item, q in zip(z["items"], qs):
            rows.append({"model": name, "question": str(item), **q})
        cyclic = [q for q in qs if q["period"] > 1 and q["return_over_step"] < 0.5]
        s = {
            "model": name,
            "questions": len(qs),
            "step_over_state": np.median([q["step_over_state"] for q in qs]),
            "cyclic_questions": len(cyclic),
            "median_return_over_step": np.median([q["return_over_step"] for q in qs]),
        }
        for P in range(1, 9):
            s[f"period_{P}"] = sum(q["period"] == P for q in qs)
        for L in range(1, 6):
            s[f"closest_lag_{L}"] = sum(q["closest_lag_1to5"] == L for q in qs)
        for L in range(1, 9):
            s[f"lag{L}_over_state"] = np.median([q[f"lag{L}_over_state"] for q in qs])
        if "archive_max_relative_difference" in z:
            s["archive_max_relative_difference"] = float(z["archive_max_relative_difference"])
        summary.append(s)
    write(OUT / "summary.csv", summary)
    write(OUT / "by_question.csv", rows)
    return summary


if __name__ == "__main__":
    for s in main():
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
