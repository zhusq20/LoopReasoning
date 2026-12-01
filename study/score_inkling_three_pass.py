"""Test pass alignment within prompts and compare normal and fixed expert selection."""

import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results/loop64_distance"


def read(path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def write(filename, records):
    with (OUT / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def prompt_metrics(data, cohort):
    k = data["pass"]
    assert np.array_equal(k, np.arange(1, 65))
    window = (k >= 34) & (k <= 63)
    lag = [data["distance_from_previous"]] + [data[f"lag_{n}"] for n in (2, 3, 4, 5, 6)]
    norm = data["state_norm"][window]
    row = dict(model=data["model"][0], prompt=data["prompt"][0], cohort=cohort)
    for n, delta in enumerate(lag, 1):
        row[f"lag{n}_over_state"] = np.median(delta[window] / norm)
    prev_norm = data["state_norm"][np.flatnonzero(window) - 1]
    radial_fraction = ((norm - prev_norm) / lag[0][window]) ** 2
    assert np.all(radial_fraction <= 1 + 1e-12)
    row["direction_share_of_squared_step"] = np.median(1 - radial_fraction)
    row["lag3_over_lag1"] = np.median(lag[2][window] / lag[0][window])
    row["lag3_closest_among_1_to_5"] = int(
        row["lag3_over_state"] < min(row[f"lag{n}_over_state"] for n in (1, 2, 4, 5))
    )
    for end in (62, 63, 64):
        d = data[f"distance_to_{end}"]
        assert d[end - 1] == 0 and d[0] > 0
        # Compare nine observations per phase. The endpoint never enters the window.
        medians = [
            np.median(d[(k >= 34) & (k <= 60) & (k % 3 == phase)] / d[0]) for phase in range(3)
        ]
        phase = end % 3
        row[f"closest_phase_matches_{end}"] = int(
            medians[phase] < min(medians[(phase + 1) % 3], medians[(phase + 2) % 3])
        )
        if end == 64:
            row["matched_phase_distance"] = medians[phase]
            row["other_phase_distance"] = (medians[(phase + 1) % 3] + medians[(phase + 2) % 3]) / 2
            row["phase_gap"] = row["other_phase_distance"] - row["matched_phase_distance"]
    return row


def score():
    records = []
    fixed_curves = {}
    for model, cohort, indices in (
        ("inkling-2-mini", "original", range(8)),
        ("inkling-2-mini", "replication", range(8, 32)),
        ("tml-d24-varloop-research", "original", range(8)),
    ):
        folder = OUT / ("replication" if cohort == "replication" else "prompts")
        for task in ("arc", "gsm"):
            for i in indices:
                path = folder / f"{model}_{task}-{i}.csv"
                data = read(path)
                records.append(prompt_metrics(data, cohort))
                if model == "inkling-2-mini":
                    fixed_curves.setdefault(cohort, []).append(data["distance_relative_to_pass_1"])
    write("inkling_by_prompt.csv", records)
    fixed_curves["combined"] = fixed_curves["original"] + fixed_curves["replication"]
    medians = {name: np.median(curves, axis=0) for name, curves in fixed_curves.items()}
    write(
        "inkling_sample_curves.csv",
        [
            {"pass": k + 1, **{name: values[k] for name, values in medians.items()}}
            for k in range(64)
        ],
    )
    rng = np.random.default_rng(92317)
    groups = []
    for model, cohort in dict.fromkeys((r["model"], r["cohort"]) for r in records):
        rows = [r for r in records if (r["model"], r["cohort"]) == (model, cohort)]
        n = len(rows)
        summary = dict(model=model, cohort=cohort, prompts=n)
        # Keep the two datasets equally represented. Resample whole prompts.
        half = n // 2
        assert all(r["prompt"].startswith("arc") for r in rows[:half])
        ix = np.concatenate(
            [rng.integers(half, size=(10000, half)), half + rng.integers(half, size=(10000, half))],
            axis=1,
        )
        for key in list(rows[0])[3:]:
            values = np.asarray([r[key] for r in rows])
            if key.startswith(("closest", "lag3_closest")):
                summary[key + "_count"] = values.sum()
            else:
                summary[key] = np.median(values)
                if key in ("phase_gap", "lag3_over_lag1"):
                    boots = np.median(values[ix], axis=1)
                    summary[key + "_ci_lo"], summary[key + "_ci_hi"] = np.quantile(
                        boots, [0.025, 0.975]
                    )
        summary["all_three_endpoints_match_count"] = sum(
            all(r[f"closest_phase_matches_{e}"] for e in (62, 63, 64)) for r in rows
        )
        groups.append(summary)
    write("inkling_summary.csv", groups)
    control = []
    for task in ("arc", "gsm"):
        for i in range(8):
            item = f"{task}-{i}"
            d = read(OUT / "fixed_routes" / f"{item}.csv")
            assert np.array_equal(d["pass"], np.arange(49, 64))
            entry = dict(prompt=item)
            for arm in ("normal", "frozen"):
                for lag in (1, 2, 3):
                    key = f"{arm}_lag_{lag}_over_state"
                    entry[key] = np.median(d[key])
                entry[arm + "_lag3_over_lag1"] = np.median(
                    d[f"{arm}_lag_3_over_state"] / d[f"{arm}_lag_1_over_state"]
                )
            control.append(entry)
    write("routing_by_prompt.csv", control)


if __name__ == "__main__":
    score()
