"""Summarize the update after each pass and its persistence through pass 128."""

import csv
from pathlib import Path
from statistics import median

import numpy as np

from summarize_loop128_distance import MODELS


RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "loop64_fixed_point"


def summarize():
    prompts = [f"{task}-{i}" for task in ("arc", "gsm") for i in range(8)]
    plotted = {"pass": range(1, 65)}
    persistence = []
    for key, model in MODELS.items():
        updates = []
        net_displacements = []
        for prompt in prompts:
            path = RESULTS / "loop128_distance" / "prompts" / f"{model}_{prompt}.csv"
            with path.open() as f:
                rows = list(csv.DictReader(f))
            assert [(r["model"], r["prompt"], int(r["pass"])) for r in rows] == [
                (model, prompt, t) for t in range(1, 129)
            ]
            norms = np.array([float(r["state_norm"]) for r in rows])
            steps = np.array([float(r["distance_from_previous"]) for r in rows[1:]])
            assert np.all(np.isfinite(norms) & (norms > 0))
            assert np.all(np.isfinite(steps) & (steps >= 0))
            # Array index t-1 measures the outgoing update from pass t to t+1.
            updates.append(100 * steps / norms[:-1])
            net_displacements.append(
                100 * float(rows[63]["distance_to_128"]) / norms[63]
            )

        updates = np.stack(updates)
        medians = np.median(updates, axis=0)
        plotted[f"{key}_median_pct"] = medians[:64]
        assert np.all(
            medians[:64] > 0
        ), "A zero median needs a linear-scale representation"
        persistence.append(
            (
                model,
                len(prompts),
                medians[63],
                median(net_displacements),
                np.all(updates[:, 63:] < 1, axis=1).sum(),
            )
        )

    OUT.mkdir(exist_ok=True)
    with (OUT / "curves.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(plotted)
        writer.writerows(zip(*plotted.values(), strict=True))
    with (OUT / "persistence.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "model",
                "prompts",
                "median_step_64_to_65_pct",
                "median_net_64_to_128_pct",
                "prompts_all_64_steps_below_1pct",
            )
        )
        writer.writerows(persistence)


if __name__ == "__main__":
    summarize()
