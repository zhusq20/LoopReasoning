"""Build the pass-by-pass PGFPlots table from paired, per-prompt endpoint distances."""

import argparse
import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results/loop128_distance"
MODELS = {
    "dory": "dory1.0-4b-bf16",
    "parcae": "parcae-770m",
    "huginn": "huginn-0125",
    "ouro14": "ouro-1.4b",
    "ouro26": "ouro-2.6b",
    "inkfixed": "inkling-2-mini",
    "inkvar": "tml-d24-varloop-research",
}


def summarize(passes=128):
    out = OUT.parent / f"loop{passes}_distance"
    items = [f"{task}-{i}" for task in ("arc", "gsm") for i in range(8)]
    columns = {"pass": np.arange(1, passes + 1)}
    for key, model in MODELS.items():
        samples = []
        for item in items:
            with (out / "prompts" / f"{model}_{item}.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert [(r["model"], r["prompt"], int(r["pass"])) for r in rows] == [
                (model, item, k) for k in range(1, passes + 1)
            ]
            distance = np.asarray([float(r[f"distance_to_{passes}"]) for r in rows])
            relative = np.asarray([float(r["distance_relative_to_pass_1"]) for r in rows])
            assert np.isfinite(distance).all() and min(distance) >= 0 and distance[0] > 0
            np.testing.assert_array_equal(relative, distance / distance[0])
            assert relative[0] == 1 and relative[-1] == 0
            # The last distance to the endpoint equals the last consecutive update exactly.
            assert distance[-2] == float(rows[-1]["distance_from_previous"])
            samples.append(relative)
        for label, values in zip(
            ("q25", "median", "q75"),
            np.quantile(samples, [0.25, 0.5, 0.75], axis=0, method="linear"),
            strict=True,
        ):
            columns[f"{key}_{label}"] = values
    path = out / "curves.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(zip(*columns.values(), strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, choices=(64, 128), default=128)
    summarize(parser.parse_args().passes)
