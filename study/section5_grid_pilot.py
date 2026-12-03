"""Summarize the balanced timing pilot separately from the full study."""

import argparse
import gzip
import io
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from section5_grid_stats import (
    OUT,
    bootstrap_shares,
    cumulative_position,
    turns_positive,
)


def process(args):
    with gzip.open(OUT / "corpus/texts.jsonl.gz", "rt") as stream:
        manifest = {}
        for line in stream:
            row = json.loads(line)
            if row["index"] < 11:
                manifest[row["dataset"], row["index"]] = row
    metrics, crossings, runs, causal = [], [], [], []
    for file in sorted((args.root / "pilot").glob("*.db")):
        with sqlite3.connect(file) as con:
            meta = json.loads(con.execute("SELECT payload FROM metadata").fetchone()[0])
            data = list(con.execute("SELECT * FROM records ORDER BY dataset,idx"))
        if len(data) != 32:
            continue
        model = meta["model"]
        grid = meta["grid"]
        in_core = np.array([g[0] in ("loop", "segment") for g in grid])
        nrounds = len({g[1] for g in grid if g[0] in ("segment", "loop")})
        all_values, clean, elapsed = [], [], []
        for ds, idx, b in data:
            d = np.load(io.BytesIO(b))
            row = manifest[ds, idx]
            labels = np.array([u[2] for u in row["units"]])
            marked = labels == "computed"
            clean.extend(d["clean"][marked].tolist())
            all_values.append(d["values"][:, :, 0])
            elapsed.append(d["seconds"])
        all_values = np.stack(all_values)
        runs.append(
            dict(
                model=model,
                texts=len(data),
                cells=len(grid),
                computed_units=len(clean),
                computed_clean=sum(clean),
                forward_seconds_per_text=np.mean(elapsed),
            )
        )
        for metric in ("entropy", "write_cos", "update"):
            x = all_values[:, :, meta["measures"].index(metric)]
            if metric == "write_cos":
                turns = turns_positive(x.mean(0))
                crossings.append(
                    dict(
                        model=model,
                        texts=32,
                        cells=len(grid),
                        turns=len(turns),
                        layers=" ".join(str(round(t * len(grid))) for t in turns),
                    )
                )
            x = x[:, in_core]
            x = x[:, np.isfinite(x).all(axis=0)].reshape(len(data), nrounds, -1)
            if metric == "update":
                x = np.log(x)
            for scope, arr in (("all", x), ("after first", x[:, 1:])):
                if arr.shape[1] < 2:
                    continue
                ci = bootstrap_shares(arr)
                metrics.append(
                    dict(
                        model=model,
                        measure=metric,
                        texts=len(data),
                        scope=scope,
                        **{
                            k + suffix: v
                            for k, vals in ci.items()
                            for suffix, v in zip(("", "_lo", "_hi"), vals)
                        },
                    )
                )
        timing = args.root / "timing" / file.name
        if not timing.exists():
            continue
        with sqlite3.connect(timing) as con:
            data = list(con.execute("SELECT * FROM records ORDER BY dataset,idx"))
        if len(data) != 32:
            continue
        for arm in ("all", "front", "back"):
            values = []
            for ds, idx, b in data:
                d = np.load(io.BytesIO(b))
                row = manifest[ds, idx]
                # Paired comparison of the three masks scores the same suffix.
                valid = np.array(
                    [row["units"][u][1] > row["cut"] for u in d["unit_ids"]]
                )
                if valid.any():
                    values.append(d[arm][: len(grid), valid].mean(1))
            values = np.stack(values)
            avg = values.mean(0)
            pos = cumulative_position(avg, 0.9)
            causal.append(
                dict(
                    model=model,
                    where=arm,
                    texts=len(values),
                    cells=len(grid),
                    mean_cell_loss_increase_nat=avg.mean(),
                    cumulative90=pos,
                )
            )
    args.out.mkdir(exist_ok=True, parents=True)
    for name, records in (
        ("shares", metrics),
        ("write_crossings", crossings),
        ("coverage", runs),
        ("skip", causal),
    ):
        if records:
            path = args.out / (name + ".csv")
            tmp = path.with_suffix(".tmp")
            pd.DataFrame(records).to_csv(tmp, index=False, float_format="%.7g")
            tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=OUT / "pilot32")
    process(p.parse_args())
