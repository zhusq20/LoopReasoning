"""Score one completed grid checkpoint, preserving paired text-level bootstrap samples."""

import argparse
import gzip
import io
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from section5_grid_stats import (
    OUT,
    FRACTIONS,
    cumulative_position,
    split_half_interaction,
    turns_positive,
)


def records(path):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
        meta = json.loads(con.execute("SELECT payload FROM metadata").fetchone()[0])
        for ds, idx, b in con.execute("SELECT * FROM records ORDER BY dataset,idx"):
            with np.load(io.BytesIO(b)) as data:
                yield meta, (ds, idx), data


def resamples(x, draws, seed=20261203):
    # Multiplicities represent a paired draw of complete texts across all cells.
    rng = np.random.default_rng(seed)
    n = len(x)
    x = np.ascontiguousarray(x, dtype=np.float32)
    yield x.mean(0)
    for i in range(0, draws, 32):
        size = min(draws - i, 32)
        weights = (
            rng.multinomial(n, np.full(n, 1 / n), size=size).astype(np.float32) / n
        )
        yield from weights @ x


def decompose(x):
    z = x - x.mean(axis=(1, 2), keepdims=True)
    total = (z * z).mean(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        layer = np.square(z.mean(1)).mean(1) / total
        loop = np.square(z.mean(2)).mean(1) / total
    return np.stack((layer, loop, 1 - layer - loop), axis=1)


def interval(x):
    finite = x[1:][np.isfinite(x[1:])]
    low, high = np.percentile(finite, [2.5, 97.5]) if len(finite) else (np.nan, np.nan)
    return dict(value=x[0], low=low, high=high, valid_draws=len(finite))


def unit_labels(row):
    labels = np.array([u[2] for u in row["units"]])
    back = np.array([u[1] > row["cut"] for u in row["units"]])
    first_word = next(
        (
            i
            for i in np.flatnonzero(labels == "answer")
            if any(
                c.isalnum()
                for c in row["text"][row["units"][i][0] : row["units"][i][1]]
            )
        ),
        -1,
    )
    return labels, back, first_word


def collect(args):
    corpus = {}
    counts = {}
    for line in gzip.open(args.corpus, "rt"):
        row = json.loads(line)
        ds = row["dataset"]
        counts[ds] = counts.get(ds, 0) + 1
        if row["skip"]:
            corpus[ds, row["index"]] = unit_labels(row)
    model = args.forward.stem
    raw = []
    fkeys = []
    clean_counts = {}
    for meta, key, d in records(args.forward):
        grid = meta["grid"]
        assert d["values"].shape == (
            len(grid),
            len(meta["measures"]),
            len(meta["subsets"]),
        )
        assert d["exits"].shape[1] == len(d["unit_ids"])
        raw.append(d["values"])
        fkeys.append(key)
        if key in corpus:
            labels = corpus[key][0]
            flags = d["clean"]
            for cat in set(labels):
                sel = labels == cat
                accum = clean_counts.setdefault((key[0], cat), [0, 0])
                accum[0] += int(flags[sel].sum())
                accum[1] += int(sel.sum())
    if not raw:
        raise ValueError("No completed texts")
    if meta["pilot"]:
        expected = {"GSM8K": 11, "WikiText": 11, "2Wiki": 5, "MuSiQue": 5}
    elif meta["model"].startswith("ifm-"):
        expected = {"GSM8K": 171, "WikiText": 171, "2Wiki": 85, "MuSiQue": 85}
    else:
        expected = counts
    assert set(fkeys) == {(ds, i) for ds, n in expected.items() for i in range(n)}
    grid = pd.DataFrame(grid, columns=["stage", "loop", "physical", "layer"])
    grid["physical"] += 1
    gmask = grid.stage.isin(["loop", "segment"]).to_numpy()
    cells, shares, transition, columns = [], [], [], []

    def summarize(values, measure, subset, column_effects=None):
        active = np.isfinite(values).any(0)
        if not active.any():
            return
        # A category that is absent from a text contributes no observations.
        valid = np.isfinite(values[:, active]).all(1)
        if not valid.any():
            return
        values = values[valid][:, active]
        if measure == "update":
            values = np.log(values.clip(min=1e-30))
        desc = dict(model=model, measure=measure, subset=subset, texts=len(values))
        for i, loc in enumerate(np.flatnonzero(active)):
            cells.append(
                {**desc, **grid.iloc[loc].to_dict(), "value": values[:, i].mean()}
            )
        means = np.stack(list(resamples(values, args.draws)))
        stages = grid.loc[active]
        if measure in ("write_cos", "paired_write_cos", "skip_front"):
            locs = [turns_positive(m) for m in means] if measure != "skip_front" else []
            if locs:
                seq = np.asarray(list(map(len, locs)))
                transition.append(
                    dict(**desc, statistic="number_of_crossings", **interval(seq))
                )
                for i, p in enumerate(locs[0]):
                    # Positions are conditional on the same number of crossings.
                    arr = np.array(
                        [
                            positions[i] if len(positions) == len(locs[0]) else np.nan
                            for positions in locs
                        ]
                    )
                    loc = stages.iloc[round(p * len(stages)) - 1]
                    transition.append(
                        dict(
                            **desc,
                            statistic=f"crossing_{i + 1}",
                            **loc.to_dict(),
                            **interval(arr),
                        )
                    )
            else:
                for fraction in FRACTIONS:
                    arr = np.array([cumulative_position(m, fraction) for m in means])
                    loc = (
                        stages.iloc[round(arr[0] * len(stages)) - 1].to_dict()
                        if np.isfinite(arr[0])
                        else {}
                    )
                    transition.append(
                        dict(
                            **desc,
                            statistic=f"cumulative_{fraction:.2f}",
                            **loc,
                            **interval(arr),
                        )
                    )
        part = gmask[active]
        if not part.any():
            return
        rounds = stages[part].loop.nunique()
        if rounds < 2 or part.sum() % rounds:
            return
        g = values[:, part].reshape(len(values), rounds, -1)
        m = means[:, part].reshape(len(means), rounds, -1)
        for first in (0, 1):
            if rounds - first < 2 or m.shape[2] < 2:
                continue
            arr = m[:, first:]
            split = split_half_interaction(g[:, first:]) if len(g) > 1 else np.nan
            for scale, mat in (
                ("native", arr),
                (
                    "rank",
                    rankdata(arr.reshape(len(arr), -1), axis=1).reshape(arr.shape),
                ),
            ):
                for j, component in enumerate(("layer", "loop", "interaction")):
                    shares.append(
                        dict(
                            **desc,
                            scope="all" if first == 0 else "after_first_available",
                            first_round=int(stages[part].loop.min()) + first,
                            scale=scale,
                            component=component,
                            split_half=split
                            if scale == "native" and component == "interaction"
                            else np.nan,
                            **interval(decompose(mat)[:, j]),
                        )
                    )
        if column_effects is not None:
            col = column_effects[valid]
            assert col.shape == (len(values), g.shape[-1])
            cm = np.stack(list(resamples(col, args.draws)))
            with np.errstate(divide="ignore", invalid="ignore"):
                ratios = cm / m.sum(axis=1)
            for j in range(col.shape[1]):
                columns.append(dict(**desc, layer=j + 1, **interval(ratios[:, j])))

    raw = np.stack(raw)
    for j, measure in enumerate(meta["measures"]):
        for k, subset in enumerate(meta["subsets"]):
            summarize(raw[:, :, j, k], measure, subset)
    del raw
    if args.skip:
        arms = {}
        skipkeys = []
        fullkeys = set(fkeys)
        for smeta, key, d in records(args.skip):
            assert (
                key in fullkeys
                and smeta["grid"] == meta["grid"]
                and smeta["corpus"] == meta["corpus"]
            )
            skipkeys.append(key)
            labels, back, first_word = corpus[key]
            ids = d["unit_ids"]
            n = len(grid)
            for arm in ("all", "front", "back"):
                if arm not in d:
                    continue
                vals = d[arm]
                width = grid.loc[gmask].layer.max()
                assert vals.shape == (n + (width if arm == "all" else 0), len(ids))
                for suffix in ["", "_back"] if arm == "all" else [""]:
                    mask = (
                        back[ids]
                        if arm != "all" or suffix
                        else np.ones(len(ids), dtype=bool)
                    )
                    for sub in [*meta["subsets"][1:], "first_answer_word"]:
                        sel = mask.copy()
                        if sub == "first_answer_word":
                            sel &= ids == first_word
                        elif sub == "first_answer":
                            sel &= np.isin(ids, np.flatnonzero(labels == "answer")[:1])
                        elif sub != "scored":
                            sel &= labels[ids] == sub
                        if sel.any():
                            arms.setdefault((arm + suffix, sub), []).append(
                                vals[:, sel].mean(1)
                            )
        expected_skip = (
            expected
            if meta["pilot"] or meta["model"].startswith("ifm-")
            else {
                ds: int(
                    (2048 if ds in ("WikiText", "GSM8K") else 1024)
                    * smeta["skip_fraction"]
                )
                for ds in counts
            }
        )
        assert set(skipkeys) == {
            (ds, i) for ds, n in expected_skip.items() for i in range(n)
        }
        for (arm, sub), v in arms.items():
            mat = np.stack(v)
            summarize(
                mat[:, : len(grid)],
                "skip_" + arm,
                sub,
                mat[:, len(grid) :] if arm == "all" else None,
            )
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in (
        ("cells", cells),
        ("shares", shares),
        ("transition", transition),
        ("columns", columns),
    ):
        if rows:
            pd.DataFrame(rows).to_csv(
                args.out / (name + ".csv"), index=False, float_format="%.8g"
            )
    clean = [
        dict(model=model, dataset=ds, category=cat, clean=a, units=b)
        for (ds, cat), (a, b) in clean_counts.items()
    ]
    pd.DataFrame(clean).to_csv(args.out / "clean_skip_units.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("forward", type=Path)
    p.add_argument("--skip", type=Path)
    p.add_argument("--corpus", type=Path, default=OUT / "corpus/texts.jsonl.gz")
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--out", type=Path, required=True)
    collect(p.parse_args())
