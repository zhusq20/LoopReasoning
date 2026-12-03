"""Split a loops x layers table into layer, loop and interaction shares, and compare depth profiles.

A looped model runs L shared layers for R loops, giving R x L layer executions ("cells"). For any
per-cell number (how concentrated attention is, how far the state moves, how much the loss rises when
the cell is skipped) the table is split into the part explained by which layer it is (within a loop),
the part explained by which loop it is (across loops), and the remainder, where the same layer
behaves differently in a different loop.

    python study/section5_grid_stats.py selftest
    python study/section5_grid_stats.py prelim
    python study/section5_grid_stats.py shares CELLS.csv --out SHARES.csv

`prelim` only reads summary tables already committed under study/results. It loads no model.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "section5_grid"
# Reference loop counts of the seven released checkpoints.
NATIVE = {
    "ouro-1.4b": 4,
    "ouro-2.6b": 4,
    "huginn-0125": 32,
    "parcae-770m": 8,
    "dory1.0-4b-bf16": 2,
    "inkling-2-mini": 3,
    "tml-d24-varloop-research": 5,
}
# IFM checkpoints are reported as secondary results only.
IFM_LOOPED = ("ouro", "ouro-raw-injection", "middle", "middle-prelude-injection", "huginn")
IFM_PLAIN = ("d112", "d28")


def shares(table):
    """Shares of the variance of a loops x layers table: layer, loop, interaction."""
    m = np.asarray(table, dtype=float)
    assert m.ndim == 2 and min(m.shape) >= 2 and np.isfinite(m).all(), m.shape
    grand = m.mean()
    total = ((m - grand) ** 2).sum()
    if total == 0:
        return dict(layer=np.nan, loop=np.nan, interaction=np.nan)
    layer = m.shape[0] * ((m.mean(0) - grand) ** 2).sum()
    loop = m.shape[1] * ((m.mean(1) - grand) ** 2).sum()
    return dict(
        layer=layer / total, loop=loop / total, interaction=(total - layer - loop) / total
    )


def interaction(table):
    """What is left of each cell after removing the layer mean and the loop mean."""
    m = np.asarray(table, dtype=float)
    return m - m.mean(0, keepdims=True) - m.mean(1, keepdims=True) + m.mean()


def split_half_interaction(values, seed=20261203):
    """Interaction share that repeats across two random halves of the texts.

    values: texts x loops x layers. The product of the two halves' interaction tables cancels
    sampling noise, which would otherwise be counted as interaction.
    """
    x = np.asarray(values, dtype=float)
    order = np.random.default_rng(seed).permutation(len(x))
    a, b = x[order[0::2]].mean(0), x[order[1::2]].mean(0)
    total = (((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / 2
    return float((interaction(a) * interaction(b)).sum() / total)


def bootstrap_shares(values, draws=2000, seed=20261203):
    """Point shares from all texts and 95% percentile intervals from resampling texts."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    point = shares(x.mean(0))
    rows = [shares(x[rng.integers(0, len(x), len(x))].mean(0)) for _ in range(draws)]
    return {
        k: (point[k], *np.percentile([r[k] for r in rows], [2.5, 97.5])) for k in point
    }


def loop_correlations(table):
    """Correlation between the within-loop profiles of every pair of loops."""
    return np.corrcoef(np.asarray(table, dtype=float))


def resample(profile, points):
    """Read a depth profile at equally spaced relative depths, each layer at its midpoint."""
    p = np.asarray(profile, dtype=float)
    return np.interp((np.arange(points) + 0.5) / points, (np.arange(len(p)) + 0.5) / len(p), p)


def profile_correlation(a, b, points=48):
    """Correlation of two depth profiles of different lengths on a common relative-depth axis."""
    return float(np.corrcoef(resample(a, points), resample(b, points))[0, 1])


def rank_agreement(a, b):
    """Spearman correlation, for per-word numbers measured in two models."""
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def pairs(corr, rows, cols):
    vals = [corr[i, j] for i in rows for j in cols if i != j]
    return (float(np.mean(vals)), float(np.min(vals)), float(np.max(vals))) if vals else (np.nan,) * 3


def attention_tables(dataset, stage):
    """model -> rounds x layers table of mean normalised attention entropy over all positions."""
    att = pd.read_csv(RESULTS / f"early_late_loop/summary/{dataset}/model_attention.csv")
    att = att[(att.stage == stage) & att.entropy_all_positions.notna()].copy()
    att["position"] = att.groupby(["model", "round_or_segment"]).cumcount()
    return {
        model: g.pivot(
            index="round_or_segment", columns="position", values="entropy_all_positions"
        ).to_numpy()
        for model, g in att.groupby("model", sort=False)
    }


def prelim(out):
    """Quick checks on small existing data; they motivate the plan and are not its results."""
    rows, corr_rows, plain_rows = [], [], []
    moves = pd.read_csv(RESULTS / "natural_profile/layers.csv")
    moves = moves[moves.role == "all_generated"]
    for model, native in NATIVE.items():
        g = moves[moves.model == model]
        for scope, last in (("reference loops", native), ("loops up to 8", 8)):
            part = g[g.loop <= last]
            if part.loop.nunique() < 2:
                continue
            table = np.log(
                part.pivot(index="loop", columns="layer_in_loop", values="relative_step").to_numpy()
            )
            rows.append(
                dict(
                    model=model,
                    measure="log relative movement of the same layer since the previous loop",
                    data="48 GSM8K questions, text written by each model",
                    scope=scope,
                    loops=table.shape[0],
                    layers=table.shape[1],
                    **shares(table),
                )
            )
    for dataset, prompts in (("2Wiki", 2048), ("MuSiQue", 1249)):
        for model, table in attention_tables(dataset, "loop").items():
            if model not in NATIVE and model not in IFM_LOOPED:
                continue
            group = "released" if model in NATIVE else "IFM, secondary"
            for scope, part in (("all loops", table), ("without loop 1", table[1:])):
                if part.shape[0] < 2:
                    continue
                rows.append(
                    dict(
                        model=model,
                        measure="normalised attention entropy",
                        data=f"{prompts} {dataset} prompts, {group}",
                        scope=scope,
                        loops=part.shape[0],
                        layers=part.shape[1],
                        **shares(part),
                    )
                )
            c, n = loop_correlations(table), table.shape[0]
            entry = dict(model=model, data=f"{prompts} {dataset} prompts, {group}", loops=n)
            for name, a, b in (
                ("loops 2 to R with each other", range(1, n), range(1, n)),
                ("loops 2 to R-1 with each other", range(1, n - 1), range(1, n - 1)),
                ("loop 1 with later loops", [0], range(1, n)),
                ("last loop with loops 2 to R-1", [n - 1], range(1, n - 1)),
            ):
                mean, low, high = pairs(c, a, b)
                corr_rows.append(dict(**entry, pair=name, mean=mean, min=low, max=high))
        # A plain 112-layer model cut into four consecutive 28-layer segments, as the untied reference.
        for model, table in attention_tables(dataset, "segment").items():
            if model in IFM_PLAIN:
                rows.append(
                    dict(
                        model=model,
                        measure="normalised attention entropy",
                        data=f"{prompts} {dataset} prompts, IFM plain model in 4 equal segments",
                        scope="all segments",
                        loops=table.shape[0],
                        layers=table.shape[1],
                        **shares(table),
                    )
                )
                mean, low, high = pairs(loop_correlations(table), range(4), range(4))
                corr_rows.append(
                    dict(
                        model=model,
                        data=f"{prompts} {dataset} prompts, IFM plain model in 4 equal segments",
                        loops=4,
                        pair="segments with each other",
                        mean=mean,
                        min=low,
                        max=high,
                    )
                )
        # Does one loop resemble a whole plain model, or does the unrolled run resemble it?
        looped, plain = attention_tables(dataset, "loop"), attention_tables(dataset, "segment")
        for model, table in looped.items():
            if model not in NATIVE and model not in IFM_LOOPED:
                continue
            for reference in IFM_PLAIN:
                whole = plain[reference].ravel()
                entry = dict(
                    model=model, reference=reference, data=f"{prompts} {dataset} prompts"
                )
                for name, profile in (
                    ("loop 1 against the whole plain model", table[0]),
                    ("mean of later loops against the whole plain model", table[1:].mean(0)),
                    ("all loops in order against the whole plain model", table.ravel()),
                ):
                    plain_rows.append(
                        dict(**entry, comparison=name, correlation=profile_correlation(profile, whole))
                    )
    share_table, corr_table = pd.DataFrame(rows), pd.DataFrame(corr_rows).dropna()
    plain_table = pd.DataFrame(plain_rows)
    out.mkdir(parents=True, exist_ok=True)
    share_table.to_csv(out / "shares.csv", index=False, float_format="%.4f")
    corr_table.to_csv(out / "loop_profile_correlations.csv", index=False, float_format="%.4f")
    plain_table.to_csv(out / "plain_reference_correlations.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 80):
        for table in (share_table, corr_table, plain_table):
            print(table.round(3).to_string(index=False))
            print()


def cell_shares(path, out):
    """Long table with one row per cell: model, measure, subset, loop, layer, value."""
    cells = pd.read_csv(path)
    rows = []
    for key, g in cells.groupby(["model", "measure", "subset"], sort=False):
        table = g.pivot(index="loop", columns="layer", values="value").to_numpy()
        rows.append(dict(zip(("model", "measure", "subset"), key), scope="all loops", **shares(table)))
        if table.shape[0] > 2:
            rows.append(
                dict(zip(("model", "measure", "subset"), key), scope="without loop 1", **shares(table[1:]))
            )
    result = pd.DataFrame(rows)
    if out:
        result.to_csv(out, index=False, float_format="%.4f")
    print(result.round(3).to_string(index=False))


def selftest():
    rng = np.random.default_rng(0)
    layer, loop = rng.normal(size=12), rng.normal(size=5)
    s = shares(np.tile(layer, (5, 1)))
    assert abs(s["layer"] - 1) < 1e-12 and abs(s["loop"]) < 1e-12 and abs(s["interaction"]) < 1e-12
    s = shares(np.tile(loop[:, None], (1, 12)))
    assert abs(s["loop"] - 1) < 1e-12 and abs(s["layer"]) < 1e-12
    additive = layer[None] + loop[:, None]
    assert abs(shares(additive)["interaction"]) < 1e-12
    assert np.abs(interaction(additive)).max() < 1e-12
    crossed = np.outer(loop - loop.mean(), layer - layer.mean())
    assert abs(shares(crossed)["interaction"] - 1) < 1e-12
    assert abs(sum(shares(rng.normal(size=(5, 12))).values()) - 1) < 1e-12
    # Pure noise around an additive table: the split-half estimate stays near zero, the plain share does not.
    noisy = additive[None] + rng.normal(scale=3.0, size=(400, 5, 12))
    assert shares(noisy.mean(0))["interaction"] > 0.01 > abs(split_half_interaction(noisy))
    real = (additive + crossed)[None] + rng.normal(scale=0.5, size=(400, 5, 12))
    assert abs(split_half_interaction(real) - shares(additive + crossed)["interaction"]) < 0.02
    ci = bootstrap_shares(real, draws=200)
    assert all(low <= point <= high for point, low, high in ci.values())
    ramp = np.linspace(0, 1, 28)
    assert profile_correlation(ramp, np.linspace(0, 1, 112)) > 0.999
    assert profile_correlation(ramp, ramp[::-1]) < -0.999
    assert np.allclose(resample([1.0, 3.0], 2), [1.0, 3.0])
    assert abs(rank_agreement([1, 2, 3, 4], [10, 20, 40, 30]) - 0.8) < 1e-12
    c = loop_correlations(np.tile(layer, (4, 1)) + loop[:4, None])
    assert np.allclose(c, 1)
    print("selftest passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    p = sub.add_parser("prelim")
    p.add_argument("--out", type=Path, default=OUT / "prelim")
    p = sub.add_parser("shares")
    p.add_argument("cells", type=Path)
    p.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "selftest":
        selftest()
    elif args.command == "prelim":
        prelim(args.out)
    else:
        cell_shares(args.cells, args.out)
