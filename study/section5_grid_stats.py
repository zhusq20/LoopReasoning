"""Split a loops x layers table into layer, loop and interaction shares, and compare depth profiles.

A looped model runs L shared layers for R loops, giving R x L layer executions ("cells"). For any
per-cell number (how concentrated attention is, how far the state moves, how much the loss rises when
the cell is skipped) the table is split into the part explained by which layer it is (within a loop),
the part explained by which loop it is (across loops), and the remainder, where the same layer
behaves differently in a different loop.

    python study/section5_grid_stats.py selftest
    python study/section5_grid_stats.py prelim
    python study/section5_grid_stats.py shares CELLS.csv --out SHARES.csv
    python study/section5_grid_stats.py transition CELLS.csv --crossings MEASURE --cumulative MEASURE

`prelim` only reads summary tables already committed under study/results. It loads no model.

`shares` and `transition` read one long table with a row per cell: model, measure, subset, loop,
layer, value. An optional stage column marks layers that run once before the loop ("prelude") or
after it ("coda"); they are left out of the shares and kept in the execution order. `transition`
reports where a signed measure turns from negative to positive (--crossings) and where the running
sum of a measure reaches 50%, 90% and 95% of its total (--cumulative), as shares of all layer
executions.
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
# One long-table row per cell. The optional stage column marks layers that run once before the loop
# ("prelude") or after it ("coda"); "segment" is a plain model cut into consecutive blocks.
KEYS = ["model", "measure", "subset"]
STAGE_ORDER = {"prelude": 0, "loop": 1, "segment": 1, "coda": 2}
FRACTIONS = (0.5, 0.9, 0.95)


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


def turns_positive(profile):
    """Where a profile along the layer executions turns from negative to positive.

    Each position is the serial number of the first non-negative execution after a negative one,
    divided by the number of executions. Hu et al. (arXiv 2512.14064) report (ED + 1) / L for plain
    models; whether their ED is the last negative or the first positive layer is not stated, so the
    two numbers can differ by one layer.
    """
    p = np.asarray(profile, dtype=float)
    return (np.flatnonzero((p[:-1] < 0) & (p[1:] >= 0)) + 2) / len(p)


def cumulative_position(profile, fraction=0.9):
    """Where the running sum of a profile reaches a share of its total, negative cells counted as zero."""
    p = np.clip(np.asarray(profile, dtype=float), 0, None)
    if p.sum() == 0:
        return np.nan
    reached = np.cumsum(p) >= fraction * p.sum() * (1 - 1e-12)
    return float((np.argmax(reached) + 1) / len(p))


def bootstrap_statistic(values, statistic, draws=2000, seed=20261203):
    """Point value and 95% percentile interval of a statistic of the text-averaged profile.

    values: texts x layer executions. Texts are resampled; draws where the statistic is undefined
    (for example no turn to positive) are left out of the interval.
    """
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    rows = [statistic(x[rng.integers(0, len(x), len(x))].mean(0)) for _ in range(draws)]
    low, high = np.nanpercentile(np.asarray(rows, dtype=float), [2.5, 97.5])
    return float(statistic(x.mean(0))), float(low), float(high)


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


def loop_cells(cells):
    """Rows of the loops x layers grid, without the layers that run once before or after the loop."""
    return cells[cells.stage.isin(["loop", "segment"])] if "stage" in cells else cells


def in_execution_order(cells):
    """Rows of one model, measure and subset in the order the layers run."""
    stage = cells["stage"] if "stage" in cells else pd.Series("loop", index=cells.index)
    assert stage.isin(STAGE_ORDER).all(), sorted(set(stage) - set(STAGE_ORDER))
    ordered = cells.assign(stage=stage, order=stage.map(STAGE_ORDER))
    return ordered.sort_values(["order", "loop", "layer"]).drop(columns="order").reset_index(drop=True)


def share_table(cells):
    """Layer, loop and interaction shares for every model, measure and subset of a long table."""
    rows = []
    for key, g in loop_cells(cells).groupby(KEYS, sort=False):
        table = g.pivot(index="loop", columns="layer", values="value").to_numpy()
        rows.append(dict(zip(KEYS, key), scope="all loops", **shares(table)))
        if table.shape[0] > 2:
            rows.append(dict(zip(KEYS, key), scope="without loop 1", **shares(table[1:])))
    return pd.DataFrame(rows)


def transition_table(cells, crossings, cumulative):
    """Where along the layer executions the work changes character, one row per position found.

    crossings: measures whose sign matters, such as the cosine between what an execution writes and
    the state it reads. Every turn from negative to positive is listed, with the number of turns.
    cumulative: measures to add up, such as the loss increase on later text when a cell is skipped
    at earlier positions. The executions where 50%, 90% and 95% of the total is reached are listed.
    Positions are serial numbers of layer executions divided by their total, layers before and after
    the loop included.
    """
    rows = []
    for key, g in cells.groupby(KEYS, sort=False):
        g = in_execution_order(g)
        profile = g.value.to_numpy()
        found = []
        if key[1] in crossings:
            turns = turns_positive(profile)
            found += [("turns positive", len(turns), p) for p in turns] or [("turns positive", 0, np.nan)]
        if key[1] in cumulative:
            found += [(f"cumulative {f:.2f}", np.nan, cumulative_position(profile, f)) for f in FRACTIONS]
        for statistic, count, position in found:
            where = g.iloc[round(position * len(g)) - 1] if np.isfinite(position) else {}
            rows.append(
                dict(
                    zip(KEYS, key),
                    cells=len(g),
                    statistic=statistic,
                    count=count,
                    position=position,
                    stage=where.get("stage"),
                    loop=where.get("loop"),
                    layer=where.get("layer"),
                )
            )
    result = pd.DataFrame(
        rows, columns=KEYS + ["cells", "statistic", "count", "position", "stage", "loop", "layer"]
    )
    return result.astype({"count": "Int64", "loop": "Int64", "layer": "Int64"})


def report(result, out):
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
    # A profile that turns from negative to positive at the 4th of 5 layer executions.
    assert np.allclose(turns_positive([0.2, -0.1, -0.3, 0.1, 0.4]), [0.8])
    # One turn in every loop is reported as several positions, not one.
    assert np.allclose(turns_positive([-1.0, 1.0, -1.0, 1.0]), [0.5, 1.0])
    assert np.allclose(turns_positive([-1.0, 0.0, 0.0, 1.0]), [0.5])
    assert len(turns_positive([0.3, 0.2, 0.1])) == 0
    # 3 of 4 units fall short of 90% of the total, so the share is reached at the 2nd of 4 executions.
    assert cumulative_position([3.0, 1.0, 0.0, 0.0], 0.9) == 0.5
    # Negative cells count as zero.
    assert abs(cumulative_position([2.0, -5.0, 2.0], 0.5) - 1 / 3) < 1e-12
    assert np.isnan(cumulative_position([-1.0, 0.0], 0.9))
    # Texts scattered around a profile that turns positive at the 7th of 10 executions.
    turn = np.r_[np.full(6, -1.0), np.full(4, 1.0)]
    last_turn = lambda p: turns_positive(p)[-1] if len(turns_positive(p)) else np.nan
    assert bootstrap_statistic(np.tile(turn, (5, 1)), last_turn, draws=50) == (0.7, 0.7, 0.7)
    # Resamples whose average never turns positive drop out of the interval instead of poisoning it.
    point, low, high = bootstrap_statistic([[-1.0, 1.0], [3.0, 1.0]], last_turn, draws=50)
    assert np.isnan(point) and low == high == 1.0
    scattered = turn[None] + rng.normal(scale=2.0, size=(400, 10))
    point, low, high = bootstrap_statistic(scattered, last_turn, draws=200)
    assert point == 0.7 and low <= point <= high
    # With only a few noisy texts the position is uncertain, and the interval has to show it.
    point, low, high = bootstrap_statistic(scattered[:6], lambda p: cumulative_position(p, 0.5), draws=200)
    assert low < high
    # A long table in shuffled row order: two layers before the loop, 2 loops x 3 layers, one layer after.
    columns = ["model", "measure", "subset", "stage", "loop", "layer", "value"]
    cells = pd.DataFrame(
        [
            ("m", "write direction", "all", stage, loop_, layer_, value)
            for stage, loop_, layer_, value in [
                ("coda", 1, 1, 0.5),
                ("loop", 2, 1, -0.2),
                ("loop", 2, 2, 0.3),
                ("loop", 2, 3, 0.4),
                ("loop", 1, 1, 0.1),
                ("loop", 1, 2, -0.3),
                ("loop", 1, 3, -0.4),
                ("prelude", 1, 2, 0.2),
                ("prelude", 1, 1, 0.6),
            ]
        ],
        columns=columns,
    )
    # In execution order the 7th of 9 executions, loop 2 layer 2, is the first one back above zero.
    t = transition_table(cells, crossings=["write direction"], cumulative=[])
    assert len(t) == 1 and t.statistic[0] == "turns positive" and t["count"][0] == 1
    assert abs(t.position[0] - 7 / 9) < 1e-12 and t.cells[0] == 9
    assert (t.stage[0], t.loop[0], t.layer[0]) == ("loop", 2, 2)
    # Layers outside the loop stay out of the layer, loop and interaction shares.
    s = share_table(cells)
    grid = shares([[0.1, -0.3, -0.4], [-0.2, 0.3, 0.4]])
    assert len(s) == 1 and all(abs(s[k][0] - grid[k]) < 1e-12 for k in grid)
    # Without a stage column every row is a loop cell: 4, 3, 2, 1 nats over 2 loops x 2 layers.
    skip = pd.DataFrame(
        [("m", "loss increase", "all", r, l, v) for r, l, v in [(2, 2, 1.0), (1, 1, 4.0), (2, 1, 2.0), (1, 2, 3.0)]],
        columns=[c for c in columns if c != "stage"],
    )
    t = transition_table(skip, crossings=[], cumulative=["loss increase"])
    assert list(t.statistic) == ["cumulative 0.50", "cumulative 0.90", "cumulative 0.95"]
    assert np.allclose(t.position, [0.5, 0.75, 1.0])
    assert list(zip(t.loop, t.layer)) == [(1, 2), (2, 1), (2, 2)]
    # A profile that never turns positive still gets a row, with a count of zero.
    t = transition_table(skip, crossings=["loss increase"], cumulative=[])
    assert len(t) == 1 and t["count"][0] == 0 and np.isnan(t.position[0])
    # A stage name the ordering does not know would silently move those layers, so it is refused.
    try:
        transition_table(cells.replace("coda", "after"), crossings=["write direction"], cumulative=[])
    except AssertionError:
        pass
    else:
        raise SystemExit("an unknown stage name was accepted")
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
    p = sub.add_parser("transition")
    p.add_argument("cells", type=Path)
    p.add_argument("--crossings", nargs="*", default=[], metavar="MEASURE")
    p.add_argument("--cumulative", nargs="*", default=[], metavar="MEASURE")
    p.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "selftest":
        selftest()
    elif args.command == "prelim":
        prelim(args.out)
    elif args.command == "shares":
        report(share_table(pd.read_csv(args.cells)), args.out)
    else:
        report(transition_table(pd.read_csv(args.cells), args.crossings, args.cumulative), args.out)
