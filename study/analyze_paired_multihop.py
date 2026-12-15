"""Relate state motion to the answer on the same MQuAKE question and forward pass."""

from pathlib import Path
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from paper_depths import DEFAULTS as DEPTHS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/paired_multihop"


def check(raw, r):
    composed = raw.arm.eq("composed")
    assert composed.sum() == 220 * 128 and (~composed).sum() == 864 * 2 * r
    assert not raw.duplicated(["id", "loop"]).any()
    assert raw.loc[composed, "group"].nunique() > 100
    assert (raw.gold.between(0, 4) & raw.pred.between(0, 4)).all()
    for field, lag in [
        ("prefix_step", 1),
        ("answer_step", 1),
        ("prefix_lag2", 2),
        ("prefix_lag3", 3),
    ]:
        assert np.array_equal(np.isfinite(raw[field]), raw.loop.gt(lag))
    assert np.isfinite(raw[["gold_logp", "top2_gap"]]).all().all()


def rank_residual(a, design):
    v = rankdata(a)
    return v - design @ np.linalg.lstsq(design, v, rcond=None)[0]


def coeffs(x, y, design):
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.array([np.nan, np.nan])
    v, w = rank_residual(x, design), rank_residual(y, design)
    partial = (
        np.nan if np.std(v) < 1e-8 or np.std(w) < 1e-8 else np.corrcoef(v, w)[0, 1]
    )
    return np.array([spearmanr(x, y).statistic, partial])


def prospective_effects(model, window, early, late, resamples):
    rows = []
    bind = np.column_stack(
        (
            np.ones(len(early)),
            early.hop == 3,
            early.hop == 4,
            rankdata(early.tokens),
            rankdata(early.gold_logp),
        )
    )
    for field in ["prefix_step", "answer_step"]:
        x = early[field].to_numpy()
        for target, y in dict(
            flip=early.pred.ne(late.pred).astype(int).to_numpy(),
            net_correct_gain=(late.ok - early.ok).to_numpy(),
            change_gold_logp=(late.gold_logp - early.gold_logp).to_numpy(),
        ).items():
            v = coeffs(x, y, bind)
            # Re-rank controls, motion and outcomes inside each group bootstrap.
            bs = []
            for i in resamples:
                design = bind[i].copy()
                design[:, 3:] = rankdata(design[:, 3:], axis=0)
                bs.append(coeffs(x[i], y[i], design))
            bs = np.asarray(bs)
            for j, adj in enumerate(("raw", "adjusted")):
                valid = bs[:, j][np.isfinite(bs[:, j])]
                lo, hi = (
                    np.quantile(valid, [0.025, 0.975])
                    if len(valid)
                    else (np.nan, np.nan)
                )
                rows.append(
                    dict(
                        model=model,
                        window=window,
                        field=field,
                        target=target,
                        estimate=adj,
                        rho=v[j],
                        low=lo,
                        high=hi,
                        valid_draws=len(valid),
                    )
                )
    return rows


def main(output=OUT):
    output.mkdir(exist_ok=True, parents=True)
    trajectories, thresholds, reference, prospective, rates, checks = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    stops = []
    early_fits = []
    known_facts = []
    archive = pd.read_csv(ROOT / "results/khop/real_by_hop.csv")
    for model, r in DEPTHS.items():
        raw = pd.read_csv(OUT / f"{model}.csv.gz")
        raw = raw[raw.arm.eq("composed") | (raw.loop <= 2 * r)].copy()
        check(raw, r)
        raw["ok"] = raw.gold.eq(raw.pred).astype(int)
        comp = raw[raw.arm.eq("composed")]
        ref = comp[comp.loop.eq(r)].set_index("case_id").sort_index()
        end = comp[comp.loop.eq(2 * r)].set_index("case_id").loc[ref.index]
        bridge = (
            raw[raw.arm.eq("bridges_given") & raw.loop.eq(r)]
            .set_index("case_id")
            .loc[ref.index]
        )
        fact = (
            raw[raw.arm.str.startswith("fact_") & raw.loop.eq(r)]
            .groupby("case_id")
            .ok.mean()
            .loc[ref.index]
        )

        def pivot(field):
            return comp.pivot(index="case_id", columns="loop", values=field).loc[
                ref.index
            ]

        movement, correct = (
            pivot("prefix_step").to_numpy()[:, 1:],
            pivot("ok").to_numpy(),
        )
        assert (movement[:, :7] > 0).all()
        centered_round = np.arange(2, 9) - 5
        early_rate = 1 - np.exp(
            np.log(movement[:, :7]) @ centered_round / (centered_round @ centered_round)
        )
        pred = pivot("pred").to_numpy()
        for threshold in (0.01, 0.05, 0.10):
            windows = np.lib.stride_tricks.sliding_window_view(movement, 3, axis=1)
            hit = (windows < threshold).all(axis=2)
            # Third observed step is loop 4 or later. Reserve a later loop for evaluation.
            hit = hit[:, :-1]
            eligible = hit.any(axis=1)
            ix = np.flatnonzero(eligible)
            when = hit[eligible].argmax(axis=1) + 4 if len(ix) else np.array([], int)
            selected = pred[ix, when - 1]
            later = np.arange(1, 129)[None, :] > when[:, None]
            right = correct[ix, when - 1].astype(bool)
            final = correct[ix, -1].astype(bool)
            stops.append(
                dict(
                    model=model,
                    threshold=threshold,
                    n=len(ref),
                    triggered=len(ix),
                    median_stop=np.median(when) if len(ix) else np.nan,
                    correct_at_stop=right.sum(),
                    correct128=final.sum(),
                    any_later_flip=((pred[ix] != selected[:, None]) & later)
                    .any(axis=1)
                    .sum(),
                    final_flip=(pred[ix, -1] != selected).sum(),
                    fixes=(~right & final).sum(),
                    losses=(right & ~final).sum(),
                )
            )
        groups = ref.groupby("group", sort=True).indices
        group_rows = list(groups.values())
        rng = np.random.default_rng(95121)
        boot_ids = rng.integers(len(groups), size=(1200, len(groups)))
        resamples = [
            np.concatenate([group_rows[i] for i in sample]) for sample in boot_ids
        ]
        for hop in (0, 2, 3, 4):
            use = np.ones(len(ref), bool) if not hop else ref.hop.eq(hop).to_numpy()
            cases = ref.index[use]
            early_fits.append(
                dict(
                    model=model,
                    hop=hop,
                    n=use.sum(),
                    median_early_contraction=np.median(early_rate[use]),
                    acc_r=ref.ok[use].mean(),
                    fact_r=fact[use].mean(),
                )
            )
            for t, sub in comp[comp.case_id.isin(cases)].groupby("loop"):
                trajectories.append(
                    dict(
                        model=model,
                        hop=hop,
                        loop=t,
                        n=len(sub),
                        accuracy=sub.ok.mean(),
                        **sub[
                            ["prefix_step", "answer_step", "prefix_lag2", "prefix_lag3"]
                        ]
                        .median()
                        .to_dict(),
                    )
                )
            for threshold in (0.01, 0.05, 0.10):
                last_bad = np.where(movement >= threshold, np.arange(2, 129), 1).max(
                    axis=1
                )
                reached = last_bad + 1 <= 126
                when = np.where(reached, last_bad + 1, 128)
                thresholds.append(
                    dict(
                        model=model,
                        hop=hop,
                        threshold=threshold,
                        n=use.sum(),
                        reached=(reached & use).sum(),
                        restricted_mean=when[use].mean(),
                        median=np.median(when[use]),
                        stable_wrong128=(reached & use & (correct[:, -1] == 0)).sum(),
                        acc_r=ref.ok[use].mean(),
                        acc128=correct[use, -1].mean(),
                        fact_r=fact[use].mean(),
                    )
                )
            compare = ref.loc[cases].groupby("group").ok.mean().mean()
            if hop:
                old = archive[
                    (archive.model == model) & (archive.k == hop) & (archive.depth == r)
                ]
                # Dory has no independent historical fact-chain run to compare.
                # Its later addition to the hop table is derived from this run.
                if model not in ("dory1.0-4b-bf16", "inkling-2-mini-base"):
                    old = old.iloc[0]
                    checks.append(
                        dict(
                            model=model,
                            hop=hop,
                            archive=old.accuracy,
                            rerun=compare,
                            difference=compare - old.accuracy,
                        )
                    )
        gain = (end.ok - ref.ok).to_numpy()
        flips = end.pred.ne(ref.pred).astype(int).to_numpy()
        for hop in [0, 2, 3, 4]:
            eligible = fact.eq(1.0) & (ref.hop.eq(hop) if hop else True)
            known_facts.append(
                dict(
                    model=model,
                    R=r,
                    hop=hop,
                    n=int(eligible.sum()),
                    correct_r=int(ref.ok[eligible].sum()),
                    correct_2r=int(end.ok[eligible].sum()),
                    correct128=int(correct[eligible, -1].sum()),
                    fixes=int((eligible & (gain == 1)).sum()),
                    losses=int((eligible & (gain == -1)).sum()),
                )
            )
        for metric, values in dict(
            acc_r=ref.ok,
            acc_2r=end.ok,
            acc128=correct[:, -1],
            gain_2r=gain,
            flip_2r=flips,
            bridge_accuracy_delta=bridge.ok - ref.ok,
            bridge_step_delta=bridge.prefix_step - ref.prefix_step,
            fact_accuracy=fact,
            prefix_r=ref.prefix_step,
            answer_r=ref.answer_step,
        ).items():
            vec = np.asarray(values)
            lo, hi = np.quantile([vec[i].mean() for i in resamples], [0.025, 0.975])
            reference.append(
                dict(
                    model=model,
                    R=r,
                    n=len(ref),
                    groups=len(groups),
                    metric=metric,
                    value=vec.mean(),
                    low=lo,
                    high=hi,
                )
            )
        second = comp[comp.loop.eq(2)].set_index("case_id").loc[ref.index]
        for window, early, late in [("2_to_R", second, ref), ("R_to_2R", ref, end)]:
            if window == "2_to_R" and r == 2:
                continue  # No prediction interval exists when R is already loop 2.
            prospective.extend(
                prospective_effects(model, window, early, late, resamples)
            )
        # Tied values at the within-hop median stay together in the lower-motion arm.
        low = ref.prefix_step <= ref.groupby("hop").prefix_step.transform("median")
        for tag, ind in (
            ("all", np.ones(len(ref), bool)),
            ("lower", low),
            ("higher", ~low),
        ):
            rates.append(
                dict(
                    model=model,
                    R=r,
                    group=tag,
                    n=sum(ind),
                    wrong_r=sum(ind & ref.ok.eq(0)),
                    right_r=sum(ind & ref.ok.eq(1)),
                    fixes=sum(ind & (gain == 1)),
                    losses=sum(ind & (gain == -1)),
                    flips=sum(ind & (flips == 1)),
                )
            )
    for filename, rows in dict(
        trajectories=trajectories,
        thresholds=thresholds,
        reference=reference,
        prospective=prospective,
        transitions=rates,
        archive_check=checks,
        online_stops=stops,
        early_contraction=early_fits,
        known_components=known_facts,
    ).items():
        pd.DataFrame(rows).to_csv(output / f"{filename}.csv", index=False)
    cross = []
    groups = [
        (hop, t, "sustained_entry", df, -df.restricted_mean.to_numpy())
        for (hop, t), df in pd.DataFrame(thresholds).groupby(["hop", "threshold"])
    ]
    groups.extend(
        (hop, np.nan, "early_contraction", df, df.median_early_contraction.to_numpy())
        for hop, df in pd.DataFrame(early_fits).groupby("hop")
    )
    orders = np.array(list(permutations(range(len(DEPTHS)))))
    for hop, t, measure, df, x in groups:
        for col in ["acc_r", "fact_r"]:
            y = df[col].to_numpy()
            if np.unique(x).size < 2 or np.unique(y).size < 2:
                rho = p = np.nan
            else:
                a, b = rankdata(x), rankdata(y)
                rho = np.corrcoef(a, b)[0, 1]
                ac, bc = a - a.mean(), b - b.mean()
                null = bc[orders] @ ac / (np.linalg.norm(ac) * np.linalg.norm(bc))
                p = np.mean(abs(null) >= abs(rho) - 1e-10)
            cross.append(
                dict(
                    hop=hop,
                    measure=measure,
                    threshold=t,
                    metric=col,
                    rho=rho,
                    p=p,
                    weights=len(df),
                )
            )
    pd.DataFrame(cross).to_csv(output / "cross_checkpoint.csv", index=False)


if __name__ == "__main__":
    main()
