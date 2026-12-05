"""Paper-size figures for the depth-budget, gold-rank, and hidden-state experiments."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from score_loop_evidence import OUT

FIG = OUT / "figures"
COLORS = ("#126987", "#bd501c", "#614b8b", "#436838")
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def budget():
    cells = pd.read_csv(OUT / "budget_cells.csv")
    fig, axes = plt.subplots(
        1, 2, figsize=(6.7, 2.5), sharey=True, layout="constrained"
    )
    for ax, mode, label in zip(
        axes,
        ("cot", "filler"),
        ("Generated draft budget (tokens)", "Matched dot budget (tokens)"),
    ):
        for (depth, df), color, marker, style in zip(
            cells[cells["mode"] == mode].groupby("depth"),
            COLORS,
            "os^",
            ("-", "--", "-."),
        ):
            ax.plot(
                df.budget,
                100 * df.accuracy,
                style,
                marker=marker,
                color=color,
                lw=1.65,
                ms=4,
                label=f"{depth} loop" if depth == 1 else f"{depth} loops",
                mfc="white" if depth == 5 else color,
            )
        ax.set(xlabel=label, xticks=[0, 32, 96, 192], ylim=(25, 100))
    axes[0].set_ylabel("Complete answers correct (%)")
    axes[1].legend(loc="upper left", frameon=False)
    fig.savefig(FIG / "budget_scaling.pdf")
    plt.close(fig)


def gold_ranks():
    df = pd.read_csv(OUT / "paper_token_trajectories.csv")
    df = df[(df["subset"] == "single") & (df.model == "tml-d24-varloop-research")]
    fig, (ax, rank) = plt.subplots(1, 2, figsize=(6.7, 2.5), layout="constrained")
    for (k, part), color, style in zip(df.groupby("k"), COLORS, ("-", "--", "-.", ":")):
        ax.plot(
            part.loop,
            part.oracle_rate * 100,
            style,
            marker="o",
            ms=3,
            color=color,
            lw=1.65,
            label=f"Top {k}",
        )
    ax.set(
        xlabel="Loop",
        ylabel="Gold answer in top k (%)",
        xticks=range(1, 6),
        ylim=(40, 100),
    )
    ax.legend(frameon=False, ncol=2, loc="lower right", handlelength=1.5)
    part = df[df.k == 1]
    rank.fill_between(
        part.loop.to_numpy(),
        part.gained_rank_q25.to_numpy(),
        part.gained_rank_q75.to_numpy(),
        color="#bbdce4",
        label="Interquartile range",
    )
    rank.plot(
        part.loop,
        part.gained_rank_median,
        marker="o",
        lw=1.8,
        color=COLORS[0],
        label="Median",
    )
    rank.set(
        xlabel="Loop",
        ylabel="Gold rank on corrected items",
        xticks=range(1, 6),
        yticks=[1, 2, 4, 6, 8],
        ylim=(8.6, 0.5),
    )
    rank.legend(frameon=False, loc="lower right")
    fig.savefig(FIG / "corrected_answers.pdf")
    plt.close(fig)


def coda_correlations(observations, summary):
    ranks = pd.read_csv(
        OUT / "tml-d24-varloop-research_ranks.csv", float_precision="round_trip"
    )
    keys = ["dataset", "id", "loop"]
    data = observations.merge(
        ranks[keys + ["gold_logp"]],
        on=keys,
        validate="one_to_one",
        how="outer",
        indicator=True,
    ).sort_values(keys)
    assert data["_merge"].eq("both").all()
    data["gold_change"] = data.groupby(keys[:2]).gold_logp.diff()
    base = data[data.loop == 1].set_index(keys[:2])
    rng = np.random.default_rng(119)
    # Keep the same question draws across transitions and both correlation series.
    draws = np.hstack(
        [
            rng.choice(indices, size=(3000, len(indices)), replace=True)
            for indices in base.groupby("group").indices.values()
        ]
    )
    rows = []
    for loop, part in data[data.loop > 1].groupby("loop"):
        part = part.set_index(keys[:2]).loc[base.index]
        assert part.group.equals(base.group) and len(part) == summary.loc[loop, "n"]
        fields = [
            ("rho_core_coda_relative_step", "core_relative_step", "coda_relative_step"),
            ("rho_coda_step_gold_logp_change", "coda_relative_step", "gold_change"),
        ]
        for metric, x_field, y_field in fields:
            x, y = part[x_field].to_numpy(), part[y_field].to_numpy()
            rho = spearmanr(x, y).statistic
            np.testing.assert_allclose(rho, summary.loc[loop, metric], atol=1e-8)
            xrank, yrank = (rankdata(v[draws], axis=1) for v in (x, y))
            xrank -= xrank.mean(axis=1, keepdims=True)
            yrank -= yrank.mean(axis=1, keepdims=True)
            boot = np.sum(xrank * yrank, axis=1) / (
                np.linalg.norm(xrank, axis=1) * np.linalg.norm(yrank, axis=1)
            )
            low, high = np.quantile(boot, [0.025, 0.975])
            rows.append(dict(loop=loop, metric=metric, rho=rho, low=low, high=high))
    return pd.DataFrame(rows)


def geometry():
    summary = pd.read_csv(OUT / "coda_geometry.csv").set_index("loop").sort_index()
    observations = pd.read_csv(
        OUT / "coda_observations.csv", float_precision="round_trip"
    )
    correlations = coda_correlations(observations, summary)
    final = observations[observations.loop == 5]
    fig, ((alignment, corr), (cdf, paired)) = plt.subplots(
        2, 2, figsize=(6.85, 4.8), layout="constrained"
    )

    for observed, shuffled, label, color, marker in [
        (
            "debiased_linear_cka",
            "within_group_shuffle_cka_median",
            "Full states",
            COLORS[2],
            "o",
        ),
        ("delta_cka", "delta_shuffled_median", "Updates", COLORS[3], "s"),
    ]:
        alignment.plot(
            summary.index,
            summary[observed],
            color=color,
            lw=1.65,
            marker=marker,
            ms=4,
            label=label,
        )
        alignment.plot(
            summary.index,
            summary[shuffled],
            color=color,
            lw=1.3,
            ls="--",
            marker=marker,
            ms=3.5,
            mfc="white",
            label=f"{label}, shuffled",
        )
    alignment.set(
        xlabel="Readout loop",
        ylabel="Loop–coda similarity (CKA)",
        xticks=summary.index,
        ylim=(-0.025, 0.55),
        yticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5],
    )
    alignment.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.7,
    )

    corr.axhline(0, color="#939393", ls=":", lw=1)
    for metric, label, color, marker, style in [
        ("rho_core_coda_relative_step", "Loop step vs. coda step", COLORS[0], "o", "-"),
        (
            "rho_coda_step_gold_logp_change",
            "Coda step vs. change in gold log prob.",
            COLORS[1],
            "s",
            "--",
        ),
    ]:
        series = correlations[correlations.metric == metric]
        corr.errorbar(
            series.loop,
            series.rho,
            yerr=[series.rho - series.low, series.high - series.rho],
            color=color,
            ls=style,
            marker=marker,
            ms=4,
            lw=1.65,
            capsize=2.5,
            elinewidth=1,
            label=label,
        )
    corr.set(
        xlabel="Loop transition",
        ylabel="Spearman correlation",
        xlim=(1.8, 5.2),
        ylim=(-0.16, 0.66),
        yticks=[-0.1, 0, 0.2, 0.4, 0.6],
    )
    corr.set_xticks([2, 3, 4, 5], ["1→2", "2→3", "3→4", "4→5"])
    corr.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, handlelength=1.7
    )

    for name, label, color, style in [
        ("core", "Loop state", COLORS[0], "-"),
        ("coda", "Post-coda", COLORS[1], "--"),
    ]:
        v = np.sort(final[f"{name}_relative_step"].to_numpy()) * 100
        cdf.step(
            np.r_[0, v, 55],
            np.r_[np.arange(len(v) + 1) * 100 / len(v), 100],
            where="post",
            color=color,
            ls=style,
            lw=1.75,
            label=f"{label} (median {np.median(v):.2f}%)",
        )
    cdf.set(
        xlabel="Relative step size, loop 4→5 (%)",
        ylabel="Questions at or below (%)",
        xlim=(0, 55),
        ylim=(-2, 103),
        yticks=[0, 25, 50, 75, 100],
    )
    cdf.legend(frameon=False, loc="lower right", handlelength=1.6)

    paired.plot(
        [0, 55],
        [0, 55],
        ls=":",
        lw=1,
        color="#939393",
        zorder=0,
        label="Equal step sizes",
    )
    paired.scatter(
        100 * final.core_relative_step,
        100 * final.coda_relative_step,
        s=6,
        alpha=0.4,
        linewidths=0,
        color=COLORS[0],
        rasterized=True,
    )
    paired.set(
        xlabel="Loop step size, loop 4→5 (%)",
        ylabel="Post-coda step size (%)",
        xlim=(0, 55),
        ylim=(0, 55),
        xticks=range(0, 51, 10),
        yticks=range(0, 51, 10),
    )
    paired.legend(frameon=False, loc="lower right", handlelength=1.6)
    fig.savefig(FIG / "coda_distributions.pdf", dpi=300)
    fig.savefig(FIG / "coda_distributions.png", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    budget()
    gold_ranks()
    geometry()
