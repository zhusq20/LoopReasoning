"""Plot the measured MATH-500 cost-quality trade-off and equal-depth routing contrasts."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def table(path, keys):
    with path.open() as f:
        return {tuple(row[k] for k in keys): row for row in csv.DictReader(f)}


def main(out):
    quality = table(out / "quality.csv", ["model", "arm"])
    costs = table(out / "full_cost.csv", ["model", "arm"])
    paired = table(out / "paired.csv", ["model", "source", "target"])
    plt.rcParams.update(
        {
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    )
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(9.0, 3.65),
        gridspec_kw={"width_ratios": [1.1, 1]},
        layout="constrained",
    )
    styles = {
        "variable": ("Variable-pass checkpoint", "#ab541d", "s"),
        "fixed": ("Fixed three-pass checkpoint", "#176488", "o"),
    }
    for model, (name, color, marker) in styles.items():
        arms = ["one", "two", "three"]
        baseline = float(costs[model, "one"]["total_s"])
        x = [float(costs[model, a]["total_s"]) / baseline for a in arms]
        y = [100 * float(quality[model, a]["accuracy"]) for a in arms]
        lows = [s - 100 * float(quality[model, a]["ci_lo"]) for a, s in zip(arms, y)]
        highs = [100 * float(quality[model, a]["ci_hi"]) - s for a, s in zip(arms, y)]
        # A point on this line has the same time per correct answer as its one-pass run.
        left.plot([1, x[-1]], [y[0], y[0] * x[-1]], color=color, ls=":", lw=1.25)
        left.errorbar(
            x,
            y,
            yerr=[lows, highs],
            color=color,
            marker=marker,
            lw=1.5,
            ms=5,
            capsize=3,
            label=name,
        )
        for i, (xx, yy) in enumerate(zip(x, y)):
            off = (4, -11) if model == "fixed" else (-4, 9)
            ha = "left" if model == "fixed" else "right"
            left.annotate(
                str(i + 1),
                (xx, yy),
                xytext=off,
                textcoords="offset points",
                color=color,
                ha=ha,
                fontsize=8,
            )
        for j, a in enumerate(("reuse_first", "reuse_second")):
            row = paired[model, a, "three"]
            v = float(row["delta_pp"])
            lo = float(row["ci_lo_pp"])
            hi = float(row["ci_hi_pp"])
            yy = 1 - j + (0.10 if model == "fixed" else -0.10)
            right.errorbar(
                v,
                yy,
                xerr=[[v - lo], [hi - v]],
                ms=5,
                fmt=marker,
                color=color,
                capsize=3,
                lw=1.4,
            )
    left.set(
        title="Extra passes on the same weights",
        xlabel="Time for all 500 answers / one-pass time",
        ylabel="MATH-500 final-answer accuracy (%)",
    )
    left.set_ylim(0, 64)
    left.xaxis.set_major_locator(MaxNLocator(5))
    left.grid(axis="y", alpha=0.18)
    handles, names = left.get_legend_handles_labels()
    handles.append(Line2D([], [], color="0.4", ls=":", lw=1.25))
    left.legend(
        handles,
        [*names, "One-pass time per correct answer"],
        frameon=False,
        loc="upper left",
        fontsize=8,
    )
    right.axvline(0, color="#6c6c6c", lw=0.9, ls="--")
    right.set_yticks(
        [1, 0], ["Reuse pass 1\non passes 2 and 3", "Reuse pass 2\non pass 3"]
    )
    right.set_ylim(-0.53, 1.52)
    right.set(
        title="All three passes executed",
        xlabel="Accuracy gain from reselecting experts (pp)",
    )
    right.grid(axis="x", alpha=0.18)
    for name in ("tradeoff.pdf", "tradeoff.png"):
        fig.savefig(out / name, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
