"""Paper figures for same-question state trajectories and the two budget experiments."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import pandas as pd

OUT = Path(__file__).resolve().parent / "results/paired_multihop"
FIG = OUT / "figures"
COLORS = ["#176aa3", "#be5419", "#1b836e", "#89549b", "#654535", "#333843", "#c43e88"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), "-"]
NAMES = {
    "ouro-1.4b": "Ouro-1.4B",
    "ouro-2.6b": "Ouro-2.6B",
    "huginn-0125": "Huginn",
    "parcae-770m": "Parcae",
    "tml-d24-varloop-research": "Inkling varloop",
    "inkling-2-mini": "Inkling fixed",
    "dory1.0-4b-bf16": "Dory-4B",
}
plt.rcParams.update(
    {
        "font.size": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def convergence():
    df = pd.read_csv(OUT / "trajectories.csv").query("hop == 0")
    fig = plt.figure(figsize=(6.8, 3.0), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.28], hspace=0.02, wspace=0.03)
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    for (model, label), color, ls in zip(NAMES.items(), COLORS, STYLES):
        sub = df[df.model == model].sort_values("loop")
        for ax, field in zip(axes, ["prefix_step", "accuracy"]):
            ax.plot(
                sub.loop, 100 * sub[field], color=color, ls=ls, lw=1.45, label=label
            )
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set(
            xticks=[1, 2, 4, 8, 16, 32, 64, 128], xlim=(0.93, 137), xlabel="Loop depth"
        )
        ax.xaxis.set_major_formatter(ScalarFormatter())
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Relative state change (%)")
    axes[0].set_yticks([0.1, 1, 10, 100])
    axes[0].yaxis.set_major_formatter(ScalarFormatter())
    axes[1].set(
        ylabel="Five-choice accuracy (%)", ylim=(0, 100), yticks=[0, 25, 50, 75, 100]
    )
    key = fig.add_subplot(grid[1, :])
    key.axis("off")
    key.legend(
        *axes[1].get_legend_handles_labels(),
        loc="center",
        ncol=4,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.1,
    )
    fig.savefig(FIG / "state_and_accuracy.pdf")
    fig.savefig(FIG / "state_and_accuracy.png", dpi=180)
    plt.close(fig)


def budgets():
    df = pd.read_csv(OUT / "budget_surface.csv")
    fig = plt.figure(figsize=(6.7, 4.65), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.13], hspace=0.04, wspace=0.05)
    for row, task in enumerate(["GSM8K", "N-hop"]):
        for col in range(2):
            mode = (
                "generated"
                if col == 0
                else ("user_dots" if row == 0 else "direct_complete")
            )
            sub = df[df.task.eq(task) & df.condition.eq(mode)]
            ax = fig.add_subplot(grid[row, col])
            for depth, color, ls, mark in zip(
                [1, 3, 5], COLORS, STYLES, ["o", "s", "^"]
            ):
                v = sub[sub.depth.eq(depth)].sort_values("budget")
                ax.plot(
                    v.budget,
                    100 * v.accuracy,
                    ls=ls,
                    marker=mark,
                    ms=3.7,
                    lw=1.55,
                    color=color,
                    label=f"{depth} loop" if depth == 1 else f"{depth} loops",
                )
            if sub.budget.max() > 192:
                ax.set_xscale("symlog", linthresh=128, base=2, linscale=0.65)
                ax.set_xticks(
                    [0, 96, 256, 1024, 2048], ["0", "96", "256", "1,024", "2,048"]
                )
                ax.set_xlim(-14, 2420)
            else:
                ax.set(xticks=[0, 32, 96, 192], xlim=(-5, 200))
            ax.set(
                ylabel=f"{task} accuracy (%)",
                ylim=(0, 100),
                yticks=[0, 25, 50, 75, 100],
                xlabel="Generated draft cap (tokens)"
                if not col
                else "Exact dots after question (tokens)",
            )
    key = fig.add_subplot(grid[2, :])
    key.axis("off")
    key.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        ncol=3,
        frameon=False,
        handlelength=2.5,
        columnspacing=2,
    )
    fig.savefig(FIG / "reasoning_budgets.pdf")
    plt.close(fig)


def lookup_readout():
    df = pd.read_csv(OUT / "budget_surface.csv").query("task=='N-hop'")
    fig = plt.figure(figsize=(6.7, 2.7), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.16], hspace=0.03, wspace=0.05)
    for j, (mode, ylabel) in enumerate(
        [
            ("direct_options", "Five-choice accuracy (%)"),
            ("direct_free_letter", "First-token accuracy (%)"),
        ]
    ):
        ax = fig.add_subplot(grid[0, j])
        for b, color, ls, mark in zip(
            [0, 256, 1024, 2048], COLORS, STYLES, ["o", "s", "^", "D"]
        ):
            v = df[df.condition.eq(mode) & df.budget.eq(b)].sort_values("depth")
            ax.plot(
                v.depth,
                100 * v.accuracy,
                ls=ls,
                marker=mark,
                ms=3.6,
                lw=1.6,
                color=color,
                label=f"{b:,} dots",
            )
        ax.set(
            ylabel=ylabel,
            xlabel="Loops per token",
            xticks=range(1, 6),
            ylim=(15, 60),
            yticks=[20, 30, 40, 50, 60],
        )
    key = fig.add_subplot(grid[1, :])
    key.axis("off")
    key.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        ncol=4,
        frameon=False,
        handlelength=2.25,
        columnspacing=1.5,
    )
    fig.savefig(FIG / "lookup_readout.pdf")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "figure",
        choices=["convergence", "budgets", "lookup", "all"],
        default="all",
        nargs="?",
    )
    args = p.parse_args()
    FIG.mkdir(exist_ok=True)
    if args.figure in ("convergence", "all"):
        convergence()
    if args.figure in ("budgets", "all"):
        budgets()
    if args.figure in ("lookup", "all"):
        lookup_readout()
