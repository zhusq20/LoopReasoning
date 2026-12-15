"""Plot all-question probability trajectories at paper width."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results/review2/beam_pass_c"
SERIES = [
    ("ouro-1.4b", "Ouro-1.4B", "#17669C", "o", "-"),
    ("ouro-2.6b", "Ouro-2.6B", "#BB5420", "s", "--"),
    ("dory1.0-4b-bf16", "Dory", "#74519D", "^", "-."),
    ("inkling-2-mini", "Inkling fixed", "#007568", "D", "-"),
    ("tml-d24-varloop-research", "Inkling variable", "#A23060", "v", "--"),
    ("parcae-770m", "Parcae", "#9A5A06", "s", "--"),
    ("huginn-0125", "Huginn", "#3F4C98", "o", "-"),
]


def main():
    frame = pd.read_csv(ROOT / "depth_trajectories.csv").query("subset == 'all'")
    assert len(frame) == 58 and (frame.n == 714).all()
    mpl.rcParams.update(
        {
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#5D6874",
            "xtick.color": "#26323B",
            "ytick.color": "#26323B",
            "axes.labelcolor": "#172533",
            "legend.fontsize": 8.25,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(6.75, 2.96), gridspec_kw={"width_ratios": [1.18, 1]}
    )
    fig.subplots_adjust(left=0.092, right=0.988, bottom=0.165, top=0.772, wspace=0.23)
    for i, (model, label, color, marker, style) in enumerate(SERIES):
        ax = a if i < 5 else b
        g = frame[frame.model == model].sort_values("depth")
        assert g.depth.tolist() == list(range(1, int(g.default_depth.iloc[0]) + 1))
        ax.fill_between(
            g.depth, g.p_lo * 100, g.p_hi * 100, color=color, alpha=0.12, linewidth=0
        )
        ax.plot(
            g.depth,
            g.mean_p * 100,
            color=color,
            lw=1.5,
            marker=marker,
            ms=6.3 if i == 0 else 4 if i < 5 else 3.1,
            markeredgecolor="white",
            markeredgewidth=0.4,
            ls=style,
            label=label,
        )
    for ax in (a, b):
        ax.set_xlabel("Loops per position")
        ax.grid(axis="y", color="#DEE4E8", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=3, pad=3)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.025),
            frameon=False,
            ncol=3 if ax is a else 2,
            columnspacing=0.9,
            handlelength=1.8,
            borderaxespad=0,
            handletextpad=0.35,
        )
    a.set_ylabel("Mean P(correct number) (%)")
    a.set(
        xticks=[1, 2, 3, 4, 5], xlim=(0.87, 5.13), ylim=(0, 60), yticks=range(0, 61, 10)
    )
    b.set(
        xticks=[1, 4, 8, 16, 24, 32],
        xlim=(0.15, 32.85),
        ylim=(0, 2.6),
        yticks=[0, 0.5, 1, 1.5, 2, 2.5],
    )
    for ext in ("pdf", "png"):
        fig.savefig(
            ROOT / f"depth_probability.{ext}",
            dpi=200,
            bbox_inches="tight",
            pad_inches=0.035,
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
