"""Plot the two fixed three-loop checkpoints on identical plain text."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from score_review2_inkling import ROOT


def main():
    data = pd.read_csv(ROOT / "depth.csv").query("subset=='all'")
    assert len(data) == 6 and (data.n == 714).all()
    mpl.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "axes.edgecolor": "#596572",
            "axes.labelcolor": "#182936",
            "ytick.labelsize": 8.5,
            "xtick.labelsize": 8.5,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.8))
    fig.subplots_adjust(left=0.085, bottom=0.18, right=0.987, top=0.84, wspace=0.29)
    for ax, stat, label in zip(
        axes,
        ("mean", "accuracy"),
        ("Mean P(correct number) (%)", "Greedy accuracy (%)"),
        strict=True,
    ):
        for variant, caption, color, marker, style, offset in [
            ("base", "Inkling 2 Mini Base", "#17669A", "o", "-", -0.04),
            ("post", "Inkling 2 Mini (post-trained)", "#B64C1A", "s", "--", 0.04),
        ]:
            g = data[data.variant == variant].sort_values("loop")
            assert g.loop.tolist() == [1, 2, 3]
            values = g[stat].to_numpy()
            errors = 100 * np.stack(
                [values - g[stat + "_lo"], g[stat + "_hi"] - values]
            )
            ax.errorbar(
                g.loop + offset,
                100 * values,
                yerr=errors,
                fmt=marker,
                color=color,
                ls=style,
                lw=1.65,
                elinewidth=1.1,
                capsize=2.8,
                ms=4.3,
                markeredgewidth=0.9,
                label=caption,
            )
        ax.set(
            xlim=(0.8, 3.2),
            xticks=[1, 2, 3],
            ylim=(0, 80),
            yticks=np.arange(0, 81, 20),
            xlabel="Loops per position",
            ylabel=label,
        )
        ax.tick_params(length=3, pad=2.8)
        ax.grid(axis="y", lw=0.65, color="#DEE4EA")
        ax.set_axisbelow(True)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        frameon=False,
        ncol=2,
        bbox_to_anchor=(0.5, 1.007),
        columnspacing=2,
        handletextpad=0.55,
    )
    for extension in ["png", "pdf"]:
        fig.savefig(
            ROOT / f"paired.{extension}", dpi=200, bbox_inches="tight", pad_inches=0.04
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
