"""Held-out effects transmitted past the edited positions, at paper figure size."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from score_bridge_transfer import OUT


def main():
    timing = pd.read_csv(OUT / "paired_timing.csv")
    plotted = timing[(timing.view == "restored") & (timing.metric == "cf_advantage")]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.65, 2.48))
    for ax, (source, label) in zip(
        axes, [("implicit", "donor question"), ("entity_only", "named bridge")]
    ):
        rows = plotted[plotted.source == source]
        for task, series, color, symbol, style, dx in [
            ("bridge", "Donor bridge", "#176b81", "o", "-", -0.045),
            ("final", "New final answer", "#ab481c", "s", "--", 0.045),
        ]:
            part = rows[rows.task == task].sort_values("read_loop")
            y = part.estimate.to_numpy() * 100
            ax.errorbar(
                part.read_loop.to_numpy() + dx,
                y,
                yerr=np.array([y - 100 * part.low, 100 * part.high - y]),
                label=series,
                color=color,
                marker=symbol,
                linestyle=style,
                linewidth=1.6,
                markersize=4,
                capsize=2.4,
                elinewidth=0.95,
            )
        ticks = sorted(rows.read_loop.unique())
        ax.set(
            xticks=ticks, xlim=(ticks[0] - 0.3, 5.3), xlabel=f"Readout loop ({label})"
        )
        ax.axhline(0, linewidth=0.65, color="#737373", zorder=0)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Target − control (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.52, 1.005),
    )
    fig.subplots_adjust(left=0.105, right=0.987, bottom=0.208, top=0.805, wspace=0.14)
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "bridge_transfer.pdf")
    fig.savefig(folder / "bridge_transfer.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.size": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
        }
    )
    main()
