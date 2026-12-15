"""Draw Figure 10b from the audited 15 points at ICML panel and column widths."""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from review2_flops import CAPS, DEPTHS, OUT, rows


def draw(folder, compact):
    data = list(rows(folder / "summary.csv"))
    assert [(int(r["depth"]), int(r["budget"])) for r in data] == [
        (d, b) for d in DEPTHS for b in CAPS
    ]
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "font.size": 6.6 if compact else 9,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "text.color": "#202328",
            "axes.labelcolor": "#202328",
            "axes.edgecolor": "#33363a",
        }
    )
    fig, ax = plt.subplots(figsize=(1.64, 1.32) if compact else (3.25, 2.12))
    fig.subplots_adjust(
        left=0.232 if compact else 0.158,
        right=0.964 if compact else 0.963,
        top=0.96 if compact else 0.954,
        bottom=0.327 if compact else 0.219,
    )
    ax.set_xscale("log", base=2)
    ax.set_xlim(0.41, 4.42)
    ax.set_ylim(25, 107)
    ax.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    ax.set_yticks([25, 50, 75, 100])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.2, pad=1.65 if compact else 3)
    ax.set_ylabel("Accuracy (%)", labelpad=0.9 if compact else 3)
    ax.set_xlabel(
        "Inference FLOPs" + ("\n" if compact else " ") + "(TFLOPs per question)",
        labelpad=1.6 if compact else 4,
    )
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.38)
    ax.set_axisbelow(True)
    for d, col, mark in zip(
        DEPTHS, ["#f49a4b", "#cc5b06", "#753309"], ["o", "s", "^"], strict=True
    ):
        part = [r for r in data if int(r["depth"]) == d]
        x = [float(r["tflops_per_question"]) for r in part]
        y = [float(r["accuracy_pct"]) for r in part]
        ax.plot(
            x,
            y,
            marker=mark,
            color=col,
            label=f"{d} loop" + ("s" if d > 1 else ""),
            markersize=3 if compact else 5.1,
            markeredgecolor="white",
            markeredgewidth=0.45 if compact else 0.65,
            linewidth=1.06 if compact else 1.65,
            clip_on=False,
        )
    ax.legend(
        loc="upper left",
        fontsize=6.15 if compact else 8.4,
        frameon=True,
        framealpha=1,
        edgecolor="none",
        facecolor="white",
        fancybox=False,
        borderaxespad=0.25,
        handletextpad=0.35,
        handlelength=1.4,
        labelspacing=0.19,
        borderpad=0,
    )
    fig.canvas.draw()
    box = ax.get_tightbbox(fig.canvas.get_renderer())
    assert (
        box.x0 >= 0
        and box.y0 >= 0
        and box.x1 <= fig.bbox.width
        and box.y1 <= fig.bbox.height
    ), box
    stem = "figure10b" if compact else "figure10b_column"
    fig.savefig(folder / (stem + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(folder / (stem + ".png"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    draw(args.out, True)
    draw(args.out, False)
