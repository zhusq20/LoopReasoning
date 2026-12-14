"""Render at single-column and full-width print sizes."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/lookup_replay"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
HOPS = list(range(1, 11))
DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10]
INK = "#182D41"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#B4C3CA",
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "text.color": INK,
        "pdf.fonttype": 42,
    }
)


def save(fig, stem, width, title, caption, conditions, interpretation):
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"{stem}.{ext}", dpi=330, facecolor="white")
    plt.close(fig)
    tex_caption = caption.replace("%", r"\%").replace("–", "--")
    (FIG / f"{stem}.md").write_text(
        f"# {title}\n\n{caption}\n\n## Conditions\n\n{conditions}\n\n## Interpretation\n\n{interpretation}\n"
    )
    env = "figure*" if width == r"\textwidth" else "figure"
    (FIG / f"{stem}.tex").write_text(
        f"\\begin{{{env}}}[t]\n  \\centering\n"
        f"  \\includegraphics[width={width}]{{study/results/lookup_replay/figures/{stem}.pdf}}\n"
        f"  \\caption{{{tex_caption}}}\n  \\label{{fig:{stem.replace('_', '-')}}}\n\\end{{{env}}}\n"
    )


def heatmap(acc):
    hops = HOPS + [12]
    scores = np.array([[100 * float(acc[h, d]["new"]) for h in hops] for d in DEPTHS])
    fig = plt.figure(figsize=(3.32, 2.3))
    ax = fig.add_axes([0.139, 0.18, 0.639, 0.79])
    cb = fig.add_axes([0.805, 0.18, 0.036, 0.79])
    im = ax.imshow(
        scores,
        aspect="auto",
        vmin=0,
        vmax=100,
        cmap="viridis",
        interpolation="nearest",
        origin="lower",
    )
    ax.set(
        xticks=range(len(hops)),
        xticklabels=hops,
        yticks=range(8),
        yticklabels=DEPTHS,
        xlabel="Number of lookups",
        ylabel="Loop passes",
    )
    ax.set_xticks(np.arange(0.5, len(hops) - 0.5, 1), minor=True)
    ax.set_yticks(np.arange(0.5, 7.5, 1), minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="#FFFFFF", alpha=0.27, linewidth=0.52)
    ax.spines[:].set_visible(False)
    color = fig.colorbar(im, cax=cb, ticks=range(0, 101, 20))
    color.set_label("Accuracy (%)", labelpad=2)
    color.outline.set_visible(False)
    caption = (
        "Direct-answer accuracy of Inkling-V on the 50-row reconstruction. Each column uses the same "
        "500 questions at all eight pass counts. The final column extends the study to 12 hops. No 11-hop questions were tested. Five choices give a 20% guessing rate."
    )
    conditions = (
        "The model reads all tables, the query and the choices. We prefill the assistant text header and greedily "
        "decode the answer. Scoring requires a single matching letter after trimming whitespace. "
        "Each row shows one tested pass count, with equal spacing between tested counts. "
        "The 12-hop extension adds City and River to the ten original domains. See [comparison.csv](../comparison.csv) for the exact values in column `new`."
    )
    interp = (
        "Three-hop accuracy peaks at four passes. Six-hop accuracy rises from "
        f"{scores[4, 5]:.1f}% at five passes to {scores[-1, 5]:.1f}% at ten passes. Both are close to chance. "
        "At twelve hops, accuracy stays below 50% at every tested depth."
    )
    save(
        fig,
        "lookup_replay_heatmap",
        r"\linewidth",
        "Inkling-V accuracy by chain length and loop count",
        caption,
        conditions,
        interp,
    )


def delta(acc, gains):
    fig = plt.figure(figsize=(6.55, 2.48))
    ax = fig.add_axes([0.104, 0.183, 0.881, 0.653])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E4EBEF", lw=0.62)
    ax.set_axisbelow(True)
    ax.axhline(0, color="#607A89", lw=0.8, zorder=2)
    lo, hi = -10, 12
    for arm, name, color, marker, offset in [
        ("tml", "TML (published)", INK, "D", -0.2),
        ("new", "50 rows (500 per hop)", "#007E78", "o", 0),
        ("half", "25 rows (100 per hop)", "#B35018", "s", 0.2),
    ]:
        x = np.array(HOPS) + offset
        y = 100 * np.array(
            [float(acc[h, 10][arm]) - float(acc[h, 5][arm]) for h in HOPS]
        )
        errs = None
        if arm != "tml":
            ends = 100 * np.array(
                [[float(gains[arm, h][k]) for h in HOPS] for k in ["lo", "hi"]]
            )
            np.testing.assert_allclose(
                y, [100 * float(gains[arm, h]["delta"]) for h in HOPS], atol=1e-6
            )
            lo = min(lo, np.min(ends))
            hi = max(hi, np.max(ends))
            errs = np.maximum(0, np.vstack([y - ends[0], ends[1] - y]))
        ax.errorbar(
            x,
            y,
            yerr=errs,
            label=name,
            color=color,
            fmt=marker,
            ms=4.6,
            mec="white",
            mew=0.52,
            elinewidth=1.0,
            linestyle="none",
            capsize=2.1,
            zorder=4,
        )
    step = 5 if hi - lo <= 36 else 10
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.set(
        xlim=(0.48, 10.52),
        xticks=HOPS,
        ylim=(lo - 1.6, hi + 1.6),
        xlabel="Number of lookups",
        ylabel="Accuracy change\n(percentage points)",
    )
    fig.legend(
        loc="upper center",
        ncol=3,
        frameon=False,
        columnspacing=1.3,
        handletextpad=0.23,
        bbox_to_anchor=(0.535, 1.005),
        fontsize=8,
    )
    caption = (
        "Change in direct-answer accuracy from five to ten loop passes for Inkling-V. "
        "Whiskers show pointwise 95% paired bootstrap intervals for reconstructed questions. "
        "The published chart provides no paired intervals for the change."
    )
    conditions = (
        "Each point is ten-pass accuracy minus five-pass accuracy. The 25-row variant uses the first 100 "
        "questions per hop of the 50-row reconstruction, preserving all options and their paths. "
        "Questions in the [TML chart](https://thinkingmachines.ai/news/inkling-2-mini/#mini-multi-hop-lookup) "
        "are separate. The two reconstructions overlap. Local intervals use 20,000 resamples within hop. "
        "Positions at each hop are offset for readability. Data are in [gains.csv](../gains.csv) and "
        "[comparison.csv](../comparison.csv)."
    )
    p, q = (100 * float(gains[a, 6]["delta"]) for a in ["new", "half"])
    interp = (
        f"At six hops, TML reports a change of +11.3 percentage points. The 50-row and 25-row estimates are "
        f"{p:+.1f} and {q:+.1f} points, respectively. The table widths are reconstruction choices. "
        "The published 50-entry figure describes the approximate size of each vocabulary pool."
    )
    save(
        fig,
        "lookup_replay_gains",
        r"\textwidth",
        "Extra passes and lookup accuracy",
        caption,
        conditions,
        interp,
    )


if __name__ == "__main__":
    with (OUT / "comparison.csv").open() as f:
        acc = {(int(row["hop"]), int(row["passes"])): row for row in csv.DictReader(f)}
    with (OUT / "gains.csv").open() as f:
        gains = {
            (row["arm"], int(row["hop"])): row
            for row in csv.DictReader(f)
            if row["start"] == "5" and row["end"] == "10" and row["hop"].isdigit()
        }
    heatmap(acc)
    delta(acc, gains)
