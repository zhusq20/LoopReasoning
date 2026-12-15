"""Paper figures from completed layer-grid summaries; shared scales compare model architectures."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd


def export(fig, path, title, caption, note):
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    path.with_suffix(".md").write_text(f"# {title}\n\n{caption}\n\n{note}\n")
    repo = Path(__file__).resolve().parents[1]
    try:
        rel = path.with_suffix(".pdf").resolve().relative_to(repo)
    except ValueError:
        rel = path.with_suffix(".pdf").resolve()
    path.with_suffix(".tex").write_text(
        "\\begin{figure*}[t]\n  \\centering\n  \\includegraphics[width=\\textwidth]{"
        + str(rel)
        + "}\n  \\caption{"
        + caption
        + "}\n  \\label{fig:"
        + path.name.replace("_", "-")
        + "}\n\\end{figure*}\n"
    )


def plot(args):
    plt.rcParams.update(
        {
            "font.size": 7.2,
            "legend.fontsize": 6.8,
            "axes.labelsize": 7.6,
            "pdf.fonttype": 42,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
        }
    )
    cells = pd.read_csv(args.summary / "cells.csv")
    shares = pd.read_csv(args.summary / "shares.csv")
    first_answer = "first_answer" if args.pilot else "first_answer_word"
    models = [args.loop, args.plain]
    names = {
        args.loop: "Ouro-1.4B" if args.loop == "ouro-1.4b" else args.loop,
        args.plain: args.plain.replace("-Base", ""),
    }
    metrics = [
        ("entropy", "all", "Attention entropy"),
        ("update", "all", "Log relative update"),
        ("skip_all", "scored", "Loss increase (nat)"),
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6.75, 5.15), layout="constrained")
    gs = fig.add_gridspec(
        3, 4, height_ratios=[1, 1, 0.09], width_ratios=[1, 1, 1, 2.55]
    )
    keys = []
    for j, (metric, sub, label) in enumerate(metrics):
        part = cells[
            (cells.measure == metric)
            & (cells.subset == sub)
            & cells.stage.isin(["loop", "segment"])
        ]
        mats = [
            part[part.model == m].pivot(index="loop", columns="layer", values="value")
            for m in models
        ]
        lo = min(x.min().min() for x in mats)
        hi = max(x.max().max() for x in mats)
        norm = Normalize(min(lo, 0) if metric == "skip_all" else lo, hi)
        for i, (model, mat) in enumerate(zip(models, mats)):
            ax = fig.add_subplot(gs[i, j])
            im = ax.imshow(
                mat.to_numpy(),
                cmap="viridis",
                norm=norm,
                aspect="auto",
                interpolation="nearest",
            )
            ticks = [0, len(mat.columns) - 1]
            ax.set_xticks(ticks, [str(mat.columns[k]) for k in ticks])
            ax.set_yticks(range(len(mat)), mat.index if j == 0 else [])
            if j == 0:
                ax.set_ylabel(names[model] + ("\nLoop" if i == 0 else "\nSegment"))
            if i == 1:
                ax.set_xlabel("Layer in segment")
            else:
                ax.set_xlabel("Layer in loop")
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[2, j]), orientation="horizontal")
        cb.set_label(label)
        cb.set_ticks([lo, hi], labels=[f"{lo:.2g}", f"{hi:.2g}"])
        keys.append((metric, sub, label))
    bars = gs[:, 3].subgridspec(3, 1)
    ss = shares[(shares.scope == "all") & (shares.scale == "native")]
    palette = ["#256f85", "#d07b26", "#a8a9b0"]
    for j, (metric, sub, label) in enumerate(keys):
        ax = fig.add_subplot(bars[j])
        mat = ss[(ss.measure == metric) & (ss.subset == sub)].pivot(
            index="model", columns="component", values="value"
        )
        order = sorted(mat.index, key=lambda m: (m.startswith(("Qwen", "Smol")), m))
        labels = [
            m.replace("tml-d24-varloop-research", "Inkling variable")
            .replace("inkling-2-mini", "Inkling fixed")
            .replace("dory1.0-4b-bf16", "Dory-4B")
            .replace("-Base", "")
            for m in order
        ]
        bottom = np.zeros(len(order))
        for color, k, human in zip(
            palette,
            ["layer", "loop", "interaction"],
            ["Layer", "Loop / segment", "Interaction"],
        ):
            ax.barh(
                np.arange(len(order)),
                100 * mat.loc[order, k],
                left=bottom,
                color=color,
                label=human,
                height=0.8,
            )
            bottom += 100 * mat.loc[order, k].to_numpy()
        ax.set_yticks(range(len(order)), labels, fontsize=6.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.set_xlabel(label + " variance (%)")
        if j == 0:
            ax.legend(
                ncols=3,
                loc="lower right",
                bbox_to_anchor=(1, 1.01),
                frameon=False,
                fontsize=6.5,
                columnspacing=0.55,
                handlelength=0.7,
            )
        ax.spines[["top", "right"]].set_visible(False)
    caption = (
        "Layer and loop contributions to attention concentration, relative residual update, and the increase in reference-text loss after skipping a single layer execution. "
        "Heatmaps share a color scale within each measurement. Bars show fractions of the variation across the grid of mean cell values. Plain models are split into four consecutive segments."
    )
    if args.pilot:
        caption += " The timing pilot contains the same 32 texts for every checkpoint."
    export(
        fig,
        args.out / "section5_grid",
        "Layer and loop contributions across checkpoints",
        caption,
        "Each text is weighted equally within the relevant measurement. Entropy excludes rows with one possible key. Update values are on the natural-log scale. Skips are measured in nats per clean scored unit. The heatmaps include only recurring layers or plain-model segments.",
    )
    fig, axes = plt.subplots(
        3, 2, figsize=(6.75, 3.75), sharex="col", sharey="row", layout="constrained"
    )
    for j, m in enumerate(models):
        for i, measure in enumerate(["write_cos", "skip_front", "skip_back"]):
            ax = axes[i, j]
            for sub, color, style in zip(
                ["all"] if i == 0 else ["computed", "copy", "ordinary", first_answer],
                ["#174d64", "#ce6a16", "#5b8052", "#97446b"],
                ["-", "--", "-.", ":"],
            ):
                z = cells[
                    (cells.model == m)
                    & (cells.measure == measure)
                    & (cells.subset == sub)
                ].copy()
                z["order"] = z.stage.map(
                    {"prelude": 0, "loop": 1, "segment": 1, "coda": 2}
                )
                z = z.sort_values(["order", "loop", "layer"])
                assert len(z) > 0, (m, measure, sub)
                ax.plot(
                    np.arange(1, len(z) + 1) / len(z),
                    z.value,
                    color=color,
                    ls=style,
                    lw=1.2,
                    label={
                        "computed": "Computed number",
                        "copy": "Copied unit",
                        "ordinary": "Ordinary word",
                        "first_answer": "First answer unit",
                        "first_answer_word": "First answer word",
                    }.get(sub, sub),
                )
            if j == 0:
                ax.set_ylabel(
                    ["Write cosine", "Prefix skip (nat)", "Suffix skip (nat)"][i]
                )
            if i == 2:
                ax.set_xlabel(names[m] + " relative depth")
                if j == 0:
                    starts = np.flatnonzero((z.stage == "loop") & (z.layer == 1))
                    ticks = np.r_[(starts + 1) / len(z), 1.0]
                    ax.set_xticks(ticks, [f"{t:.2f}" for t in ticks])
            ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc="outside upper center", frameon=False)
    caption = (
        "Residual write direction and effects of skipping one layer execution on reference-text predictions. "
        "The middle row skips only predictor positions in the prefix. The bottom row skips only predictor positions in the suffix. "
        "Both rows score the same suffix. Relative depth includes layers before and after the recurrent block."
    )
    if args.pilot:
        caption += " The timing pilot contains the same 32 texts for every checkpoint."
    export(
        fig,
        args.out / "section5_depth",
        "Write direction and causal effects along executed depth",
        caption,
        "Each dataset uses its frozen text boundary. Positions that predict the first suffix token belong to the suffix. Loss increases are measured in nats per clean unit. The upper row averages over all predictor positions.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("summary", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--loop", default="ouro-1.4b")
    p.add_argument("--plain", default="Qwen3-1.7B-Base")
    plot(p.parse_args())
