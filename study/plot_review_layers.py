"""W1.2 loop-by-layer probe maps for the paired three-hop task."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results/review_layers"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.labelcolor": "#162d42",
        "xtick.color": "#162d42",
        "ytick.color": "#162d42",
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
    }
)
grid = pd.read_csv(OUT / "grid.csv")
fig = plt.figure(figsize=(6.7, 2.26))
for h in range(1, 4):
    ax = fig.add_axes([0.069 + (h - 1) * 0.276, 0.213, 0.257, 0.755])
    frame = grid[grid.hop == h].pivot(index="loop", columns="layer", values="accuracy")
    assert frame.shape == (10, 12) and frame.notna().all().all()
    im = ax.imshow(
        frame.to_numpy() * 100,
        aspect="auto",
        origin="lower",
        vmin=15,
        vmax=100,
        cmap="viridis",
        interpolation="none",
    )
    ax.set(
        xticks=[0, 1, 3, 5, 7, 9, 11],
        xticklabels=[1, 2, 4, 6, 8, 10, 12],
        yticks=range(10),
        yticklabels=range(1, 11) if h == 1 else [],
        xlabel=f"Shared layer (hop {h})",
    )
    if h == 1:
        ax.set_ylabel("Loop pass")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=2.5)
    ax.set_yticks(np.arange(0.5, 9.5, 1), minor=True)
    ax.set_xticks(np.arange(0.5, 11.5, 1), minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="white", linewidth=0.38, alpha=0.25)
cax = fig.add_axes([0.909, 0.213, 0.016, 0.755])
bar = fig.colorbar(im, cax=cax, ticks=[20, 40, 60, 80, 100])
bar.outline.set_visible(False)
bar.ax.tick_params(length=0, pad=2.5)
bar.set_label("Probe accuracy (%)", labelpad=1)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"hop_layers.{ext}", dpi=330, facecolor="white")
plt.close(fig)
caption = (
    "Linear readout accuracy for each hop of a three-hop lookup in Inkling-V. "
    "The model reads the tables, query and five choices before predicting a letter. "
    "Each cell uses a separate five-way ridge classifier at the final prompt position on 1,000 held-out questions. "
    "Chance accuracy is 20%."
)
(
    FIG / "hop_layers.md"
).write_text(f"""# Intermediate entities across layers and loop passes

{caption}

## Conditions

Every panel uses the same 500 held-out tables and two queries per table. Hop labels refer to the entity reached after each lookup. Layer numbers restart at one for each pass. The input to the classifier is the current shared layer output. The underlying model receives no classifier predictions. All panels share the color scale. Exact results are in [grid.csv](../grid.csv).

## Interpretation

On pass three the second-hop classifier reaches 55.1% at layer ten and the third-hop classifier reaches 61.0% at layer twelve. The first above-chance signals follow a different order under a simultaneous lower confidence band. The maps alone do not establish a causal order. See the [intervention results](../effects.csv).
""")
(FIG / "hop_layers.tex").write_text(
    r"""\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{study/results/review_layers/figures/hop_layers.pdf}
  \caption{"""
    + caption.replace("%", r"\%")
    + r"""}
  \label{fig:lookup-hop-layers}
\end{figure*}
"""
)
