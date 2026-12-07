"""Two figures with a common executed-depth axis for the preregistered IFM comparison."""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from early_late_report import COLORS, MODELS, inputs
from early_late_result_plots import plot_information_answers
from score_early_late import ROOT, load

def read(path):
    return list(csv.DictReader(path.open()))


def save(fig, folder, name):
    for fmt in ("png", "pdf"):
        fig.savefig(folder / (name + "." + fmt), dpi=175, bbox_inches="tight")
    plt.close(fig)


def figures(ds):
    out = ROOT / "summary" / ds
    layer = read(out / "layers.csv")
    x = np.arange(1, 113)
    depth = [28, 56, 84, 112]
    q = [r for r in inputs("eval") if r["dataset"] == ds]
    fig = plt.figure(figsize=(11.3, 7.0), layout="constrained")
    grid = GridSpec(3, 4, figure=fig, height_ratios=[2.0, 1.05, 1.2])
    a = [fig.add_subplot(grid[0, i]) for i in range(4)]
    path = fig.add_subplot(grid[1, :])
    step = fig.add_subplot(grid[2, :])
    o, d = [
        np.array([float(r["entropy"]) for r in layer if r["model"] == m])
        for m in MODELS
    ]
    scale = np.interp(np.linspace(1, 112, 28), x, d)
    for i, ax in enumerate(a):
        sl = slice(i * 28, (i + 1) * 28)
        ax.plot(x[sl], o[sl], color=COLORS[0], lw=2, label="Ouro")
        ax.plot(x[sl], d[sl], color=COLORS[1], lw=1.6, label="D112 same segment")
        ax.plot(
            x[sl],
            scale,
            color="#4f515a",
            lw=1.5,
            ls="--",
            label="D112 full depth, rescaled",
        )
        ax.set_title(f"Ouro round {i + 1}")
        ax.set(ylim=(0, 1), xticks=[i * 28 + 1, (i + 1) * 28])
        if i == 0:
            ax.set_ylabel("Normalized attention entropy")
            ax.legend(frameon=False, fontsize=8)
        else:
            ax.tick_params(labelleft=False)
    for m, color in zip(MODELS, COLORS):
        vals = load(ROOT / "eval" / m / "trace", q)
        label = "IFM Ouro" if m == "ouro" else "D112"
        path.plot(
            x,
            np.mean([r["layer_steps"] for r in vals], axis=0),
            color=color,
            lw=1.6,
            label=label,
        )
        for k, ls in (("absolute", "-"), ("before", "--"), ("path_length", ":")):
            med = np.median([[s[k] for s in r["movement"]] for r in vals], axis=0)
            step.plot(
                depth,
                med,
                ls,
                color=color,
                marker="o",
                label=label
                + " · "
                + {
                    "absolute": "segment step",
                    "before": "state before step",
                    "path_length": "sum of layer steps",
                }[k],
            )
    for ax in [path, step]:
        ax.set(xlim=(1, 112), xticks=[1, *depth], yscale="log")
        for t in depth[:-1]:
            ax.axvline(t, color="#999999", ls=":", lw=0.8)
        ax.legend(frameon=False, fontsize=8, ncol=2)
    path.set_ylabel("Mean layer step (L2)")
    step.set(xlabel="Executed layer", ylabel="Median length (L2)")
    fig.suptitle(
        f"{ds} · Attention over the prompt and displacement at the answer position (n={len(q):,})"
    )
    save(fig, out, "figure1_attention_steps")

    plot_information_answers(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["2Wiki", "MuSiQue"])
    figures(p.parse_args().dataset)
