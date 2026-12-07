"""Plot each complete weight's own early-to-late trajectory and physical-layer attention."""

import argparse
import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from early_late_coverage import ROOT


def groups(path):
    result = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            result[row["model"]].append(row)
    return result


def draw(dataset):
    folder = ROOT / "summary" / dataset
    geometry = groups(folder / "model_rounds.csv")
    for measure in ("step", "attention"):
        if measure == "attention" and dataset == "GSM8K":
            continue
        data = geometry if measure == "step" else groups(folder / "model_attention.csv")
        fig, axs = plt.subplots(
            (len(data) + 2) // 3,
            3,
            figsize=(13, 2.35 * ((len(data) + 2) // 3)),
            layout="constrained",
            squeeze=False,
        )
        for (m, rows), ax in zip(data.items(), axs.flat):
            ax.set_title(m, loc="left", fontsize=10)
            if measure == "step":
                # The first row compares to initialization and has a distinct meaning across architectures.
                chosen = rows[1:]
                for field, label, col in (
                    ("absolute_median", "Step", "#145e85"),
                    ("before_median", "State before step", "#be652c"),
                ):
                    ax.plot(
                        [int(r["update_ends_at_round"]) for r in chosen],
                        [float(r[field]) for r in chosen],
                        color=col,
                        label=label,
                        marker=".",
                        markersize=5,
                        lw=1.3,
                    )
                ax.set_yscale("log")
                right = int(chosen[-1]["update_ends_at_round"])
                ax.set_xticks(
                    np.arange(2, right + 1, max(1, right // 5)) if right > 2 else [2]
                )
            else:
                x = np.array([int(r["executed_layer"]) for r in rows])
                y = np.array(
                    [
                        float(r["entropy_all_positions"])
                        if r["entropy_all_positions"]
                        else np.nan
                        for r in rows
                    ]
                )
                mask = np.isfinite(y)
                ax.plot(x[mask], y[mask], lw=0.7, color="#80868a")
                for local, c, label in (
                    (False, "#145e85", "Global"),
                    (True, "#be652c", "Local"),
                ):
                    which = mask & np.array(
                        [("sliding" in r["attention_type"]) == local for r in rows]
                    )
                    ax.scatter(x[which], y[which], s=5, color=c, label=label)
                for a, b in zip(rows, rows[1:]):
                    if (a["stage"], a["round_or_segment"]) != (
                        b["stage"],
                        b["round_or_segment"],
                    ):
                        ax.axvline(
                            int(a["executed_layer"]) + 0.5,
                            color="#c6c9cb",
                            lw=0.55,
                            zorder=0,
                        )
                ax.set_ylim(0, 1)
            ax.grid(axis="y", alpha=0.15)
        for ax in list(axs.flat)[len(data) :]:
            ax.set_visible(False)
        axs.flat[0].legend(fontsize=8, frameon=False, ncol=2)
        n = next(iter(geometry.values()))[0]["n"]
        if measure == "step":
            fig.suptitle(
                f"{dataset} · Median prompt-end state and step length · {int(n):,} questions per model"
            )
            fig.supxlabel(
                "Round ending the update (seven- or 28-layer segments for D28 or D112)"
            )
            fig.supylabel("Median L2 norm (model-specific logarithmic scales)")
        else:
            fig.suptitle(
                f"{dataset} · Attention entropy over visible prompt positions · {int(n):,} questions per model"
            )
            fig.supxlabel(
                "Executed physical layer (vertical lines mark stage or round boundaries)"
            )
            fig.supylabel("Mean normalized entropy")
        for ext in ("pdf", "png"):
            fig.savefig(folder / f"model_{measure}.{ext}", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("2Wiki", "MuSiQue", "GSM8K"))
    draw(p.parse_args().dataset)
