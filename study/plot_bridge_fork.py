"""Paper-size plot of the frozen single-boundary transfer tests."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd
from score_bridge_fork import OUT


def main():
    e = pd.read_csv(OUT / "effects.csv").query(
        "view=='restored' and loop==5 and subset=='all'"
    )
    j = pd.read_csv(OUT / "joint.csv").query(
        "view=='restored' and loop==5 and task=='both_relations'"
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.25), sharey=True)
    for ax, conf, label in zip(
        axes, ["single", "prefix"], ["First turn + later cues", "First turn only"]
    ):
        part = (
            pd.concat([e[e.config.eq(conf)], j[j.config.eq(conf)]])
            .set_index("task")
            .loc[["bridge", "final", "both_relations"]]
        )
        v = 100 * part.over_orthogonal.to_numpy()
        ax.errorbar(
            v,
            [2, 1, 0],
            xerr=[
                v - 100 * part.over_orthogonal_low.to_numpy(),
                100 * part.over_orthogonal_high.to_numpy() - v,
            ],
            fmt="o",
            lw=1.4,
            ms=4,
            color="#216981",
            capsize=2.5,
        )
        ax.axvline(0, color="#888888", lw=0.7, ls="--")
        ax.set(
            yticks=[2, 1, 0],
            yticklabels=["Donor bridge", "New endpoint", "Both relations"],
            xlim=(-1.5, 21.5),
            xticks=[0, 5, 10, 15, 20],
            ylim=(-0.55, 2.5),
            xlabel=f"{label}\nGain over control (pp)",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.15, right=0.985, wspace=0.14, bottom=0.28, top=0.96)
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(folder / f"fork_transfer.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    main()
