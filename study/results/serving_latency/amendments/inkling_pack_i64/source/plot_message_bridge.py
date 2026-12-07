"""Paper-size confirmation effects of changing only inter-loop messages."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd
from score_message_bridge import OUT


def main():
    data = pd.read_csv(OUT / "confirmation_effects.csv")
    table = (
        data[data.view.eq("restored")]
        .set_index("source")
        .loc[["question", "named_context", "name_word"]]
    )
    fig, ax = plt.subplots(figsize=(3.55, 2.05))
    for y, (_, r) in zip([2, 1, 0], table.iterrows()):
        ax.errorbar(
            100 * r.advantage,
            y,
            xerr=[[100 * (r.advantage - r.low)], [100 * (r.high - r.advantage)]],
            fmt="o",
            ms=4,
            color="#176b81",
            capsize=3,
            lw=1.5,
        )
    ax.axvline(20, color="#6a625e", linestyle="--", lw=1, label="Net-gain criterion")
    ax.set(
        yticks=[2, 1, 0],
        yticklabels=["Donor question", "Named context", "Entity name"],
        xlabel="Donor-bridge gain over control (pp)",
        xlim=(-1, 32),
        ylim=(-0.5, 2.5),
        xticks=[0, 10, 20, 30],
    )
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", frameon=False)
    fig.subplots_adjust(left=0.32, right=0.97, top=0.8, bottom=0.28)
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    for suffix in ["pdf", "png"]:
        fig.savefig(folder / f"confirmation.{suffix}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
    main()
