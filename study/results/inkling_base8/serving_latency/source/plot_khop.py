"""Overlay the same recurrent depths on the two independent lookup evaluations."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import ROOT


def main():
    out = ROOT / "results/khop"
    with (out / "official_varloop.csv").open() as f:
        official = {(int(r["passes"]), int(r["k"])): float(r["percent"]) for r in csv.DictReader(f)}
    with (ROOT / "results/tml-d24-varloop-research/fictional_greedy.csv").open() as f:
        local = {(int(r["depth"]), int(r["k"])): 100*float(r["exact"])
                 for r in csv.DictReader(f) if r["k"] != "all"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    depths = (1, 2, 3, 5, 10)
    hops = range(1, 11)
    colors = ("#9aa4af", "#5b84b0", "#126382", "#b46a08", "#942638")
    for ax, values, title in zip(axes, (official, local), ("Published N-Hop Lookup", "Independent lookup questions")):
        ax.axhline(20, color="#555", ls="--", lw=0.9)
        for depth, color in zip(depths, colors):
            ax.plot(hops, [values[depth, k] for k in hops], marker="o", markersize=3.5,
                    color=color, lw=1.8, label=f"{depth} pass" if depth == 1 else f"{depth} passes")
        ax.set(title=title, xlabel="Required lookups per question", xticks=list(hops), ylim=(0,105), xlim=(0.75,10.25))
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Direct-answer accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
    fig.subplots_adjust(left=0.09, right=0.98, wspace=0.09, top=0.89, bottom=0.23)
    fig.savefig(out / "varloop_lookup.png", dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
