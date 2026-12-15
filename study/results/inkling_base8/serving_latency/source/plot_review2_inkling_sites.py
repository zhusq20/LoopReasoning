"""Paper figure for the time course of name, options and answer-site interventions."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from score_review2_inkling_interventions import OUT


def main():
    data = pd.read_csv(OUT / "sites_summary.csv").query("subset=='all'")
    assert len(data) == 48 and data.n.eq(1000).all()
    mpl.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#566675",
            "axes.labelcolor": "#182936",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(6.6, 2.85))
    fig.subplots_adjust(left=0.12, bottom=0.19, right=0.99, top=0.85, wspace=0.13)
    for ax, site, label in zip(
        axes,
        ("name", "options", "answer"),
        (
            "Loop of name swap",
            "Loop of options + cue swap",
            "Loop of answer site swap",
        ),
        strict=True,
    ):
        for model, name, color, marker, style, offset in [
            ("base", "Base, plain text", "#17669A", "o", "-", -0.095),
            ("post", "Post-trained, plain text", "#B64C1A", "s", "--", 0),
            ("chat", "Post-trained, chat", "#316C50", "^", ":", 0.095),
        ]:
            x = data[(data.site == site) & (data.model == model)].sort_values("loop")
            assert x.loop.tolist() == [1, 2, 3]
            y = x.net_cf_n.to_numpy()
            err = np.array([y - 10 * x.net_cf_lo, 10 * x.net_cf_hi - y])
            ax.errorbar(
                x.loop + offset,
                y,
                yerr=err,
                ls=style,
                lw=1.55,
                color=color,
                fmt=marker,
                ms=4.5,
                elinewidth=1.05,
                capsize=2.4,
                markeredgewidth=0.9,
                label=name,
            )
        ax.set(
            xlim=(0.72, 3.28),
            xticks=[1, 2, 3],
            xlabel=label,
            ylim=(-55, 875),
            yticks=np.arange(0, 801, 200),
        )
        ax.tick_params(length=3, pad=2.5)
        ax.grid(axis="y", lw=0.65, color="#DBE2E9")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Extra paired choices per 1,000")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.012),
        columnspacing=1.4,
        handletextpad=0.45,
        frameon=False,
    )
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"sites.{ext}", dpi=210, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    main()
