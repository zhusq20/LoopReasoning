"""Plot the paired state movement, annotated reasoning lengths, and a word-level fork."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

DEST = Path(__file__).resolve().parent / "results/inkling_draft_dynamics"


def main():
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK SC",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
        }
    )
    fig, (state, text, word) = plt.subplots(
        1, 3, figsize=(14, 4.9), gridspec_kw={"width_ratios": [1, 1.35, 1.2]}
    )
    fig.subplots_adjust(left=0.064, right=0.98, top=0.80, bottom=0.25, wspace=0.42)
    table = pd.read_csv(DEST / "paired_questions.csv")
    paired = table.pivot(index="qid", columns="a", values="core")[[1, 3]]
    for a, b in paired.to_numpy():
        state.plot([1, 2], [a, b], color="#bbcad2", lw=1.4, marker="o", ms=3.5)
    means = paired.mean().to_numpy()
    state.plot([1, 2], means, color="#16576d", lw=2.8, marker="o", ms=6, zorder=4)
    for x, y in enumerate(means, 1):
        state.annotate(
            f"{y:.1%}",
            (x, y),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color="#123d50",
            weight="bold",
        )
    state.set(
        xlim=(0.65, 2.35),
        ylim=(0, 0.55),
        xticks=[1, 2],
        xticklabels=["第 1 到 3 轮", "第 3 到 5 轮"],
        ylabel="位移 / 较早一轮的状态长度",
        title="在同一段草稿上，内部状态变了多少？",
    )
    state.yaxis.set_major_formatter(PercentFormatter(1))
    state.set_xlabel("细线各代表一题，粗线为 12 题平均")

    data = pd.read_csv(DEST / "behavior_by_draft.csv", dtype={"source": str})
    data = (
        data[data.source.isin(["1", "3", "5"])]
        .groupby("source")
        .mean()
        .loc[["1", "3", "5"]]
    )
    bottom = np.zeros(3)
    for field, label, color in [
        ("new_reasoning", "新推断或计算", "#23766f"),
        ("given_information", "首次复述题意", "#b4d0c5"),
        ("transition", "过渡语", "#dedfdf"),
        ("answer_format", "讨论写法与格式", "#e1b980"),
        ("repeat", "重复已有内容", "#b65d42"),
    ]:
        values = data[field].to_numpy()
        text.bar([1, 2, 3], values, 0.64, bottom=bottom, color=color, label=label)
        if field == "repeat":
            for x, y, v in zip([1, 2, 3], bottom, values, strict=True):
                text.text(
                    x,
                    y + v / 2,
                    f"{v:.0f}",
                    ha="center",
                    va="center",
                    color="white",
                    weight="bold",
                )
        bottom += values
    for x, y in enumerate(bottom, 1):
        text.text(x, y + 5, f"{y:.0f}", ha="center", weight="bold")
    text.set(
        xlim=(0.4, 3.6),
        ylim=(0, 345),
        xticks=[1, 2, 3],
        xticklabels=["1 轮", "3 轮", "5 轮"],
        ylabel="每题草稿的平均 token 数",
        title="少写的文字用在什么地方？",
    )
    text.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        frameon=False,
        fontsize=8,
    )

    forks = json.loads((DEST / "word_forks.json").read_text())
    for row, color in zip(
        [r for r in forks if r["gsm8k_index"] == 98],
        ["#ad563f", "#166777"],
        strict=True,
    ):
        word.plot(
            range(1, 6),
            row["p_each_pass"],
            lw=2.4,
            marker="o",
            color=color,
            label=row["choice"].strip(),
        )
    word.set(
        xlim=(0.75, 5.25),
        ylim=(0, 0.58),
        xticks=range(1, 6),
        ylabel="预测这个词的概率",
        xlabel="选下一个词前，中间层运行的轮数",
        title="堵车题已写出 5 辆车，下一句怎样开头？",
    )
    word.yaxis.set_major_formatter(PercentFormatter(1))
    word.legend(frameon=False, ncol=2, loc="upper left")
    for ax in (state, text, word):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4e8e8", lw=0.8)
        ax.spines[["left", "bottom"]].set_color("#9aa6ab")
        ax.set_title(ax.get_title(), loc="center", pad=14, fontsize=11.5, weight="bold")
    fig.suptitle(
        "Inkling 在 12 道 GSM8K 原题上的循环计算与草稿用词",
        fontsize=15,
        y=0.97,
        weight="bold",
    )
    fig.savefig(
        DEST / "draft_dynamics.png",
        dpi=170,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.18,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
