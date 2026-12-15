"""Plot answer accuracy and movement on the same 256 MQuAKE questions."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent / "results/pretraining_depth_window"


def profile(rows):
    subset = [row for row in rows if row["task"] == "composed"]
    correct = np.array([[p == row["gold"] for p in row["choice"]] for row in subset])
    residual = np.array([row["residual"] for row in subset])
    return 100 * correct.mean(0), 100 * np.median(residual, axis=0)


def main():
    font = next(p for p in font_manager.findSystemFonts() if "NotoSansCJK-Regular" in p)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(),
                         "axes.unicode_minus": False, "pdf.fonttype": 42, "font.size": 11})
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.7))
    fig.subplots_adjust(left=.074, right=.98, bottom=.19, top=.79, wspace=.26)
    colors = {"fixed": "#225999", "mixed": "#a84018"}
    labels = {"fixed": "固定八轮", "mixed": "混合四、八、十二轮"}
    runs = sorted(OUT.glob("*_*.json"))
    profiles = {}
    for file in runs:
        row = json.loads(file.read_text())
        depths = row["depths"]
        key = (row["schedule"], row["window"])
        profiles.setdefault(key, []).append(profile(row["after"]))
        if "baseline" in row:
            before = profile(row["baseline"])
    for i, axis in enumerate(ax):
        axis.plot(depths, before[i], color="#777777", ls=":", marker=".", label="续训前")
        for (depth, window), values in sorted(profiles.items()):
            assert len(values) == 2
            series = np.mean(values, axis=0)[i]
            axis.plot(depths, series, color=colors[depth], ls="-" if window=="full" else "--",
                      marker="o" if window=="full" else "s", ms=5,
                      label=labels[depth] + ("，完整反传" if window=="full" else "，末两轮反传"))
        axis.set_xticks(depths)
        axis.set_xlabel("读完相同题目后，测试时实际运行的轮数")
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=.15)
    ax[0].set_title("整道两跳题答对的比例（%）", loc="left", fontsize=13)
    ax[1].set_title("本轮相对上轮的状态位移中位数（%）", loc="left", fontsize=13)
    handles, names = ax[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=3, frameon=False,
               fontsize=9.4, bbox_to_anchor=(.5, 1.01))
    fig.text(.074, .035, "同一批 256 道五选一真实事实题。每个训练条件在两批不同百科文本上重复续训，图中取两次结果的平均。", fontsize=10)
    fig.savefig(OUT / "two_hop.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
