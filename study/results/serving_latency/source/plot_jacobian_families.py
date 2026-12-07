"""Plot the update sizes and the effect of holding Inkling's selected experts fixed."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

OUT = Path(__file__).resolve().parent / "results/loop_jacobian/families"
NAMES = {
    "dory1.0-4b-bf16": ("Dory", "#1a6573", "o"),
    "parcae-770m": ("Parcae", "#5e739e", "s"),
    "inkling-2-mini": ("Inkling 固定三轮", "#a44d2d", "D"),
    "tml-d24-varloop-research": ("Inkling 可变轮数", "#7f6230", "^"),
}


def main():
    with (OUT / "by_depth.csv").open() as f:
        rows = {(r["model"], int(r["start_round"])): r for r in csv.DictReader(f)}
    depths = (1, 3, 8, 30)
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (distance, route) = plt.subplots(1, 2, figsize=(10.2, 4.55))
    fig.subplots_adjust(left=0.098, right=0.985, top=0.84, bottom=0.33, wspace=0.34)
    for name, (label, color, marker) in NAMES.items():
        series = [rows[name, t] for t in depths]
        assert all(int(r["questions"]) == 16 for r in series)
        distance.plot(
            range(4),
            [
                float(r.get("fp64_output_relative_step") or r["output_relative_step"])
                for r in series
            ],
            color=color,
            marker=marker,
            label=label,
        )
        if "inkling" not in name and not name.startswith("tml"):
            continue
        for key, mode, style in (
            ("integral8_error", "正常选专家", "-"),
            ("frozen_integral8_error", "固定专家名单", "--"),
        ):
            route.plot(
                range(4),
                [float(r[key]) for r in series],
                color=color,
                marker=marker,
                linestyle=style,
                label=f"{label}，{mode}",
            )
    for ax in (distance, route):
        ax.set_xticks(range(4), ["2→3", "4→5", "9→10", "31→32"])
        ax.set_xlim(-0.18, 3.18)
        ax.set_yscale("log")
        ax.set_xlabel("比较隐藏状态的两轮")
        ax.grid(axis="y", which="major", color="#d0d5d9", linewidth=0.65)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{100*v:.6f}".rstrip("0").rstrip(".") + "%")
        )
        ax.minorticks_off()
    distance.set_title("再算一轮，状态走了多远？", loc="left", fontweight="bold")
    distance.set_ylabel("实际改动 / 更新前的状态长度")
    distance.yaxis.set_major_locator(FixedLocator([1e-7, 1e-5, 1e-3, 0.1, 1]))
    route.set_title("专家名单怎样影响雅可比重建？", loc="left", fontweight="bold")
    route.set_ylabel("8 点积分的向量误差 / 同条件下的实际改动")
    route.yaxis.set_major_locator(FixedLocator([1e-5, 1e-4, 1e-3, 0.01, 0.1, 1]))
    for ax in (distance, route):
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(-0.04, -0.26),
            ncol=2 if ax is distance else 1,
            fontsize=8,
            frameon=False,
            columnspacing=1,
            handlelength=2.4,
            labelspacing=0.25,
        )
    fig.savefig(OUT / "jacobian_by_depth.png", dpi=175, bbox_inches="tight")
    fig.savefig(OUT / "jacobian_by_depth.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
