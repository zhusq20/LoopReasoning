"""Chinese-language research figures drawn directly from the frozen scoring tables."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D


INK = "#172D37"
MUTED = "#4F646D"
GRID = "#DCE4E5"
TEAL = "#087B76"
RUST = "#AC5138"
SLATE = "#52668F"
WHITE = "#FFFFFF"

NAMES = {
    "ouro": "IFM Ouro",
    "ouro-raw-injection": "IFM Ouro · raw injection",
    "middle": "IFM middle",
    "middle-prelude-injection": "IFM middle · prelude injection",
    "huginn": "IFM Huginn",
    "ouro-1.4b": "Ouro-1.4B",
    "ouro-2.6b": "Ouro-2.6B",
    "huginn-0125": "Huginn-0125",
    "parcae-770m": "Parcae-770M",
    "inkling-2-mini": "Inkling fixed",
    "tml-d24-varloop-research": "Inkling variable",
    "dory1.0-4b-bf16": "Dory-4B",
}


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def paper_style():
    fonts = font_manager.get_font_names()
    choices = (
        "Noto Sans SC",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Microsoft YaHei",
        "PingFang SC",
        "WenQuanYi Zen Hei",
    )
    font = next((family for family in choices if family in fonts), None)
    if font is None:
        raise RuntimeError(
            "Install Noto Sans SC or another Simplified Chinese font to render these figures."
        )
    return plt.rc_context(
        {
            "font.family": font,
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "pdf.fonttype": 42,
        }
    )


def rule(fig, y, start=0.045, end=0.963):
    fig.add_artist(
        Line2D(
            [start, end], [y, y], transform=fig.transFigure, color=GRID, linewidth=0.8
        )
    )


def export(fig, folder, stem):
    for fmt in ("png", "pdf"):
        fig.savefig(folder / f"{stem}.{fmt}", dpi=180)
    plt.close(fig)


def plot_final_step(stability, audit, dest):
    final = {}
    for row in stability:
        if row["dataset"] != "2Wiki":
            continue
        model = row["model"]
        if model not in final or int(row["to_depth"]) > int(final[model]["to_depth"]):
            final[model] = row
    if not final:
        return
    order = sorted(final, key=lambda m: int(final[m]["lost"]) - int(final[m]["gained"]))
    checks = {
        (r["model"], r["target"]): r
        for r in audit
        if r["dataset"] == "2Wiki" and r["condition"] == "trained_normal"
    }
    targets = ("evidence1", "answer")
    (n,) = {int(r["n"]) for r in final.values()}
    samples = {}
    for target in targets:
        (samples[target],) = {int(checks[m, target]["n"]) for m in order}

    with paper_style():
        fig = plt.figure(figsize=(12.8, max(6.4, 3.30 + 0.38 * len(order))))
        fig.text(
            0.045, 0.945, "最后一轮，哪些模型答对了更多题？", size=25, weight="bold"
        )
        fig.text(
            0.046,
            0.889,
            f"2WikiMultiHopQA  ·  {n:,} 道相同的问题  ·  各模型的倒数第二轮与最后一轮",
            size=12,
            color=MUTED,
        )
        rule(fig, 0.852)
        fig.text(0.045, 0.784, "模型", weight="bold", size=14)
        fig.text(0.045, 0.743, "按净增答对题数排序", color=MUTED, size=10)
        fig.text(0.248, 0.784, "完整短答", weight="bold", size=14)
        fig.text(0.248, 0.743, "改错", color=RUST, size=10.5, weight="bold")
        fig.text(0.285, 0.743, "向左", color=MUTED, size=10.5)
        fig.text(0.332, 0.743, "改对", color=TEAL, size=10.5, weight="bold")
        fig.text(0.369, 0.743, "向右   ·   单位为题", color=MUTED, size=10.5)
        for x, label, target in zip((0.59, 0.79), ("第一条证据", "最终答案"), targets):
            fig.text(x, 0.784, label, size=14, weight="bold")
            fig.text(
                x,
                0.743,
                f"读出准确率变化  ·  {samples[target]:,} 题",
                size=10,
                color=MUTED,
            )

        bottom, top = 0.163, 0.712

        def column(left, width, xlim):
            ax = fig.add_axes(
                [left, bottom, width, top - bottom],
                xlim=xlim,
                ylim=(len(order) - 0.5, -0.5),
            )
            ax.set_yticks([])
            ax.tick_params(axis="x", labelsize=9, pad=4)
            return ax

        model_ax = column(0.045, 0.196, (0, 1))
        model_ax.set_xticks([])
        short = column(0.248, 0.317, (-230, 650))
        short.set_xticks([-100, 0, 200, 400, 600], ["100", "0", "200", "400", "600"])
        readout = [column(x, 0.177, (-28, 26)) for x in (0.59, 0.79)]
        for ax in readout:
            ax.set_xticks([-20, 0, 20], ["−20", "0", "+20"])
        for ax in (short, *readout):
            ax.axvline(0, color="#A5B4B8", lw=0.9, zorder=0)
        for j, model in enumerate(order):
            if j:
                rule(fig, top - j * (top - bottom) / len(order))
            model_ax.text(0, j, NAMES[model], size=10.6, va="center")
            got, lost = (int(final[model][k]) for k in ("gained", "lost"))
            for value, direction, col in ((lost, -1, RUST), (got, 1, TEAL)):
                edge = value * direction
                short.barh(j, edge, height=0.39, color=col)
                short.annotate(
                    str(value),
                    (edge, j),
                    xytext=(4 * direction, 0),
                    textcoords="offset points",
                    ha="left" if direction > 0 else "right",
                    va="center",
                    size=10,
                    color=INK,
                )
            for ax, target in zip(readout, targets):
                r = checks[model, target]
                delta = (
                    100
                    * (int(r["after_correct"]) - int(r["before_correct"]))
                    / int(r["n"])
                )
                col = TEAL if delta > 0 else RUST if delta < 0 else MUTED
                ax.plot([0, delta], [j, j], color=col, lw=2.4, solid_capstyle="round")
                ax.plot(delta, j, "o", ms=4.7, color=col)
                direction = -1 if delta < 0 else 1
                label = f"{delta:+.1f}".replace("-", "−") if delta else "0.0"
                ax.annotate(
                    label,
                    (delta, j),
                    xytext=(5 * direction, 0),
                    textcoords="offset points",
                    ha="right" if direction < 0 else "left",
                    va="center",
                    size=10,
                    color=INK,
                )

        rule(fig, 0.110)
        fig.text(
            0.045,
            0.065,
            "读完材料和问题后，两轮各自生成完整短答，每一步都选概率最高的文字片段。",
            size=10.5,
            color=MUTED,
        )
        fig.text(
            0.045,
            0.025,
            "读出器根据作答前的内部状态，从四个候选中选一项。正负值表示准确率升降的百分点数。答案一栏只统计能配齐候选项的题。",
            size=10.5,
            color=MUTED,
        )
        export(fig, dest, "last_loop_2Wiki")


def plot_information_answers(folder):
    if not (folder / "answer_transitions.csv").exists():
        return
    answers = read_rows(folder / "answers.csv")
    events = sorted(
        read_rows(folder / "answer_transitions.csv"), key=lambda r: int(r["after"])
    )
    curves = read_rows(folder / "readout_curves.csv")
    ouro = sorted(
        (r for r in answers if r["model"] == "ouro"), key=lambda r: int(r["depth"])
    )
    (baseline,) = [r for r in answers if r["model"] == "d112"]
    bounds = [int(r["depth"]) for r in ouro]
    n = int(baseline["n"])
    with paper_style():
        fig = plt.figure(figsize=(11.2, 9.25))
        fig.text(
            0.06, 0.944, "证据何时能读出，答案何时能写对？", size=24, weight="bold"
        )
        dataset = "2WikiMultiHopQA" if folder.name == "2Wiki" else folder.name
        fig.text(
            0.061,
            0.899,
            f"{dataset}  ·  {n:,} 道题  ·  IFM Ouro 每轮执行 28 层，D112 依次执行 112 层",
            color=MUTED,
            size=12,
        )
        rule(fig, 0.87, 0.06, 0.954)
        fig.text(0.06, 0.827, "从每一层的状态读出什么", size=15, weight="bold")
        fig.text(
            0.06,
            0.790,
            "模型读完材料和问题后，读出器从四项中选一项。纵轴是选对的比例。中间实体和答案使用两项都能配齐候选的同一批题。",
            size=10.8,
            color=MUTED,
        )
        legends = [
            Line2D([], [], color=TEAL, lw=2.2, marker="o", ms=4, label="IFM Ouro"),
            Line2D([], [], color=SLATE, lw=1.6, ls=(0, (4, 2)), label="D112"),
            Line2D([], [], color=MUTED, lw=1.0, ls=(0, (1, 2)), label="随机选择 25%"),
        ]
        fig.legend(
            handles=legends,
            bbox_to_anchor=(0.96, 0.824),
            loc="center right",
            bbox_transform=fig.transFigure,
            frameon=False,
            ncol=3,
            handlelength=2,
            handletextpad=0.5,
            columnspacing=1.3,
            fontsize=10,
        )
        panels = [
            ("evidence1", "第一条证据所在的段落", 0.105, 0.573),
            ("evidence2", "第二条证据所在的段落", 0.583, 0.573),
            ("intermediate", "中间实体", 0.105, 0.360),
            ("answer", "最终答案", 0.583, 0.360),
        ]
        for target, label, left, bottom in panels:
            ax = fig.add_axes([left, bottom, 0.365, 0.148])
            subset = "eligible" if target.startswith("evidence") else "both"
            rows = [
                r
                for r in curves
                if r["target"] == target
                and r["subset"] == subset
                and r["condition"] == "trained_normal"
            ]
            (count,) = {int(r["n"]) for r in rows}
            ax.set_title(label, loc="left", pad=7, size=12.5, weight="bold")
            ax.set_title(f"{count:,} 题", loc="right", pad=7, size=10, color=MUTED)
            ax.set(
                xlim=(1, 112),
                ylim=(18, 92),
                yticks=[25, 50, 75],
                yticklabels=["25%", "50%", "75%"],
                xticks=[1, *bounds],
            )
            ax.tick_params(labelsize=9, pad=3)
            for y in (50, 75):
                ax.axhline(y, color=GRID, lw=0.6)
            ax.axhline(25, color=MUTED, lw=0.85, ls=(0, (1, 2)))
            for depth in bounds:
                ax.axvline(depth, color=GRID, lw=0.6)
            for model in ("d112", "ouro"):
                values = sorted(
                    (r for r in rows if r["model"] == model),
                    key=lambda r: int(r["depth"]),
                )
                x = [int(r["depth"]) for r in values]
                y = np.array([float(r["accuracy"]) * 100 for r in values])
                if model == "d112":
                    ax.plot(x, y, color=SLATE, lw=1.5, ls=(0, (4, 2)))
                else:
                    ax.plot(x, y, color=TEAL, lw=1.8)
                    ends = {d: v for d, v in zip(x, y) if d in bounds}
                    ax.scatter(
                        list(ends),
                        list(ends.values()),
                        s=17,
                        color=TEAL,
                        zorder=3,
                        clip_on=False,
                    )
                    if target == "evidence1":
                        for depth in bounds[-2:]:
                            ax.annotate(
                                f"{ends[depth]:.1f}%",
                                (depth, ends[depth]),
                                xytext=(-3, 6),
                                textcoords="offset points",
                                ha="right",
                                size=9.5,
                                color=TEAL,
                                weight="bold",
                                bbox=dict(facecolor=WHITE, edgecolor="none", pad=0.3),
                            )
        fig.text(
            0.525,
            0.306,
            "已执行的层数   ·   28、56、84、112 层分别是 Ouro 的第 1 至 4 轮末",
            ha="center",
            color=MUTED,
            size=10.3,
        )
        rule(fig, 0.282, 0.06, 0.954)
        fig.text(0.06, 0.237, "各轮独立写出完整短答", size=15, weight="bold")
        fig.text(
            0.06,
            0.201,
            f"每一步都选概率最高的文字片段。柱上数字为 {n:,} 题中答对的题数。",
            size=10.7,
            color=MUTED,
        )
        bar = fig.add_axes([0.104, 0.077, 0.405, 0.102])
        vals = [int(r["em_count"]) for r in [*ouro, baseline]]
        pos = [0, 1, 2, 3, 4.35]
        bar.bar(pos, vals, width=0.54, color=[TEAL] * len(ouro) + [SLATE], zorder=2)
        bar.set(
            ylim=(0, max(vals) * 1.30),
            xlim=(-0.55, 4.9),
            yticks=[],
            xticks=pos,
            xticklabels=[f"第 {i} 轮" for i in range(1, len(ouro) + 1)] + ["D112"],
        )
        bar.tick_params(labelsize=10, pad=4)
        bar.axhline(0, color=MUTED, lw=0.8)
        bar.axvline(3.64, color=GRID, lw=0.8)
        for p, v in zip(pos, vals):
            bar.annotate(
                str(v),
                (p, v),
                (0, 3),
                textcoords="offset points",
                ha="center",
                size=12,
                weight="bold",
                color=INK,
            )
        fig.text(0.295, 0.025, "IFM Ouro 各轮", ha="center", size=10, color=MUTED)
        fig.text(0.466, 0.025, "112 层", ha="center", size=10, color=MUTED)

        cols = [0.57, 0.754, 0.845, 0.93]
        titles = ["Ouro 相邻两轮", "首次答对", "改错", "重新答对"]
        for j, (x, title) in enumerate(zip(cols, titles)):
            fig.text(
                x,
                0.160,
                title,
                ha="left" if not j else "center",
                size=10.2,
                color=MUTED,
                weight="bold",
            )
        rule(fig, 0.147, cols[0], 0.957)
        for i, r in enumerate(events):
            a, b = (bounds.index(int(r[k])) + 1 for k in ("before", "after"))
            vals = [f"第 {a} → {b} 轮", r["first_correct"], r["lost"], r["recovered"]]
            for j, (x, value) in enumerate(zip(cols, vals)):
                fig.text(
                    x,
                    0.118 - 0.039 * i,
                    str(value),
                    ha="left" if not j else "center",
                    size=11.5,
                    weight="bold" if i == len(events) - 1 and j == 1 else "normal",
                )
        export(fig, folder, "figure2_information_answers")
