"""Figures for LOOP_ROLES_zh.md: one panel per model, at most three colored series per panel."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from loop_roles_engine import DEPTHS

S = Path(__file__).resolve().parent/"results/loop_roles/summary"
ORDER = ["ouro-1.4b", "ouro-2.6b", "huginn-0125", "parcae-770m", "dory1.0-4b-bf16",
         "tml-d24-varloop-research", "inkling-2-mini"]
LABEL = {"ouro-1.4b": "Ouro-1.4B", "ouro-2.6b": "Ouro-2.6B", "huginn-0125": "Huginn",
         "parcae-770m": "Parcae-770M", "dory1.0-4b-bf16": "Dory-4B",
         "tml-d24-varloop-research": "Inkling varloop", "inkling-2-mini": "Inkling 固定版"}
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
plt.rcParams.update({"font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
                     "axes.edgecolor": REF, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "lines.linewidth": 2, "figure.dpi": 150})


def panels(models, rows=1, height=2.6):
    cols = (len(models)+rows-1)//rows
    fig, axes = plt.subplots(rows, cols, figsize=(2.55*cols, height*rows), squeeze=False)
    return fig, axes


def bottom_legend(fig, ax, ncol=4):
    handles, labels = ax.get_legend_handles_labels()
    if ax.get_legend():
        ax.get_legend().remove()
    rows = -(-len(labels)//ncol)
    fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))


def mark_R(ax, name):
    ax.axvline(DEPTHS[name][0], color=REF, lw=1, ls=(0, (3, 3)))


def xscale(ax, name):
    from matplotlib.ticker import MaxNLocator
    if DEPTHS[name][1] > 40:
        ax.set_xscale("log", base=2)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def fig_transitions():
    t = pd.read_csv(S/"exp1_transitions.csv")
    models = [m for m in ORDER if m in set(t.model)]
    fig, axes = plt.subplots(2, len(models), figsize=(2.55*len(models), 5.0), squeeze=False)
    for j, m in enumerate(models):
        d = t[t.model == m]
        n = d.keep+d.switch_in_prev_top5+d.switch_new
        ax = axes[0, j]
        ax.plot(d.k, 100*d.fix/n, color=C1, label="由错改对")
        ax.plot(d.k, 100*d.brk/n, color=C2, label="由对改错")
        mark_R(ax, m)
        xscale(ax, m)
        ax.set_title(LABEL[m], color=INK, fontsize=9.5)
        if j == 0:
            ax.set_ylabel("占全部 714 题的百分比")
            ax.legend(frameon=False, fontsize=7)
        ax = axes[1, j]
        ax.plot(d.k, 100*d.state_step_median, color=C3)
        mark_R(ax, m)
        xscale(ax, m)
        ax.set_xlabel("第 k−1 轮 → 第 k 轮")
        if j == 0:
            ax.set_ylabel("答案位置状态位移中位数，%")
    bottom_legend(fig, axes[0, 0], 2)
    fig.suptitle("上：从 k−1 轮加到 k 轮，直接写出的完整答案由错变对、由对变错的比例。下：同一次更新中答案位置状态的相对位移。虚线为训练轮数 R",
                 fontsize=9, color=INK2, y=1.0)
    fig.tight_layout()
    fig.savefig(S/"fig1_transitions.png", bbox_inches="tight")


def fig_change_types():
    t = pd.read_csv(S/"exp1_transitions.csv")
    q = pd.read_csv(S/"exp1_question_transitions.csv")
    models = [m for m in ORDER if m in set(t.model)]
    fig, axes = panels(models)
    for j, m in enumerate(models):
        ax = axes[0, j]
        for src, style, tag in ((t, "-", "答案位置"), (q, ":", "题目位置")):
            d = src[src.model == m]
            n = d.keep+d.switch_in_prev_top5+d.switch_new
            ax.plot(d.k, 100*d.switch_in_prev_top5/n, color=C1, ls=style, label=f"{tag}：改选原前五名")
            ax.plot(d.k, 100*d.switch_new/n, color=C2, ls=style, label=f"{tag}：改选前五名以外")
        mark_R(ax, m)
        xscale(ax, m)
        ax.set_title(LABEL[m], color=INK, fontsize=9.5)
        ax.set_xlabel("第 k−1 轮 → 第 k 轮")
        if j == 0:
            ax.set_ylabel("首个 token 换词的位置，%")
    axes[0, 0].legend()
    bottom_legend(fig, axes[0, 0], 4)
    fig.suptitle("每多算一轮，首选 token 改成另一个 token 的位置比例，按新首选在上一轮是否已进前五分开。实线为答案位置，点线为题目内位置",
                 fontsize=9, color=INK2, y=1.02)
    fig.tight_layout()
    fig.savefig(S/"fig2_change_types.png", bbox_inches="tight")


def fig_probe():
    p = pd.read_csv(S/"exp2_probe.csv")
    models = [m for m in ORDER if m in set(p.model)]
    fig, axes = panels(models)
    for j, m in enumerate(models):
        ax = axes[0, j]
        for target, color, tag in (("last_intermediate", C1, "最后一个中间数"), ("final", C2, "最终答案"),
                                   ("first_problem_number", C3, "题中第一个数（核对用）")):
            d = p[(p.model == m) & (p.target == target) & (p.probe == "ridge_rep")]
            ax.plot(d.k, 100*d.acc, color=color, marker="o", ms=3, label=tag)
        ax.axhline(100*p[p.model == m].chance.iloc[0], color=REF, lw=1, ls=(0, (3, 3)), label="随机水平")
        mark_R(ax, m)
        xscale(ax, m)
        ax.set_ylim(0, 100)
        ax.set_title(LABEL[m], color=INK, fontsize=9.5)
        ax.set_xlabel("读出的轮次 k")
        if j == 0:
            ax.set_ylabel("探针在候选数中选对，%")
            ax.legend(frameon=False, fontsize=7)
    bottom_legend(fig, axes[0, 0], 3)
    fig.suptitle("岭回归探针：只用答案位置第 k 轮的状态，在题中数字、中间数和答案中挑出目标数（五折，测试数值不在训练中出现）", fontsize=9, color=INK2, y=1.02)
    fig.tight_layout()
    fig.savefig(S/"fig3_probe.png", bbox_inches="tight")


def fig_steer():
    s = pd.read_csv(S/"exp3_steer.csv")
    s = s[s.chosen & (s.direction != "none")]
    models = [m for m in ORDER if m in set(s.model)]
    if not models:
        return
    fig, axes = panels(models)
    val = lambda col: col.map(lambda x: 100*float(str(x).strip("()").split(",")[0]))
    for j, m in enumerate(models):
        ax = axes[0, j]
        g = s[(s.model == m) & (s.direction == "grad")].sort_values("k")
        r = s[(s.model == m) & (s.direction == "random")].sort_values("k")
        ax.plot(g.k, val(g.used), color=C1, marker="o", ms=3, label="答案变成用 a′ 重算的值")
        ax.plot(g.k, val(g.copied), color=C2, marker="o", ms=3, label="答案变成 a′ 本身")
        ax.plot(g.k, val(g.first_token), color=C3, marker="o", ms=3, label="只有开头被换成 a′ 的开头")
        ax.plot(r.k, val(r.used)+val(r.copied)+val(r.first_token), color=REF, marker="o", ms=3,
                label="随机方向，三者合计")
        ax.set_ylim(0, 100)
        xscale(ax, m)
        ax.set_title(f"{LABEL[m]}（n={int(g.n.iloc[0])}）", color=INK, fontsize=9.5)
        ax.set_xlabel("在第 k 轮推动")
        if j == 0:
            ax.set_ylabel("题目比例，%")
            ax.legend(frameon=False, fontsize=7)
    bottom_legend(fig, axes[0, 0], 4)
    fig.suptitle("在答案位置第 k 轮把状态从中间数 a 推向 a′，照常算完训练轮数后写下的答案", fontsize=9, color=INK2, y=1.02)
    fig.tight_layout()
    fig.savefig(S/"fig4_steer.png", bbox_inches="tight")


def fig_twohop():
    path = S/"exp3c_twohop_span.csv"
    if not path.exists():
        return
    s = pd.read_csv(path)
    models = [m for m in ORDER if m in set(s.model)]
    val = lambda col: col.map(lambda x: float(str(x).strip("()").split(",")[0]))
    C4 = "#f2a600"
    fig, axes = panels(models)
    for j, m in enumerate(models):
        ax = axes[0, j]
        d = s[s.model == m]
        for (scope, when), color, tag in ((("last", "once"), C1, "主语最后一个 token，只换第 k 轮"),
                                          (("last", "every"), C2, "主语最后一个 token，第 k 轮起每轮都换"),
                                          (("span", "once"), C3, "整个主语名，只换第 k 轮"),
                                          (("span", "every"), C4, "整个主语名，第 k 轮起每轮都换")):
            g = d[(d.scope == scope) & (d.when == when)].sort_values("k")
            ax.plot(g.k, val(g.used), color=color, marker="o", ms=3, label=tag)
        ax.set_ylim(0, 60)
        xscale(ax, m)
        ax.set_title(f"{LABEL[m]}（n={int(d.n.iloc[0])}）", color=INK, fontsize=9.5)
        ax.set_xlabel("开始替换的轮次 k")
        if j == 0:
            ax.set_ylabel("答案变成配对题答案的比例，%")
            ax.legend()
    bottom_legend(fig, axes[0, 0], 2)
    fig.suptitle("两跳事实题：把主语位置的状态换成配对题在同一轮的状态，照常算完训练轮数后写下的答案", fontsize=9, color=INK2, y=1.02)
    fig.tight_layout()
    fig.savefig(S/"fig6_twohop.png", bbox_inches="tight")


def fig_steps():
    s = pd.read_csv(S/"exp4_steps.csv")
    models = [m for m in ORDER if m in set(s.model)]
    fig, axes = panels(models)
    for j, m in enumerate(models):
        ax = axes[0, j]
        for g, color, tag in (("2", C1, "两步题"), ("3", C2, "三步题"), ("4-6", C3, "四到六步题")):
            d = s[(s.model == m) & (s.group == g)]
            curve = json.loads(d.acc_curve.iloc[0])
            ax.plot(range(1, len(curve)+1), [100*x for x in curve], color=color, label=f"{tag}（{int(d.n.iloc[0])}）")
        mark_R(ax, m)
        xscale(ax, m)
        ax.set_title(LABEL[m], color=INK, fontsize=9.5)
        ax.set_xlabel("每个位置的轮数 k")
        if j == 0:
            ax.set_ylabel("完整答案正确，%")
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("按参考解法的算式条数分组，只算 k 轮时直接写出的答案的正确率", fontsize=9, color=INK2, y=1.02)
    fig.tight_layout()
    fig.savefig(S/"fig5_steps.png", bbox_inches="tight")


if __name__ == "__main__":
    for f in (fig_transitions, fig_change_types, fig_probe, fig_steer, fig_twohop, fig_steps):
        f()
        print(f.__name__)
