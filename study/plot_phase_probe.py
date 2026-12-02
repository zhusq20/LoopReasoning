"""Figures for the phase probe report (Chinese labels)."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "results/inkling_schedule/phase_probe"
FIX, VAR = OUT / "inkling-2-mini", OUT / "tml-d24-varloop-research"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#5f6368"
LATE = np.arange(33, 63)

mpl.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9a9a9a",
        "axes.labelcolor": "#191919",
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "lines.linewidth": 2,
        "lines.markersize": 5,
    }
)


def states(folder, label):
    return np.load(folder / f"states_{label}.npz")


def outputs(folder, label):
    return np.load(folder / f"outputs_{label}.npz")


def mean_over(folder, kind, labels, fn):
    return np.mean([fn((states if kind == "states" else outputs)(folder, l)) for l in labels], axis=0)


def loss(z):
    return z["heldout_loss"].mean(1)


def gate(z):
    return np.nanmean(z["gates"][:, 1:12, :, :, 1, 0], axis=(0, 2, 3))


def lag_profile(z, maxlag=8):
    D, n = z["distance"], z["state_norm"]
    return np.median(
        [[np.median(D[q, LATE, LATE - L] / n[q, LATE]) for L in range(1, maxlag + 1)] for q in range(len(D))], axis=0
    )


def accuracy(z):
    return (z["option_probs"].argmax(-1) == z["gold"][:, None]).mean(0)


def style(ax):
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def figure_rounds():
    """Routes repeat every three rounds; loss and message gate per round."""
    fig = plt.figure(figsize=(13, 8.2))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.05, 1], hspace=0.42, wspace=0.32)
    mixed = ["mixed_117", "mixed_519"]
    panels = [
        (FIX, ["released"], "固定版（发布权重）"),
        (FIX, mixed, "固定版，1–5 轮混合续训 96 次后"),
        (VAR, ["released"], "可变版（发布权重）"),
    ]
    for i, (folder, labels, title) in enumerate(panels):
        ax = fig.add_subplot(grid[0, i])
        ov = mean_over(folder, "states", labels, lambda z: z["route_overlap"].mean(0)[:12, :12])
        im = ax.imshow(ov, vmin=0.5, vmax=1, cmap="Blues", origin="upper")
        ax.set_xticks(range(12), range(1, 13), fontsize=8)
        ax.set_yticks(range(12), range(1, 13), fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("轮次")
        if i == 0:
            ax.set_ylabel("轮次")
        for s in ax.spines.values():
            s.set_visible(False)
    cax = fig.add_axes([0.92, 0.57, 0.012, 0.3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("两轮选中相同专家的比例", fontsize=9)
    cb.outline.set_visible(False)

    series = [
        (FIX, ["released"], "固定版（发布权重）", BLUE, "o"),
        (FIX, ["three_117", "three_519"], "固定版，固定三轮续训 96 次", AQUA, "^"),
        (FIX, mixed, "固定版，1–5 轮混合续训 96 次", ORANGE, "s"),
        (VAR, ["released"], "可变版（发布权重）", GRAY, "D"),
    ]
    ax = fig.add_subplot(grid[1, 0:2])
    for folder, labels, name, color, m in series:
        ax.plot(range(1, 13), mean_over(folder, "outputs", labels, loss), color=color, marker=m, label=name)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("读完原文片段后的循环轮数（在这一轮交给输出层）")
    ax.set_ylabel("下一个 token 的平均损失")
    ax.set_title("GSM8K 测试原文：32 段 × 64 个位置，每轮预测下一个 token", fontsize=11)
    for k in (3, 6, 9, 12):
        ax.axvline(k, color="#d0d0d0", linewidth=0.8, zorder=0)
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    ax = fig.add_subplot(grid[1, 2])
    for folder, labels, name, color, m in series:
        ax.plot(range(2, 13), mean_over(folder, "states", labels, gate), color=color, marker=m, label=name)
    ax.set_xticks(range(2, 13))
    ax.set_xlabel("轮次（第 1 轮不读消息）")
    ax.set_ylabel("消息门平均开度")
    ax.set_title("读上一轮消息的门开多大", fontsize=11)
    for k in (4, 7, 10):
        ax.axvline(k, color="#d0d0d0", linewidth=0.8, zorder=0)
    style(ax)
    fig.savefig(OUT / "rounds_routes_loss_gate.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_label(arm, seed, updates):
    # The 96-update fixed-three checkpoints are bitwise identical to the earlier three_<seed> runs.
    return f"three_{seed}" if (arm, updates) == ("three", 96) else f"{arm}_{seed}_{updates}"


def figure_exit_round(updates):
    """Fixed exit round 2 / 3 / 4: which lag does the late state return to?"""
    arms = [
        ("two", "固定两轮续训", ORANGE, "s"),
        ("three", "固定三轮续训", BLUE, "o"),
        ("four", "固定四轮续训", AQUA, "^"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    ax = axes[0]
    ax.plot(range(1, 9), lag_profile(states(FIX, "released")), color=GRAY, linestyle="--", marker="D", label="续训前")
    for arm, name, color, m in arms:
        labels = [run_label(arm, s, updates) for s in (117, 519)]
        ax.plot(range(1, 9), mean_over(FIX, "states", labels, lag_profile), color=color, marker=m, label=name)
    ax.set_xticks(range(1, 9))
    ax.set_xlabel("往前看几轮（L）")
    ax.set_ylabel("与 L 轮前状态的距离 / 当前状态长度")
    ax.set_title("第 34–63 轮的状态离几轮前最近", fontsize=11)
    ax.set_ylim(bottom=0)
    style(ax)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1]
    ax.plot(range(1, 13), loss(outputs(FIX, "released")), color=GRAY, linestyle="--", marker="D", label="续训前")
    for arm, name, color, m in arms:
        labels = [run_label(arm, s, updates) for s in (117, 519)]
        ax.plot(range(1, 13), mean_over(FIX, "outputs", labels, loss), color=color, marker=m, label=name)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("循环轮数")
    ax.set_ylabel("下一个 token 的平均损失")
    ax.set_title("GSM8K 测试原文，逐轮预测", fontsize=11)
    style(ax)

    ax = axes[2]
    ax.plot(range(1, 64), accuracy(outputs(FIX, "released")), color=GRAY, linestyle="--", linewidth=1.2, label="续训前")
    for arm, name, color, m in arms:
        labels = [run_label(arm, s, updates) for s in (117, 519)]
        ax.plot(range(1, 64), mean_over(FIX, "outputs", labels, accuracy), color=color, linewidth=1.4, label=name)
    ax.set_xlabel("循环轮数")
    ax.set_ylabel("四选一答对率（64 题）")
    ax.set_title("ARC 科学题，每轮取四个选项中概率最高的", fontsize=11)
    ax.set_xlim(1, 63)
    style(ax)
    fig.suptitle(f"只改训练时交给输出层的轮次（{updates} 次更新，两个种子取平均）", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / f"exit_round_{updates}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def figure_gate_intervention():
    """Rewrite the message gate at chosen rounds of the released fixed model."""
    G = OUT / "gate_intervention"
    if not (G / "outputs_mixed_117__close1.npz").exists():
        return
    st = lambda w, r: np.load(G / f"states_{w}__{r}.npz")
    out = lambda w, r: np.load(G / f"outputs_{w}__{r}.npz")
    arms = [
        ("none", "不干预", GRAY, "D", "--"),
        ("open1", "第 4、7、10…轮不关门", BLUE, "o", "-"),
        ("open0", "对照：第 3、6、9…轮沿用上一轮", AQUA, "^", "-"),
        ("close5", "只在第 5 轮额外关门", ORANGE, "s", "-"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4))
    ax = axes[0, 0]
    for r, name, color, m, ls in arms:
        ax.plot(range(2, 13), gate(st("released", r)), color=color, marker=m, linestyle=ls, label=name)
    ax.set(xticks=range(2, 13), xlabel="轮次（第 1 轮不读消息）", ylabel="消息门平均开度")
    ax.set_title("发布的固定版：门开度", fontsize=11)
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax = axes[0, 1]
    for r, name, color, m, ls in arms:
        ax.plot(range(1, 13), loss(out("released", r)), color=color, marker=m, linestyle=ls, label=name)
    ax.set(xticks=range(1, 13), xlabel="循环轮数（在这一轮交给输出层）", ylabel="下一个 token 的平均损失")
    ax.set_title("发布的固定版：GSM8K 测试原文逐轮预测", fontsize=11)
    style(ax)
    ax = axes[1, 0]
    for r, name, color, m, ls in arms:
        ax.plot(range(1, 9), lag_profile(st("released", r)), color=color, marker=m, linestyle=ls, label=name)
    ax.set(xticks=range(1, 9), xlabel="往前看几轮（L）", ylabel="与 L 轮前状态的距离 / 当前状态长度")
    ax.set_title("发布的固定版：第 34–63 轮的状态离几轮前最近", fontsize=11)
    ax.set_ylim(bottom=0)
    style(ax)
    ax = axes[1, 1]
    for r, name, color, m, ls in [
        ("none", "不干预", GRAY, "D", "--"),
        ("close1", "第 4、7、10…轮按发布版的幅度关门", ORANGE, "s", "-"),
    ]:
        ax.plot(range(1, 13), loss(out("mixed_117", r)), color=color, marker=m, linestyle=ls, label=name)
    ax.set(xticks=range(1, 13), xlabel="循环轮数（在这一轮交给输出层）", ylabel="下一个 token 的平均损失")
    ax.set_title("混合续训后的固定版（种子 117）：逐轮预测", fontsize=11)
    style(ax)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(G / "gate_intervention.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def figure_hold():
    """From round 4 on, hold the message gate, the expert choice, or both at the previous round's value."""
    G = OUT / "gate_intervention"
    if not (G / "outputs_released__hold_all.npz").exists():
        return
    arms = [
        ("none", "不干预", GRAY, "D", "--"),
        ("open1", "只在第 4、7、10…轮不关门", BLUE, "o", "-"),
        ("hold_msg", "消息门每轮固定", ORANGE, "s", "-"),
        ("hold_route", "专家选择每轮固定", AQUA, "^", "-"),
        ("hold_all", "两个门和专家选择都每轮固定", "#f2a600", "v", "-"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for r, name, color, m, ls in arms:
        z = np.load(G / f"states_released__{r}.npz")
        axes[0].plot(range(1, 9), lag_profile(z), color=color, marker=m, linestyle=ls, label=name)
        o = np.load(G / f"outputs_released__{r}.npz")
        axes[1].plot(range(1, 13), loss(o), color=color, marker=m, linestyle=ls, label=name)
    axes[0].set(xticks=range(1, 9), xlabel="往前看几轮（L）", ylabel="与 L 轮前状态的距离 / 当前状态长度")
    axes[0].set_title("第 34–63 轮的状态离几轮前最近", fontsize=11)
    axes[0].set_ylim(bottom=0)
    axes[1].set(xticks=range(1, 13), xlabel="循环轮数（在这一轮交给输出层）", ylabel="下一个 token 的平均损失")
    axes[1].set_title("GSM8K 测试原文逐轮预测", fontsize=11)
    for ax in axes:
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=9)
    fig.suptitle("发布的固定版：从第 4 轮起把某个部件固定成上一轮的值", fontsize=12, y=1.08)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(G / "hold_parts.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def figure_layers():
    """Hold the message gate of one core layer at a time, from round 4 on."""
    import csv

    G = OUT / "gate_intervention"
    rows = {(r["weights"], r["intervention"]): r for r in csv.DictReader((G / "summary.csv").open())}
    layers = list(range(6, 18))
    if any(("released", f"hold_msg_L{l}") not in rows for l in layers):
        return
    get = lambda l: rows[("released", f"hold_msg_L{l}")]
    base = rows[("released", "none")]
    colors = [ORANGE if l == 12 else BLUE for l in layers]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))
    ax = axes[0]
    ax.bar(layers, [int(get(l)["closest3"]) for l in layers], color=colors, width=0.7)
    ax.axhline(int(base["closest3"]), color=GRAY, linestyle="--", linewidth=1.2)
    ax.text(17.45, int(base["closest3"]) + 0.6, "不干预", color="#666666", fontsize=8.5, ha="right")
    ax.set(xticks=layers, xlabel="只固定这一层的消息门（模型层号，从 0 计）", ylabel="三轮前最近的题数（共 32 题）", ylim=(0, 32))
    ax.set_title("后期状态是否仍三轮一圈", fontsize=11)
    ax = axes[1]
    gap = [100 * float(get(l)["late_gap"]) for l in layers]
    ax.bar(layers, gap, color=colors, width=0.7)
    ax.axhline(100 * float(base["late_gap"]), color=GRAY, linestyle="--", linewidth=1.2)
    ax.text(17.45, 100 * float(base["late_gap"]) + 0.6, "不干预", color="#666666", fontsize=8.5, ha="right")
    ax.set(xticks=layers, xlabel="只固定这一层的消息门（模型层号，从 0 计）", ylabel="最好与最差两组答对率之差（百分点）")
    ax.set_title("选择题按三轮分组的答对率起伏（第 34–63 轮）", fontsize=11)
    for a in axes:
        style(a)
    fig.suptitle("发布的固定版：从第 4 轮起逐层固定消息门", fontsize=12, y=1.03)
    fig.tight_layout()
    fig.savefig(G / "hold_by_layer.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    figure_layers()
    figure_hold()
    figure_gate_intervention()
    figure_rounds()
    for n in (96, 192):
        if all((FIX / f"outputs_{run_label(a, s, n)}.npz").exists() for a in ("two", "four", "three") for s in (117, 519)):
            figure_exit_round(n)
