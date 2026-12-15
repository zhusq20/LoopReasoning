"""Draw per-example gradient diagnostics from the saved Section 5 measurements."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
import numpy as np

from section5_gradient_gate_stats import OUT, gradient_variables, read_model, rho

INK = "#172e3b"
SUBTLE = "#4d6370"
BLUE = "#15758a"
ORANGE = "#b15820"
GRID = "#e3ebed"
EXAMPLES = (
    ("huginn-0125", "Huginn", (0.03, 0.1, 0.3, 1, 3, 10), (0.95, 1, 1.05, 1.10)),
    ("parcae-770m", "Parcae", (0.006, 0.02, 0.06, 0.2, 0.6), (0.99, 1, 1.01, 1.02)),
    ("ouro-2.6b", "Ouro 2.6B", (6, 8, 12, 18), (0.5, 1, 2, 5, 10)),
)


def angle(direction_gap):
    """Convert the saved 1 - cosine dissimilarity to an angle in degrees."""
    return np.rad2deg(np.arccos(np.clip(1 - direction_gap, -1, 1)))


def panel_axes(ax):
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#a4b8bd")
    ax.grid(axis="y", color=GRID, linewidth=0.85)
    ax.tick_params(length=0, pad=6)


def percentage(x, _):
    return f"{x:g}%"


def degrees(x, _):
    return f"{x:g}°"


def multiple(x, _):
    return f"{x:g}×"


def ticks(axis, positions, formatter):
    axis.set_major_locator(FixedLocator(positions))
    axis.set_major_formatter(FuncFormatter(formatter))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


def export(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


def plot_examples():
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.5), sharex="col")
    # Gradient norms need their own ranges to make small percentage changes readable.
    fig.subplots_adjust(
        left=0.12, right=0.97, top=0.73, bottom=0.19, wspace=0.37, hspace=0.49
    )
    fig.text(
        0.12,
        0.96,
        "隐状态多动一点，梯度会怎么变？",
        fontsize=23,
        weight="bold",
        color=INK,
        va="top",
    )
    fig.text(
        0.12,
        0.887,
        "GSM8K · 读到第一个中间计算结果之前 · 每个点是一道题",
        fontsize=12,
        color=SUBTLE,
        va="top",
    )
    question_ids = None
    for col, (model, name, x_ticks, norm_ticks) in enumerate(EXAMPLES):
        records = read_model(model)["data"]["gsm"]
        ids = [r["row"] for r in records if "tail" in r["gradients"]]
        assert len(ids) == 32 and (question_ids is None or ids == question_ids)
        question_ids = ids
        v = gradient_variables(records, "tail")
        first = records[0]["gradients"]["tail"]
        a, b = first["a"], first["b"]
        x = 100 * v["motion"][0]
        turns = angle(v["direction_gap"][0])
        ratios = np.exp(v["strength_ratio"][0])
        correlation = float(rho(v["motion"], v["direction_gap"]))

        top, bottom = axes[:, col]
        for ax in (top, bottom):
            panel_axes(ax)
            ax.set_xscale("log")
            ax.set_xlim(
                min(x.min(), x_ticks[0]) * 0.87, max(x.max(), x_ticks[-1]) * 1.15
            )
            ticks(ax.xaxis, x_ticks, percentage)
        top.text(
            0,
            1.21,
            name,
            transform=top.transAxes,
            fontsize=15,
            weight="bold",
            color=INK,
        )
        top.text(
            0,
            1.075,
            f"第 {a}→{b} 轮 · ρ {correlation:+.2f} · 中位 {np.median(turns):.2f}°",
            transform=top.transAxes,
            fontsize=10.5,
            color=SUBTLE,
        )
        top.set_yscale("log")
        top.set_ylim(0.026, 93)
        ticks(top.yaxis, (0.03, 0.1, 0.3, 1, 3, 10, 30), degrees)
        top.tick_params(axis="y", labelleft=True)
        top.scatter(
            x, turns, s=30, c=BLUE, alpha=0.82, edgecolors="white", linewidths=0.5
        )
        bottom.set_yscale("log")
        ticks(bottom.yaxis, norm_ticks, multiple)
        bottom.tick_params(axis="y", labelleft=True)
        lo, hi = min(ratios.min(), norm_ticks[0]), max(ratios.max(), norm_ticks[-1])
        pad = max(1.008, (hi / lo) ** 0.05)
        bottom.set_ylim(lo / pad, hi * pad)
        bottom.axhline(1, color="#8b9ca3", linewidth=1.1, linestyle=(0, (4, 3)))
        bottom.scatter(
            x, ratios, s=30, c=ORANGE, alpha=0.82, edgecolors="white", linewidths=0.5
        )
        norm_rho = float(rho(v["motion"], v["strength_ratio"]))
        bottom.text(
            0,
            1.075,
            f"ρ {norm_rho:+.2f}",
            transform=bottom.transAxes,
            fontsize=10.5,
            color=SUBTLE,
        )
    axes[0, 0].set_ylabel("梯度转角", fontsize=12, weight="bold", labelpad=13)
    axes[1, 0].set_ylabel("梯度长度倍数", fontsize=12, weight="bold", labelpad=10)
    fig.supxlabel("隐状态相对位移", fontsize=12, y=0.105, color=INK)
    fig.text(
        0.12,
        0.045,
        "各模型用同样的 32 道题。1× 表示前后轮梯度等长。坐标为对数刻度，梯度转角共用一个范围。",
        fontsize=10.5,
        color=SUBTLE,
    )
    export(fig, "gradient_examples")


def plot_inkling():
    fig, ax = plt.subplots(figsize=(8.7, 6.3))
    fig.subplots_adjust(left=0.12, right=0.94, top=0.70, bottom=0.16)
    fig.text(
        0.12,
        0.96,
        "固定版 Inkling 隔三轮的梯度更接近",
        fontsize=22,
        weight="bold",
        color=INK,
        va="top",
    )
    fig.text(
        0.12,
        0.887,
        "GSM8K · 每个点比较同一道题的两组转角 · 两组都以第 18 轮为终点",
        fontsize=11.5,
        color=SUBTLE,
        va="top",
    )
    panel_axes(ax)
    ax.fill_between([0, 115], [0, 115], [0, 0], color="#edf7f7", zorder=-1)
    ax.plot(
        [0, 115], [0, 115], color="#8599a0", lw=1.2, linestyle=(0, (4, 3)), zorder=1
    )
    ax.text(75, 10, "隔三轮更接近", fontsize=12, color=BLUE)
    ax.text(5, 104, "相邻两轮更接近", fontsize=12, color=SUBTLE)
    common_rows = None
    labels = []
    fig.text(0.59, 0.64, "中位梯度转角", fontsize=15, weight="bold")
    fig.text(0.59, 0.593, "相邻两轮 → 隔三轮", fontsize=11, color=SUBTLE)
    for name, model, color, marker, note_y in (
        ("固定版", "inkling-2-mini", BLUE, "o", 0.509),
        ("可变版", "tml-d24-varloop-research", ORANGE, "s", 0.343),
    ):
        records = read_model(model)["data"]["gsm"]
        selected = [row for row in records if "tail_lag3" in row["gradients"]]
        rows = [o["row"] for o in selected]
        assert len(rows) == 32 and (common_rows is None or rows == common_rows)
        common_rows = rows
        adjacent = angle(gradient_variables(selected, "tail")["direction_gap"][0])
        lag_three = angle(gradient_variables(selected, "tail_lag3")["direction_gap"][0])
        clearer = int(np.count_nonzero(lag_three < adjacent))
        fig.text(0.59, note_y, name, fontsize=11, color=color, weight="bold")
        fig.text(
            0.59,
            note_y - 0.063,
            f"{np.median(adjacent):.1f}° → {np.median(lag_three):.1f}°",
            fontsize=18,
            color=color,
            weight="bold",
        )
        ax.scatter(
            adjacent,
            lag_three,
            c=color,
            s=37,
            marker=marker,
            alpha=0.84,
            edgecolors="white",
            linewidths=0.65,
            zorder=3,
        )
        labels.append(
            Line2D(
                [],
                [],
                color=color,
                marker=marker,
                linestyle="none",
                markersize=7,
                label=f"{name} {clearer}/32 题隔三轮更接近",
            )
        )
    fig.legend(
        handles=labels,
        loc="lower left",
        bbox_to_anchor=(0.11, 0.73),
        ncol=2,
        frameon=False,
        fontsize=11.5,
        handletextpad=0.4,
        columnspacing=1.5,
    )
    ax.set(
        xlim=(0, 115),
        ylim=(0, 115),
        xlabel="相邻两轮的梯度转角（第 17→18 轮）",
        ylabel="隔三轮的梯度转角（第 15→18 轮）",
    )
    ax.set_aspect("equal", adjustable="box", anchor="W")
    for axis in (ax.xaxis, ax.yaxis):
        ticks(axis, (0, 20, 40, 60, 80, 100), degrees)
    fig.text(
        0.12,
        0.039,
        "虚线表示两组转角相同。点越靠近轴的 0° 刻度，对应的两个梯度方向越接近。",
        fontsize=10.5,
        color=SUBTLE,
    )
    export(fig, "inkling_gradient_phase")


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans SC", "DejaVu Sans"],
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": SUBTLE,
            "ytick.color": SUBTLE,
            "pdf.fonttype": 42,
        }
    )
    plot_examples()
    plot_inkling()
