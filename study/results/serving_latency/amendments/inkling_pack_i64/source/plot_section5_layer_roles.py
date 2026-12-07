"""Section 5 figures from held-out paragraph, entity and answer readouts."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from early_late_result_plots import INK, MUTED, TEAL, RUST, export, paper_style, rule

SUMMARY = Path(__file__).resolve().parent / "results/early_late_loop/summary"
OUT = SUMMARY / "layer_roles"
TARGETS = {
    "evidence1": "第一条证据段",
    "evidence2": "第二条证据段",
    "intermediate": "中间实体",
    "answer": "最终答案",
}
CMAP = LinearSegmentedColormap.from_list(
    "evidence",
    ["#e7edf1", "#f8f6e8", "#c1dec4", "#6cb8a3", "#298b88", "#145f70", "#16374f"],
)
SCALE = Normalize(15, 90)
ROUND_TICKS = [0, 1, 2, 3, 4, 5, 6, 7]
SEGMENTS = [f"{9 + 12 * i}–{20 + 12 * i}" for i in ROUND_TICKS]


def title(fig, heading, method):
    fig.text(0.05, 0.958, heading, fontsize=22, weight="bold", va="top")
    fig.text(0.05, 0.897, method, fontsize=10.6, color=MUTED, va="top")
    rule(fig, 0.857, 0.05, 0.96)


def color_key(fig):
    ax = fig.add_axes([0.722, 0.044, 0.228, 0.012])
    bar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=SCALE, cmap=CMAP),
        cax=ax,
        orientation="horizontal",
        ticks=[15, 25, 50, 75, 90],
        extend="both",
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, pad=1)
    bar.ax.set_title("四选一正确率（%） · 随机选择为 25%", fontsize=9, pad=4)


def image(ax, values):
    ax.imshow(values, norm=SCALE, cmap=CMAP, aspect="auto", interpolation="nearest")
    ax.tick_params(labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)


def read_data(dataset):
    d = pd.read_csv(SUMMARY / dataset / "model_readout_curves.csv")
    subset = np.where(d.target.str.startswith("evidence"), "eligible", "both")
    return d[(d.condition == "trained_normal") & (d["subset"] == subset)]


def curve(data, model, target):
    z = data[(data.model == model) & (data.target == target)].sort_values("depth")
    np.testing.assert_array_equal(z.depth, np.arange(1, len(z) + 1))
    assert z.n.nunique() == 1
    return 100 * z.accuracy.to_numpy(), int(z.n.iloc[0])


def matrix_grid(fig, bounds, ncols, nrows, wspace=0.12):
    left, bottom, right, top = bounds
    return fig.add_gridspec(
        nrows,
        ncols,
        left=left,
        bottom=bottom,
        right=right,
        top=top,
        hspace=0.34,
        wspace=wspace,
    )


def layer_map(dataset, data):
    fig = plt.figure(figsize=(12.2, 8.6))
    title(
        fig,
        "证据与答案，在哪些层可以读出？",
        f"{dataset}  ·  模型读完四段材料和问题，尚未写答案。每格取该层题末状态，用留出题检验能否选中对应内容。",
    )
    grid = matrix_grid(fig, (0.17, 0.39, 0.96, 0.752), 4, 2)
    for c, (target, label) in enumerate(TARGETS.items()):
        for r, model in enumerate(("middle", "d112")):
            vals, n = curve(data, model, target)
            assert len(vals) == 112
            ax = fig.add_subplot(grid[r, c])
            blocks = vals[8:104].reshape(8, 12)
            image(ax, blocks)
            if c == 0:
                for b in (0, 7):
                    for group, pct in enumerate(blocks[b].reshape(3, 4).mean(1)):
                        ax.text(
                            1.5 + 4 * group,
                            b,
                            f"{pct:.1f}",
                            ha="center",
                            va="center",
                            fontsize=8,
                            weight="bold",
                            color="white" if pct > 59 else INK,
                        )
            for boundary in (3.5, 7.5):
                ax.axvline(boundary, lw=1, color="white", alpha=0.85)
            ax.set_xticks([1.5, 5.5, 9.5], ["1–4", "5–8", "9–12"] if r else [])
            ax.set_yticks(
                ROUND_TICKS,
                ([str(i + 1) for i in ROUND_TICKS] if r == 0 else SEGMENTS)
                if c == 0
                else [],
            )
            ax.tick_params(axis="y", labelsize=7.8)
            if r == 0:
                ax.set_title(
                    f"{label}\n{n:,} 题", fontsize=11.5, pad=8, linespacing=1.35
                )
    fig.text(0.05, 0.690, "IFM middle", color=TEAL, weight="bold", fontsize=12)
    fig.text(0.05, 0.643, "同一组 12 层\n重复 8 轮", fontsize=9.5, color=MUTED)
    fig.text(0.05, 0.465, "IFM D112", color=RUST, weight="bold", fontsize=12)
    fig.text(0.05, 0.415, "112 个独立层\n左标为实际层号", fontsize=9.5, color=MUTED)
    fig.text(
        0.56,
        0.347,
        "白线分隔组内的前、中、后各四层；第一列面板的数字标出各四层的平均正确率（%）",
        ha="center",
        fontsize=10,
    )
    rule(fig, 0.32, 0.05, 0.96)
    fig.text(0.05, 0.279, "沿完整深度追踪", fontsize=13, weight="bold")
    fig.text(0.05, 0.187, "第一条证据段\n四选一正确率（%）", fontsize=10, color=MUTED)
    ax = fig.add_axes([0.252, 0.131, 0.70, 0.126])
    x = np.arange(1, 113)
    ax.axvspan(0.5, 8.5, color="#f3ede5")
    ax.axvspan(104.5, 112.5, color="#f3ede5")
    for pos in 8.5 + 12 * np.arange(9):
        ax.axvline(pos, lw=0.6, color="#cdd9da", zorder=0)
    for m, color, label in [("middle", TEAL, "IFM middle"), ("d112", RUST, "IFM D112")]:
        ax.plot(x, curve(data, m, "evidence1")[0], color=color, lw=2.0, label=label)
    ax.set(
        ylim=(15, 95),
        xlim=(0.5, 112.5),
        yticks=[25, 50, 75],
        xticks=[1, 8, 32, 56, 80, 104, 112],
        xlabel="累计执行层号",
    )
    ax.tick_params(labelsize=8, pad=1.5)
    ax.grid(axis="y", alpha=0.16)
    ax.legend(
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.50, 0.96),
        frameon=False,
        fontsize=9,
        handlelength=2,
    )
    fig.text(
        0.05,
        0.056,
        "下图两端浅色区对应循环模型的 8 个前置层和 8 个输出前层。",
        fontsize=9,
        color=MUTED,
    )
    color_key(fig)
    export(fig, OUT, f"{dataset}_layer_map")


def transfer_map(dataset, scores):
    d = scores[
        (scores.dataset == dataset)
        & (scores.condition == "normal")
        & (scores.evidence == 1)
    ].copy()
    d["accuracy"] = 100 * d.correct / d.n
    fig = plt.figure(figsize=(11.6, 7.9))
    n = int(d.n.iloc[0])
    title(
        fig,
        "换一轮，同一个读出器还能认出证据吗？",
        f"{dataset}  ·  {n:,} 道留出题。读出器在行标所示轮或层段训练，在列标所示轮或层段辨认第一条证据。",
    )
    grid = matrix_grid(fig, (0.195, 0.177, 0.95, 0.755), 3, 2, 0.20)
    for r, model in enumerate(("middle", "d112")):
        for c, (offset, label) in enumerate(
            zip((2, 6, 10), ("入口侧", "中部", "出口侧"))
        ):
            ax = fig.add_subplot(grid[r, c])
            sel = d[(d.model == model) & (d.offset == offset)]
            vals = sel.pivot(
                index="source", columns="dest", values="accuracy"
            ).to_numpy()
            assert vals.shape == (8, 8)
            image(ax, vals)
            ax.set_yticks(
                ROUND_TICKS, [str(i + 1) for i in ROUND_TICKS] if c == 0 else []
            )
            ax.set_xticks(ROUND_TICKS, [str(i + 1) for i in ROUND_TICKS] if r else [])
            if not r:
                ax.set_title(f"{label}  ·  组内第 {offset} 层", fontsize=12, pad=9)
            for i in ROUND_TICKS:
                ax.add_patch(
                    Rectangle(
                        (i - 0.49, i - 0.49),
                        0.98,
                        0.98,
                        fill=False,
                        edgecolor="white",
                        lw=1.05,
                    )
                )
            for i, j in ((0, 0), (0, 7), (7, 7)):
                ax.text(
                    j,
                    i,
                    f"{vals[i, j]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    weight="bold",
                    color="white" if vals[i, j] > 57 else INK,
                )
    fig.text(0.05, 0.645, "IFM middle", color=TEAL, weight="bold", fontsize=13)
    fig.text(
        0.05, 0.585, "各轮使用同一组权重\n纵轴为训练轮次", fontsize=9.5, color=MUTED
    )
    fig.text(0.05, 0.305, "IFM D112", color=RUST, weight="bold", fontsize=13)
    fig.text(0.05, 0.232, "各段使用独立权重\n纵轴为训练层段", fontsize=9.5, color=MUTED)
    fig.text(0.565, 0.113, "横轴为测试轮次或对应层段（1–8）", ha="center", fontsize=10)
    fig.text(
        0.05,
        0.061,
        "白框为原层读出。右上角为首轮读出器在末轮的正确率。",
        fontsize=9,
        color=MUTED,
    )
    color_key(fig)
    export(fig, OUT, f"{dataset}_transfer")


def released_atlas(dataset, data):
    attention = pd.read_csv(SUMMARY / dataset / "model_attention.csv")
    models = (
        "ouro-1.4b",
        "ouro-2.6b",
        "huginn-0125",
        "parcae-770m",
        "dory1.0-4b-bf16",
        "inkling-2-mini",
        "tml-d24-varloop-research",
    )
    with PdfPages(OUT / f"{dataset}_released_models.pdf") as pdf:
        for model in models:
            meta = attention[(attention.model == model) & (attention.stage == "loop")]
            if meta.empty:
                raise ValueError(f"Missing loop metadata for {model}")
            fig = plt.figure(figsize=(12, 5.6))
            title(
                fig,
                model,
                f"{dataset}  ·  模型在题末尚未写答案。每行是一轮，每列是共享层在整套权重中的实际编号。",
            )
            grid = matrix_grid(fig, (0.07, 0.23, 0.96, 0.71), 4, 1, 0.17)
            for c, (target, name) in enumerate(TARGETS.items()):
                vals, n = curve(data, model, target)
                arr = meta.assign(score=vals[meta.executed_layer.to_numpy() - 1]).pivot(
                    index="round_or_segment", columns="physical_layer", values="score"
                )
                ax = fig.add_subplot(grid[0, c])
                image(ax, arr.values)
                assert np.isfinite(arr.values).all()
                for axis, values, max_ticks in [
                    (ax.xaxis, arr.columns, 5),
                    (ax.yaxis, arr.index, 8),
                ]:
                    ticks = np.unique(
                        np.linspace(0, len(values) - 1, min(max_ticks, len(values)))
                        .round()
                        .astype(int)
                    )
                    axis.set_ticks(ticks, [str(int(values[t])) for t in ticks])
                ax.set_title(f"{name} · {n:,} 题", fontsize=11)
                if c == 0:
                    ax.set_ylabel("轮次")
            fig.text(0.5, 0.14, "共享物理层编号（从 1 计）", ha="center")
            color_key(fig)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with paper_style():
        for dataset in ("2Wiki", "MuSiQue"):
            data = read_data(dataset)
            layer_map(dataset, data)
            released_atlas(dataset, data)
            transfer_map(dataset, pd.read_csv(OUT / "transfer.csv"))
