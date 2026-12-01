"""Plot endpoint clouds and the request-balanced trajectory for all 32 rounds."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from plot_mean_loop_states import point_labels, write_csv
from plot_natural_profile import DEPTH, DEST, NAMES

RESULT = DEST / "mean_trajectories" / "movement_pca"
START, END, INK = "#648cb0", "#d58852", "#154a50"


def read_result(root, name):
    with np.load(root / "coordinates" / (name + ".npz")) as saved:
        return {k: saved[k] for k in ("mean", "xy", "tokens", "variance_fraction")}


def scale(ax, points):
    low, high = points.min(axis=0), points.max(axis=0)
    cx, cy = (low + high) / 2
    radius = max(float((high - low).max()) * 0.55, 1e-12)
    ax.set(xlim=(cx - radius, cx + radius), ylim=(cy - radius, cy + radius), aspect="equal")
    ax.set_axisbelow(True)
    ax.grid(color="#dce5e7", lw=0.55, alpha=0.75)
    ax.tick_params(labelsize=8, length=2.7, colors="#3b4a51")
    ax.ticklabel_format(axis="both", style="plain", useOffset=False)
    ax.locator_params(axis="both", nbins=5)


def panel(ax, data, native, first=1, last=32, *, cloud=False, zoom=False, labels=()):
    mean = data["mean"]
    section = mean[first - 1 : last]
    if cloud:
        endpoints = data["xy"][:, (0, -1), :]
        for k, color, marker in [(0, START, "o"), (1, END, "x")]:
            style = {"edgecolors": color, "facecolors": "none"} if k == 0 else {"color": color}
            ax.scatter(
                *endpoints[:, k].T,
                marker=marker,
                s=8.5,
                linewidths=0.56,
                alpha=0.13,
                rasterized=True,
                zorder=1,
                **style,
            )
        limits = section if zoom else np.vstack([section, endpoints.reshape(-1, 2)])
    else:
        limits = section
    scale(ax, limits)
    for a, b, ls in [(first, min(last, native), "-"), (max(first, native), last, "--")]:
        if b > a:
            ax.plot(*mean[a - 1 : b].T, ls=ls, color=INK, lw=1.7, zorder=3)
    ax.scatter(*section.T, s=13, color=INK, zorder=4)
    if first <= native <= last:
        ax.scatter(
            *mean[native - 1],
            marker="s",
            s=92 if native == 32 else 41,
            facecolors="white",
            edgecolors=INK,
            linewidths=1.4,
            zorder=5,
        )
    if first == 1:
        ax.scatter(
            *mean[0],
            marker="o",
            s=48,
            facecolors="white",
            edgecolors=INK,
            linewidths=1.55,
            zorder=5,
        )
    if last == 32:
        ax.scatter(
            *mean[-1],
            marker="X",
            s=63,
            facecolors=INK,
            edgecolors="white",
            linewidths=0.55,
            zorder=6,
        )
    if labels:
        point_labels(ax, mean, labels)


def key(ax, zoom):
    ax.axis("off")
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            markerfacecolor="none",
            color=START,
            label="浅色空心圆　各 token 位置，第 1 轮",
        ),
        Line2D([], [], marker="x", ls="", color=END, label="浅色叉号　　 同一批位置，第 32 轮"),
        Line2D(
            [],
            [],
            marker="o",
            color=INK,
            markersize=4,
            lw=1.7,
            label="深色点　　　 每一轮的平均位置",
        ),
        Line2D(
            [],
            [],
            marker="s",
            color=INK,
            markerfacecolor="white",
            label="深色方框　　 实际生成所用的最后一轮",
        ),
        Line2D([], [], ls="--", color=INK, label="深色虚线　　 继续计算的轮次"),
    ]
    ax.legend(
        handles=handles,
        loc="center",
        frameon=False,
        fontsize=9.4,
        labelspacing=1.0,
        handlelength=2.4,
    )
    ax.text(
        0.5,
        0.12,
        "深色空心圆为起点，深色实心叉为终点。\n横轴、纵轴分别保留的轮间差异见轴名。\n"
        + (
            "本图放大深色轨迹，部分浅色点在视野之外。"
            if zoom
            else "角落小图放大平均轨迹，坐标方向相同。"
        ),
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9,
        color="#455b63",
    )


def axes_labels(ax, data):
    pc1, pc2 = data["variance_fraction"]
    ax.set_xlabel(f"PC1（{pc1:.1%}）", fontsize=9)
    ax.set_ylabel(f"PC2（{pc2:.1%}）", fontsize=9)


def inset_if_needed(ax, data, native):
    # Show a magnification only in an empty corner, preserving every endpoint in the main view.
    mean = data["mean"]
    span = np.ptp(ax.get_xlim())
    if np.ptp(mean, axis=0).max() / span >= 0.20:
        return
    path = np.linspace(mean[:-1], mean[1:], 24).reshape(-1, 2)
    points = np.vstack([data["xy"][:, (0, -1)].reshape(-1, 2), path])
    sites = (points - [ax.get_xlim()[0], ax.get_ylim()[0]]) / span
    size = 0.35
    for x, y in [(0.625, 0.62), (0.025, 0.62), (0.625, 0.03), (0.025, 0.03)]:
        overlaps = np.all(
            (sites >= [x - 0.012, y - 0.012]) & (sites <= [x + size + 0.012, y + size + 0.035]),
            axis=1,
        )
        if overlaps.any():
            continue
        inset = ax.inset_axes((x, y, size, size))
        inset.set_in_layout(False)
        panel(inset, data, native)
        inset.set(xticks=[], yticks=[])
        for spine in inset.spines.values():
            spine.set_visible(True)
            spine.set_color("#9db1b2")
            spine.set_linewidth(0.6)
        for line in inset.lines:
            line.set_linewidth(1.1)
        for markers in inset.collections:
            markers.set_sizes(markers.get_sizes() * 0.4)
        inset.set_title("平均轨迹放大", fontsize=7, pad=1.3, color=INK)
        return


def overview(data, root, zoom):
    fig, axs = plt.subplots(2, 4, figsize=(16.2, 8.5), layout="constrained")
    for ax, (name, result) in zip(axs.flat, data.items()):
        count = int(result["tokens"].sum())
        panel(
            ax,
            result,
            DEPTH[name],
            cloud=True,
            zoom=zoom,
            labels=[1, 8, 16, 24, 32] if zoom else [],
        )
        ax.set_title(
            f"{NAMES[name]}  ·  {count:,} 个 token  ·  生成用 {DEPTH[name]} 轮", fontsize=11
        )
        axes_labels(ax, result)
        if not zoom:
            inset_if_needed(ax, result, DEPTH[name])
    key(axs.flat[-1], zoom)
    title = (
        "放大平均轨迹，看模型每一轮走到哪里"
        if zoom
        else "每个 token 从哪里出发、最后到哪里？七个模型的 32 轮平均轨迹"
    )
    fig.suptitle(
        title
        + "\n浅色点只画第 1 和第 32 轮，深色线逐点连接 32 轮。先平均每条回答内的 token，再给 48 条回答相同权重。",
        fontsize=15,
    )
    fig.savefig(root / ("trajectory_zoom.png" if zoom else "trajectory.png"), dpi=180)
    plt.close(fig)


def detail(name, result, pdf):
    fig = plt.figure(figsize=(14.2, 8.2), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1.45, 1, 1])
    ax = fig.add_subplot(grid[:, 0])
    panel(ax, result, DEPTH[name], cloud=True)
    axes_labels(ax, result)
    ax.set_title(f"全部 {int(result['tokens'].sum()):,} 个 token 的起点与终点", fontsize=12)
    for cell, (a, b) in zip(
        [(0, 1), (0, 2), (1, 1), (1, 2)], [(1, 8), (8, 16), (16, 24), (24, 32)]
    ):
        ax = fig.add_subplot(grid[cell])
        panel(ax, result, DEPTH[name], a, b, labels=list(range(a, b + 1)))
        ax.set_title(f"平均位置，第 {a}–{b} 轮", fontsize=11)
    fig.suptitle(
        f"{NAMES[name]}  |  起点、终点和每一轮的平均位置\n"
        f"浅色圆与叉为各位置的第 1、32 轮。深色实线到生成所用的第 {DEPTH[name]} 轮。右侧沿用相同坐标方向，逐段放大。",
        fontsize=15,
    )
    pdf.savefig(fig, dpi=160)
    plt.close(fig)


def main(root, model):
    if model:
        with PdfPages(root / (model + ".pdf")) as pdf:
            detail(model, read_result(root, model), pdf)
        return
    data = {name: read_result(root, name) for name in NAMES}
    for zoom in (False, True):
        overview(data, root, zoom)
    rows = []
    with PdfPages(root / "all_rounds.pdf") as pdf:
        for name, result in data.items():
            detail(name, result, pdf)
            for r, (x, y) in enumerate(result["mean"], 1):
                rows.append(
                    {
                        "模型": NAMES[name],
                        "轮号": r,
                        "实际生成轮数": DEPTH[name],
                        "回答数": len(result["tokens"]),
                        "生成token数": sum(result["tokens"]),
                        "按回答等权的平均位置_PC1": x,
                        "按回答等权的平均位置_PC2": y,
                        "PC1保留的轮间方差比例": result["variance_fraction"][0],
                        "PC2保留的轮间方差比例": result["variance_fraction"][1],
                    }
                )
    write_csv(root / "mean_by_round.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=RESULT)
    parser.add_argument("--model", choices=NAMES)
    args = parser.parse_args()
    main(args.root, args.model)
