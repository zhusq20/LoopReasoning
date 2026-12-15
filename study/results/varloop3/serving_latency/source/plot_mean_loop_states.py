"""Plot every transition of the request-balanced mean hidden state of seven models."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from plot_natural_profile import DEPTH, DEST, NAMES

TEAL = "#08776f"
ORANGE = "#b35e24"
PURPLE = "#7862a5"
INK = "#20323b"
LOOPS = np.arange(1, 33)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def model_result(path):
    with np.load(path) as f:
        means, counts = f["mean"], f["tokens"]
        assert means.shape[:2] == (48, 32) and len(np.unique(f["qid"])) == 48
        archive_steps = f["token_absolute"].mean(0)
        n = int(counts.sum())
        assert int(f["matching_predictions"]) == int(f["checked_predictions"]) == n * 32
        checks = int(f["checked_vectors"])
    primary = means.mean(0)
    pooled = np.average(means, weights=counts, axis=0)
    center = primary.mean(0)
    states = primary - center
    _, s, vectors = np.linalg.svd(states, full_matrices=False)
    axes = vectors[:2].T
    xy = states @ axes
    for dim in range(2):
        # Fix otherwise arbitrary signs using the endpoint direction and largest excursion.
        direction = xy[-1, dim] - xy[0, dim] if dim == 0 else xy[np.abs(xy[:, dim]).argmax(), dim]
        if direction < 0:
            axes[:, dim] *= -1
            xy[:, dim] *= -1
    alt = (pooled - center) @ axes
    updates = np.diff(primary, axis=0)
    steps = np.linalg.norm(updates, axis=1)
    update_difference = np.linalg.norm(np.diff(pooled, axis=0) - updates, axis=1)
    net_fraction = steps / archive_steps
    assert net_fraction.max() < 1.00001
    return {
        "n": n,
        "counts": counts,
        "xy": xy,
        "alt": alt,
        "pc": s[:2] ** 2 / np.sum(s**2),
        "step": steps,
        "rel": steps / np.linalg.norm(primary[:-1], axis=1),
        "fraction": net_fraction,
        "alt_gap": np.linalg.norm(pooled - primary, axis=1) / np.linalg.norm(primary, axis=1),
        "update_difference": update_difference,
        "checks": checks,
    }


def frame(ax, xy):
    lo, hi = xy.min(0), xy.max(0)
    half = max(float((hi - lo).max()) * 0.66, 1e-10)
    cx, cy = (lo + hi) / 2
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#dfe5e7", alpha=0.65, lw=0.55)
    ax.tick_params(labelsize=7, length=2.5)
    ax.set_axisbelow(True)


def point_labels(ax, xy, rounds):
    # Place labels in axes fractions and retain a leader to the unmodified data coordinate.
    lo = np.array([ax.get_xlim()[0], ax.get_ylim()[0]])
    span = np.array([np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim())])
    sites = (xy - lo) / span
    used = []
    angles = np.deg2rad([50, 130, -45, -130, 90, -90, 0, 180, 25, 155, -20, -155])
    for r in rounds:
        site = sites[r - 1]
        mask = np.linalg.norm(sites - site, axis=1) > 1e-8
        choices = []
        for radius in (0.055, 0.081, 0.115, 0.16, 0.21):
            for angle in angles:
                at = site + radius * np.array([np.cos(angle), np.sin(angle)])
                if np.any(at < 0.03) or np.any(at > 0.97):
                    continue
                cost = radius
                if used:
                    sep = np.min(np.linalg.norm((np.asarray(used) - at) * [1.0, 1.15], axis=1))
                    cost += 15 * max(0.10 - sep, 0)
                if mask.any():
                    near = np.min(np.linalg.norm(sites[mask] - at, axis=1))
                    cost += 6 * max(0.048 - near, 0)
                choices.append((cost, at))
        at = min(choices, key=lambda c: c[0])[1] if choices else np.clip(site, 0.04, 0.96)
        used.append(at)
        ax.annotate(
            str(r),
            xy[r - 1],
            at,
            textcoords=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7,
            color=INK,
            arrowprops={"arrowstyle": "-", "color": "#87969b", "lw": 0.45, "shrinkB": 2},
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.2},
            zorder=5,
        )


def trace(ax, x, first, last, native, labels, compare=False):
    coords = x["xy"]
    start = first - 1
    end = last
    subset = coords[start:end]
    frame(ax, np.vstack([subset, x["alt"][start:end]]) if compare else subset)
    if compare:
        ax.plot(*x["alt"][start:end].T, c=PURPLE, ls=":", lw=2, zorder=1)
    for r in range(first, last):
        u, v = coords[r - 1 : r + 1]
        color = TEAL if r + 1 <= native else ORANGE
        style = "-" if r + 1 <= native else "--"
        ax.plot([u[0], v[0]], [u[1], v[1]], color=color, lw=1.3, ls=style, zorder=2)
        if np.linalg.norm(v - u) > 0.085 * np.ptp(ax.get_xlim()):
            a, b = u + 0.43 * (v - u), u + 0.59 * (v - u)
            ax.add_patch(
                FancyArrowPatch(
                    a,
                    b,
                    arrowstyle="-|>",
                    color=color,
                    lw=0.6,
                    mutation_scale=8,
                    shrinkA=0,
                    shrinkB=0,
                    zorder=3,
                )
            )
    rr = LOOPS[start:end]
    ax.scatter(*subset.T, s=12, c=np.where(rr <= native, TEAL, ORANGE), zorder=3)
    for r, marker, size in ((1, "o", 40), (native, "s", 48), (32, "X", 43)):
        if first <= r <= last:
            ax.scatter(
                *coords[r - 1],
                s=size,
                marker=marker,
                facecolor="white" if marker != "X" else INK,
                edgecolor=INK,
                lw=1.15,
                zorder=4,
            )
    point_labels(ax, coords, labels)


def legend(ax, comparison=False):
    items = [
        Line2D([], [], c=TEAL, lw=2, label="实际生成使用的轮次"),
        Line2D([], [], c=ORANGE, lw=2, ls="--", label="额外观察的轮次"),
        Line2D([], [], c=INK, ls="none", marker="o", mfc="white", label="第 1 轮"),
        Line2D([], [], c=INK, ls="none", marker="s", mfc="white", label="实际生成的最后一轮"),
        Line2D([], [], c=INK, ls="none", marker="X", label="第 32 轮"),
    ]
    if comparison:
        items.append(Line2D([], [], c=PURPLE, lw=2, ls=":", label="把所有生成的 token 直接平均"))
    ax.axis("off")
    ax.legend(handles=items, loc="center", frameon=False, fontsize=10)
    ax.text(
        0.5,
        0.12,
        "PC1、PC2 为本模型的两条投影轴。\n轴名后的百分比是该轴保留的轮间差异。\n所有点均由原回答逐轮重算。",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9,
        color=INK,
        linespacing=1.6,
    )


def overview(out, models, mode):
    fig, axs = plt.subplots(2, 4, figsize=(15.2, 8.2), layout="constrained")
    compare = mode == "weighting"
    for ax, (name, x) in zip(axs.flat, models.items()):
        native = DEPTH[name]
        last = native if mode == "native" else 32
        labels = list(range(1, last + 1)) if last <= 8 else sorted({1, native, 8, 16, 24, 32})
        trace(ax, x, 1, last, native, labels, compare)
        ax.set_title(f"{NAMES[name]}  ·  生成用 {native} 轮", fontsize=12)
        ax.set_xlabel(f"PC1（{x['pc'][0]:.1%}）", fontsize=9)
        ax.set_ylabel(f"PC2（{x['pc'][1]:.1%}）", fontsize=9)
    legend(axs.flat[-1], compare)
    title = {
        "all": "七个模型的平均隐藏状态，从第 1 轮到第 32 轮",
        "native": "模型实际用来写回答的各轮，平均状态怎样移动？",
        "weighting": "给每道题相同权重，与给每个生成的 token 相同权重，轨迹相差多少？",
    }[mode]
    subtitle = (
        "每个点是一轮。先在一条回答内平均所有生成 token 位置的状态，再对 48 道题等权平均。"
        if not compare
        else "同一模型的两条线使用相同坐标。紫色点线按回答长度加权，可能与主线重合。"
    )
    fig.suptitle(title + "\n" + subtitle, fontsize=15, color=INK)
    fig.savefig(out / ("mean_" + mode + ".png"), dpi=180)
    plt.close(fig)


def windows_page(pdf, name, x, model_dir):
    native = DEPTH[name]
    fig = plt.figure(figsize=(13.2, 8), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.4, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    trace(ax, x, 1, 32, native, sorted({1, 8, 16, 24, 32, native}))
    ax.set_title("全部 32 轮")
    ax.set_xlabel(f"PC1（{x['pc'][0]:.1%}）")
    ax.set_ylabel(f"PC2（{x['pc'][1]:.1%}）")
    for slot, (a, b) in zip(
        [(0, 1), (0, 2), (1, 1), (1, 2)], [(1, 8), (8, 16), (16, 24), (24, 32)]
    ):
        ax = fig.add_subplot(gs[slot])
        trace(ax, x, a, b, native, list(range(a, b + 1)))
        ax.set_title(f"第 {a}–{b} 轮", fontsize=11)
    fig.suptitle(
        f"{NAMES[name]}   |   48 条自然回答的平均状态\n绿色实线到生成所用的第 {native} 轮，橙色虚线为额外观察。右侧四格分别放大，坐标方向相同。",
        fontsize=15,
    )
    pdf.savefig(fig)
    fig.savefig(model_dir / (name + ".png"), dpi=165)
    plt.close(fig)


def arrows_page(pdf, name, x):
    native = DEPTH[name]
    fig, axs = plt.subplots(4, 8, figsize=(15, 8.8), layout="constrained")
    for i, ax in enumerate(axs.flat[:-1]):
        d = x["xy"][i + 1] - x["xy"][i]
        # A local magnification for direction. Numbers below each tile use the full vector.
        direction = d / max(float(np.linalg.norm(d)), 1e-15)
        u, v = -0.34 * direction, 0.34 * direction
        col = TEAL if i + 2 <= native else ORANGE
        ax.set(xlim=(-0.52, 0.52), ylim=(-0.52, 0.52), aspect="equal", xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.axhline(0, c="#e3e7e9", lw=0.6)
        ax.axvline(0, c="#e3e7e9", lw=0.6)
        ax.scatter(*u, s=26, facecolor="white", edgecolor=col, lw=1.2, zorder=3)
        ax.add_patch(
            FancyArrowPatch(
                u, v, arrowstyle="-|>", mutation_scale=13, lw=1.8, color=col, shrinkA=2, shrinkB=0
            )
        )
        ax.set_title(f"{i + 1} → {i + 2}", fontsize=11)
        ax.set_xlabel(f"{x['rel'][i] * 100:.3g}%", fontsize=10, color=INK)
    ax = axs.flat[-1]
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        "每格下方为\n完整向量的\n相对位移",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )
    fig.suptitle(
        f"{NAMES[name]}   |   连续 31 次状态转移\n小格单独放大投影中的箭头以看清方向。距离请读百分比，分母为前一轮平均向量的长度。",
        fontsize=15,
    )
    pdf.savefig(fig)
    plt.close(fig)


def main(out):
    models = {n: model_result(out / "requests" / (n + ".npz")) for n in NAMES}
    model_dir = out / "models"
    model_dir.mkdir(exist_ok=True)
    per_loop, checks = [], []
    for name, x in models.items():
        n = x["counts"]
        n0 = DEPTH[name]
        checks.append(
            {
                "模型": NAMES[name],
                "回答数": len(n),
                "生成token数": x["n"],
                "最短回答token数": int(n.min()),
                "最长回答token数": int(n.max()),
                "实际生成轮数": n0,
                "PC1解释方差": x["pc"][0],
                "PC2解释方差": x["pc"][1],
                "两种平均的最大相对距离": float(max(x["alt_gap"])),
                "最大距离轮数": int(x["alt_gap"].argmax() + 1) if x["alt_gap"].any() else "",
                "生成轮数内两种平均的更新差异总长除以主轨迹总长": x["update_difference"][
                    : n0 - 1
                ].sum()
                / x["step"][: n0 - 1].sum(),
                "全部轮次两种平均的更新差异总长除以主轨迹总长": x["update_difference"].sum()
                / x["step"].sum(),
                "核对完整状态数": x["checks"],
                "核对预测数": x["n"] * 32,
            }
        )
        for i in range(32):
            per_loop.append(
                {
                    "模型": NAMES[name],
                    "轮数": i + 1,
                    "轮次用途": "生成范围" if i < n0 else "额外观察",
                    "回答数": len(n),
                    "生成token数": x["n"],
                    "按回答平均_PC1": x["xy"][i, 0],
                    "按回答平均_PC2": x["xy"][i, 1],
                    "按token平均_PC1": x["alt"][i, 0],
                    "按token平均_PC2": x["alt"][i, 1],
                    "两种平均向量的相对距离": x["alt_gap"][i],
                    "从上轮的完整空间位移": x["step"][i - 1] if i else "",
                    "从上轮的相对位移": x["rel"][i - 1] if i else "",
                    "平均向量位移除以各位置位移的等题加权均值": x["fraction"][i - 1] if i else "",
                }
            )
    write_csv(out / "loop_coordinates.csv", per_loop)
    write_csv(out / "coverage.csv", checks)
    for mode in ("all", "native", "weighting"):
        overview(out, models, mode)
    with PdfPages(out / "all_transitions.pdf") as pdf:
        for name, x in models.items():
            windows_page(pdf, name, x, model_dir)
            arrows_page(pdf, name, x)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEST / "mean_trajectories")
    main(p.parse_args().out)
