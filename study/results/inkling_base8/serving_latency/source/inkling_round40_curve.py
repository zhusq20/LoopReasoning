"""Replay the trained fixed Inkling variants and extend the pass-40 chart to all 64 passes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results/inkling_schedule"
NAME = "inkling-2-mini"
SEEDS = (117, 519)
ANCHOR = 40
PASSES = 64


def measure(arm, weights_dir, work):
    import torch
    from inkling_jacobian import InklingModel
    from real_loop_paths import questions

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    work.mkdir(parents=True, exist_ok=True)
    items = questions(16)
    with torch.no_grad():
        model = InklingModel(NAME, validation_dir=work / arm)
        ids = model.tokenizer.encode(items[0][1], add_special_tokens=False).ids
        model.prepare(torch.tensor([ids], device="cuda"))
        params = dict(model.model.tm.named_parameters())
        for seed in SEEDS:
            label = f"{arm}_{seed}"
            checkpoint = torch.load(
                weights_dir / NAME / (label + ".pt"),
                map_location="cpu",
                weights_only=True,
            )
            for k, value in checkpoint.items():
                params[k].copy_(value)
            archive = json.loads((OUT / NAME / f"trajectory_{label}.json").read_text())
            columns = archive["columns"]
            assert archive["revision"] == model.revision
            values = []
            for num, (key, prompt, _) in enumerate(items, 1):
                setup_seed = 100 + int(key.split("-")[1]) + 16 * key.startswith("gsm")
                _, state, step, _ = model.setup(prompt, setup_seed)
                states = [state]
                for _ in range(1, PASSES):
                    states.append(step(states[-1]))
                anchor = states[ANCHOR - 1].double()
                norm = anchor.norm()
                endpoint = states[-1].double()
                first_distance = (endpoint - states[0].double()).norm()
                ref = archive["questions"][key]
                stats = (
                    torch.stack(
                        [
                            torch.stack(
                                [
                                    (x.double() - anchor).norm() / norm,
                                    (x.double() - endpoint).norm() / first_distance,
                                ]
                            )
                            for x in states
                        ]
                    )
                    .cpu()
                    .numpy()
                )
                # Verify the replay against all 64 archived endpoint measurements and the
                # eleven archived distances computable around pass 40 (five on each side).
                np.testing.assert_allclose(
                    stats[:, 1],
                    [r[columns.index("distance_to_64_over_first")] for r in ref],
                    atol=1e-12,
                    rtol=1e-10,
                )
                for k in range(ANCHOR - 5, ANCHOR + 6):
                    lag = abs(k - ANCHOR)
                    expected = (
                        ref[max(k, ANCHOR) - 1][columns.index(f"lag{lag}")]
                        / ref[ANCHOR - 1][columns.index("state_norm")]
                        if lag
                        else 0.0
                    )
                    np.testing.assert_allclose(
                        stats[k - 1, 0], expected, atol=1e-12, rtol=1e-10
                    )
                values.append(stats[:, 0])
                if num % 8 == 0:
                    print(label, num, "/", len(items), flush=True)
            assert len(values) == 32
            np.save(work / f"{label}.npy", np.median(values, axis=0) * 100)


def plot(work):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    curves = {
        f"{arm}_{seed}": np.load(work / f"{arm}_{seed}.npy")
        for arm in ("three", "mixed")
        for seed in SEEDS
    }
    for row in curves.values():
        assert (
            row.shape == (PASSES,) and row[ANCHOR - 1] == 0 and np.isfinite(row).all()
        )
    for arm in ("three", "mixed"):
        curves[f"{arm}_mean"] = np.mean([curves[f"{arm}_{s}"] for s in SEEDS], axis=0)
    with (OUT / "loop1_64_round40.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pass", *[k + "_percent_of_pass40_state_norm" for k in curves]])
        w.writerows([[i + 1, *[v[i] for v in curves.values()]] for i in range(PASSES)])
    mpl.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 12,
            "axes.unicode_minus": False,
        }
    )
    fig, ax = plt.subplots(figsize=(12.8, 5.85))
    fig.subplots_adjust(left=0.078, right=0.98, top=0.72, bottom=0.20)
    fig.text(
        0.075,
        0.92,
        "Inkling 继续训练后，第 1 至 64 轮的状态变化",
        fontsize=22,
        weight="bold",
        color="#162C3B",
    )
    fig.text(
        0.075,
        0.851,
        "同一个固定版模型接受两种训练。读完题目后，输入保持不变，每一轮都与各自的第 40 轮比较。",
        fontsize=13,
        color="#415463",
    )
    x = np.arange(1, PASSES + 1)
    for arm, color, marker, style, label in [
        ("three", "#156293", "o", "-", "训练时固定在第 3 轮预测下一个词"),
        ("mixed", "#B8511D", "s", "--", "训练时在第 1 至 5 轮中选一轮预测下一个词"),
    ]:
        ax.plot(
            x,
            curves[arm + "_mean"],
            color=color,
            marker=marker,
            ls=style,
            lw=1.7,
            ms=3.7,
            label=label,
        )
    ax.axvline(ANCHOR, ls=":", lw=1, color="#627483", zorder=0)
    ax.set_xlim(0.4, 64.6)
    ax.set_ylim(bottom=-2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DDE4E8", lw=0.8)
    for side in ("right", "top", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#B2C0C9")
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.tick_params(axis="x", which="minor", length=2, color="#C2CBD0")
    ax.tick_params(axis="both", which="major", length=0, pad=7, color="#415463")
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("循环轮次", labelpad=7)
    ax.set_ylabel("离自身第 40 轮的距离", labelpad=9)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.071, 0.82),
        ncol=2,
        frameon=False,
        borderaxespad=0,
    )
    fig.text(
        0.075,
        0.052,
        "距离用各自第 40 轮的状态长度作单位。每个点先取 32 道题的中位数，再取两次训练的平均。",
        fontsize=11,
        color="#4E616E",
    )
    fig.savefig(OUT / "loop1_64_round40.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("three", "mixed", "plot"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument(
        "--weights", type=Path, default=Path("/tmp/inkling_schedule_weights")
    )
    args = p.parse_args()
    if args.action == "plot":
        plot(args.work)
    else:
        measure(args.action, args.weights, args.work)
