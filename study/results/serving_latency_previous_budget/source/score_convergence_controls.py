"""Summarize matched pretraining runs, checkpoint interventions and fixed-prompt traces."""

import csv
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "convergence_controls"


def write(name, rows):
    with (OUT / name).open("w") as stream:
        csvout = csv.DictWriter(stream, fieldnames=rows[0])
        csvout.writeheader()
        csvout.writerows(rows)


def controls():
    runs, changes = [], []
    manifest = json.loads((OUT / "data.json").read_text())
    seeds = manifest["seeds"]
    grid = {}
    initial = {}
    slices = {"both": slice(None), "wiki": slice(0, 64), "math": slice(64, None)}
    for seed, domain, reinject, schedule in itertools.product(
        seeds, ("wiki", "math"), (0, 1), ("four", "two_six")
    ):
        r = json.loads(
            (OUT / f"{seed}_{domain}_{reinject}_{schedule}.json").read_text()
        )
        assert (r["seed"], r["corpus"], int(r["reinject"]), r["schedule"]) == (
            seed,
            domain,
            reinject,
            schedule,
        )
        key = (seed, reinject)
        assert r["observations"]["0"] == initial.setdefault(key, r["observations"]["0"])
        for t, obs in r["observations"].items():
            rounds = obs["rounds"]
            for test, sl in slices.items():
                late = np.array(obs["late_step"])[sl]
                assert len(late) == (128 if test == "both" else 64)
                each = np.array([rounds[str(k)]["step"] for k in range(29, 33)])[:, sl]
                np.testing.assert_allclose(late, each.mean(0), rtol=1e-6)
                tops = np.array([rounds[str(k)]["top"] for k in range(28, 33)])[:, sl]
                vals = {
                    "late_pct": 100 * late.mean(),
                    "net_pct": 100 * np.mean(obs["net_24_32"][sl]),
                    "step4_pct": 100 * np.mean(rounds["4"]["step"][sl]),
                    "sustained_5_pct": 100 * np.all(each < 0.05, axis=0).mean(),
                    "top_change_pct": 100 * (tops[1:] != tops[:-1]).mean(),
                    "nll4": np.mean(rounds["4"]["nll"][sl]),
                    "nll32": np.mean(rounds["32"]["nll"][sl]),
                }
                grid[seed, domain, reinject, schedule, t, test] = vals
                runs.append(
                    dict(
                        seed=seed,
                        corpus=domain,
                        reinject=reinject,
                        schedule=schedule,
                        train_step=t,
                        test=test,
                        **vals,
                    )
                )
    write("small_runs.csv", runs)
    for seed, sch, t, test in itertools.product(
        seeds, ("four", "two_six"), ("0", "128", "256"), slices
    ):
        for metric in ("late_pct", "net_pct", "step4_pct", "top_change_pct", "nll4"):
            a, b = (
                grid[seed, "math", i, sch, t, test][metric]
                - grid[seed, "wiki", i, sch, t, test][metric]
                for i in (0, 1)
            )
            changes.append(
                {
                    "seed": seed,
                    "schedule": sch,
                    "train_step": t,
                    "test": test,
                    "metric": metric,
                    "math_minus_wiki_input_once": a,
                    "math_minus_wiki_input_each_round": b,
                    "difference_of_effects": a - b,
                }
            )
    write("small_paired_effects.csv", changes)


def checkpoints():
    measurements = {}
    rows, contrasts = [], []
    conditions = (1.0, 0.9, 1.1, 0.5, 0.0)
    rng = np.random.default_rng(313)
    resamples = np.concatenate(
        [rng.integers(0, 16, (5000, 16)), rng.integers(16, 32, (5000, 16))], axis=1
    )
    checks = {}
    for stage in ("6144", "release"):
        records = json.loads((OUT / f"huginn_{stage}.json").read_text())
        assert len(records) == 32 * len(conditions)
        for scale in conditions:
            sub = sorted(
                (r for r in records if r["input_scale"] == scale),
                key=lambda r: (r["domain"], r["id"]),
            )
            design = [
                (r["domain"], r["id"], r["ids"], r["init_batch_sha256"]) for r in sub
            ]
            assert design == checks.setdefault("prompts_and_initial_states", design)
            assert len({(r["domain"], r["id"]) for r in sub}) == 32
            steps = np.array([r["step"] for r in sub])
            assert steps.shape == (32, 64) and np.isfinite(steps).all()
            reference = checks.setdefault(stage, steps[:, :8])
            np.testing.assert_array_equal(reference, steps[:, :8])
            top = np.array([r["top"]["32"] for r in sub])
            original_top = checks.setdefault((stage, "top"), top)
            late = 100 * steps[:, 28:32].mean(1)
            measurements[stage, scale] = (steps, late)
            over = steps[:, 1:] >= 0.05
            last_above = np.where(over, np.arange(2, 65), 1).max(1)
            start = last_above + 1
            for domain, sl in (
                ("both", slice(None)),
                ("arc", slice(16)),
                ("gsm8k", slice(16, None)),
            ):
                rows.append(
                    {
                        "stage": stage,
                        "from_9_input_scale": scale,
                        "domain": domain,
                        "n": len(late[sl]),
                        "late_median_pct": np.median(late[sl]),
                        "r64_median_pct": 100 * np.median(steps[sl, -1]),
                        "late_all_four_under_5": np.all(
                            steps[sl, 28:32] < 0.05, axis=1
                        ).sum(),
                        "settling5_by_64": (start[sl] <= 62).sum(),
                        "settling5_capped_mean": np.where(
                            start[sl] <= 62, start[sl], 64
                        ).mean(),
                        "changed_top_vs_native_at_32": (
                            top[sl] != original_top[sl]
                        ).sum(),
                    }
                )

    def contrast(label, difference):
        lo, hi = np.percentile(np.median(difference[resamples], axis=1), [2.5, 97.5])
        contrasts.append(
            {
                "contrast": label,
                "median_paired_pp": np.median(difference),
                "positive": int((difference > 0).sum()),
                "n": len(difference),
                "prompt_boot_lo": lo,
                "prompt_boot_hi": hi,
            }
        )

    contrast(
        "release minus 6144, native",
        measurements["release", 1][1] - measurements["6144", 1][1],
    )
    for scale in conditions[1:]:
        by_stage = {}
        for stage in ("6144", "release"):
            by_stage[stage] = measurements[stage, scale][1] - measurements[stage, 1][1]
            contrast(f"{stage}, input {scale} minus native", by_stage[stage])
        contrast(
            f"release minus 6144, input {scale} effect",
            by_stage["release"] - by_stage["6144"],
        )
    write("huginn_summary.csv", rows)
    write("huginn_paired_effects.csv", contrasts)
    return measurements


def figure(measurements):
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), constrained_layout=True)
    model_names = {
        "inkling-2-mini": "Inkling 固定版",
        "tml-d24-varloop-research": "Inkling 变轮版",
        "ouro-1.4b": "Ouro-1.4B",
        "ouro-2.6b": "Ouro-2.6B",
        "huginn-0125": "Huginn",
        "parcae-770m": "Parcae",
    }
    natural = []
    for name, label in model_names.items():
        data = []
        for path in sorted(
            (ROOT / "natural_profile" / name).glob("batch_*/replay.npz")
        ):
            with np.load(path) as f:
                ix = f["pos"] == 0
                data.extend(
                    zip(f["qid"][ix].tolist(), f["step"][ix], f["top"][ix], strict=True)
                )
        data.sort(key=lambda z: z[0])
        ids, values, tops = zip(*data, strict=True)
        assert len(set(ids)) == len(ids) == 48
        if name == "inkling-2-mini":
            reference = ids
        assert ids == reference
        values, tops = np.asarray(values), np.asarray(tops)
        assert values.shape == (48, 31) and tops.shape == (48, 32)
        for threshold in (0.01, 0.05, 0.1):
            entry = np.where(values >= threshold, np.arange(2, 33), 1).max(1) + 1
            hits = entry <= 30
            natural.append(
                {
                    "model": name,
                    "threshold_pct": threshold * 100,
                    "prompts": len(values),
                    "hit_n_3_updates": hits.sum(),
                    "entry_median_among_hits": np.median(entry[hits])
                    if hits.any()
                    else "",
                    "all_last4_below": (values[:, -4:] < threshold).all(1).sum(),
                    "late_pct": 100 * np.median(values[:, -4:]),
                    "top_change_n_last4": np.sum(tops[:, -4:] != tops[:, -5:-1]),
                    "top_change_total": 48 * 4,
                }
            )
        axes[0].plot(range(2, 33), np.median(values, axis=0) * 100, label=label)
    write("same_math_questions.csv", natural)
    axes[0].set_title("48 道数学题，刚读完题目\n回答首个位置的状态位移中位数")
    axes[0].legend(ncol=2, fontsize=7, frameon=False)
    for ax, stage, title in zip(
        axes[1:], ("6144", "release"), ("预训练第 6,144 步", "发布权重"), strict=True
    ):
        for scale, color in zip(
            (1.0, 0.9, 1.1, 0.5, 0.0),
            ("#141414", "#007d8e", "#588237", "#af502b", "#765082"),
        ):
            y = 100 * np.median(measurements[stage, scale][0], axis=0)
            ax.plot(range(2, 65), y[1:], color=color, label=f"{scale:.0%}", lw=1.7)
        ax.axvline(8.5, linestyle=":", color="#666", alpha=0.8)
        ax.set_title(f"Huginn {title}\n32 道原题，整段题文的状态位移中位数")
        ax.legend(
            ncol=3,
            fontsize=7,
            frameon=False,
            title="第 9 轮起的原文输入强度",
            title_fontsize=8,
        )
    for ax in axes:
        ax.axhline(5, color="#888", lw=0.8, linestyle="--")
        ax.set_yscale("log")
        ax.set_ylim(0.3, 200)
        ax.set_yticks(
            [0.5, 1, 5, 10, 50, 100], labels=["0.5", "1", "5", "10", "50", "100"]
        )
        ax.set_xlabel("已完成的循环轮数")
        ax.set_ylabel("相对上一轮的状态位移（%）")
    fig.savefig(OUT / "convergence.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    controls()
    figure(checkpoints())
