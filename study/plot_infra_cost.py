"""Verify paired inputs, summarize accuracy and GPU costs, and render paper figures."""

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent / "results/loop_infra"
BLUE = "#295f83"
GREEN = "#008169"
RED = "#a64936"


def paired_bounds(improved, harmed, n):
    # Two 97.5% two-sided Clopper-Pearson intervals imply >=95% simultaneous coverage.
    def cp(x):
        lo = beta.ppf(0.0125, x, n - x + 1) if x else 0.0
        hi = beta.ppf(0.9875, x + 1, n - x) if x < n else 1.0
        return lo, hi

    plus, minus = cp(improved), cp(harmed)
    return 100 * (plus[0] - minus[1]), 100 * (plus[1] - minus[0])


def comparison(data, base, mode, group, n):
    a = data[data["mode"] == base].set_index("item").sort_index()
    b = data[data["mode"] == mode].set_index("item").sort_index()
    assert a.index.is_unique and a.index.equals(b.index) and len(a) == n, group
    assert (a.prompt_sha256 == b.prompt_sha256).all()
    if "gold" in a:
        assert a.gold.equals(b.gold)
    assert a.correct.isin([False, True]).all() and b.correct.isin([False, True]).all()
    assert (a.time > 0).all() and (b.time > 0).all()
    av = a.correct.to_numpy(dtype=int)
    bv = b.correct.to_numpy(dtype=int)
    delta = bv - av
    fix = int((delta == 1).sum())
    harm = int((delta == -1).sum())
    lower, upper = paired_bounds(fix, harm, n)
    t = a.time.to_numpy()
    u = b.time.to_numpy()
    idx = np.random.default_rng(1202).integers(0, n, (5000, n))
    ts = np.quantile(t[idx].sum(axis=1) / u[idx].sum(axis=1), [0.025, 0.975])
    metrics = dict(
        group=group,
        base=base,
        mode=mode,
        n=n,
        base_correct=av.sum(),
        correct=bv.sum(),
        fix=fix,
        harm=harm,
        delta_pp=100 * delta.mean(),
        lo_pp=lower,
        hi_pp=upper,
        base_seconds_per_correct=t.sum() / av.sum(),
        seconds_per_correct=u.sum() / bv.sum(),
        base_seconds=t.mean(),
        seconds=u.mean(),
        speed=t.sum() / u.sum(),
        speed_lo=ts[0],
        speed_hi=ts[1],
        identical=(
            (a.output_sha256 == b.output_sha256).sum() if "output_sha256" in a else None
        ),
        base_capped=a.capped.sum() if "capped" in a else None,
        capped=b.capped.sum() if "capped" in b else None,
    )
    if "decode_s" in a:
        a_dec = a.decode_s.to_numpy()
        b_dec = b.decode_s.to_numpy()
        lo, hi = np.quantile(a_dec[idx].sum(1) / b_dec[idx].sum(1), [0.025, 0.975])
        metrics.update(
            base_decode_s=a_dec.mean(),
            decode_s=b_dec.mean(),
            decode_speed=a_dec.sum() / b_dec.sum(),
            decode_lo=lo,
            decode_hi=hi,
        )
    if "loop_steps" in a:
        depth = 32 if group.startswith("huginn") else 4
        assert np.array_equal(a.loop_steps, (a.output_tokens - 1) * depth)
        metrics.update(
            loop_steps=b.loop_steps.sum(),
            decode_tokens=(b.output_tokens - 1).sum(),
            gamma=(b.output_tokens - 1).sum() * depth / b.loop_steps.sum(),
            first_accepted=b.first_accepted.sum(),
            second_accepted=b.second_accepted.sum(),
            written_drafts=b.first_proposals.sum() + b.second_proposals.sum(),
        )
    if "kv_decode_capacity_bytes" in b:
        for prefix, arm in [("base_", a), ("", b)]:
            metrics[prefix + "output_tokens"] = arm.out_tokens.sum()
            metrics[prefix + "decode_tokens_per_second"] = (
                arm.out_tokens - 1
            ).sum() / arm.decode_s.sum()
            metrics[prefix + "mean_prompt_kv_mib"] = arm.kv_prompt_bytes.mean() / 2**20
            metrics[prefix + "mean_generated_kv_mib"] = (
                arm.kv_decode_capacity_bytes.mean() / 2**20
            )
        metrics.update(accepted=b.accepted.sum(), proposed=b.proposed.sum())
    return metrics


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"{name}.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def axes_style(axes):
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)


def joint_figure(pilot, holdout):
    modes = ["full", "shared", "joint", "full", "joint"]
    counts = [128, 128, 128, 512, 512]
    groups = pd.DataFrame(
        [
            sample.loc[sample["mode"] == mode].mean(numeric_only=True)
            for sample, mode in zip([pilot] * 3 + [holdout] * 2, modes)
        ]
    )
    names = [
        "Pilot · full KV",
        "Pilot · shared KV",
        "Pilot · shared + draft",
        "Holdout · full KV",
        "Holdout · shared + draft",
    ]
    colors = [BLUE, "#489688", GREEN, BLUE, GREEN]
    y = np.array([0, 1, 2, 3.5, 4.5])
    fig, axs = plt.subplots(
        1, 3, figsize=(10.3, 3.1), sharey=True, layout="constrained"
    )
    axes_style(axs)
    axs[0].set_yticks(y, names)
    axs[0].invert_yaxis()
    for ax in axs:
        ax.axhline(2.75, color="#bbc4c9", lw=0.7)
    for ax, vals, labels, title, xlabel, right in [
        (
            axs[0],
            100 * groups.correct,
            [f"{round(v * n)}/{n}" for v, n in zip(groups.correct, counts)],
            "Answer accuracy",
            "GSM8K questions correct (%)",
            106,
        ),
        (
            axs[1],
            groups.time,
            [f"{v:.2f} s" for v in groups.time],
            "Time to finish the answer",
            "Seconds per question",
            groups.time.max() * 1.32,
        ),
    ]:
        bars = ax.barh(y, vals, color=colors, height=0.58)
        ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
        ax.set(title=title, xlabel=xlabel, xlim=(0, right))
    ax = axs[2]
    prefix = groups.kv_prompt_bytes / 2**20
    generated = groups.kv_decode_capacity_bytes / 2**20
    left = ax.barh(y, prefix, color="#cad3d8", height=0.58, label="Input")
    right = ax.barh(
        y, generated, left=prefix, height=0.58, color=BLUE, label="Generated"
    )
    for bars, vals, color in [(left, prefix, "#203541"), (right, generated, "white")]:
        ax.bar_label(
            bars,
            labels=[f"{v:.0f}" for v in vals],
            label_type="center",
            color=color,
            fontsize=8,
        )
    ax.set_xlabel("Allocated KV capacity (MiB)")
    ax.set_title("Cache for input and generation")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    save(fig, "joint_quality_cost")


def spec_figure(rows):
    x = rows.set_index("group")
    labels = ["Ouro-1.4B / GSM8K short (128)", "Ouro-1.4B / GSM8K short (384)"]
    groups = ["short-pilot", "short-confirm"]
    for model, label in [
        ("ouro-1.4b", "Ouro-1.4B"),
        ("ouro-2.6b", "Ouro-2.6B"),
        ("huginn-3.5b", "Huginn-3.5B"),
    ]:
        for dataset, dlabel in [("gsm8k", "GSM8K"), ("math500", "MATH-500")]:
            groups.append(model + "/" + dataset)
            labels.append(f"{label} / {dlabel} ({300 if dataset == 'gsm8k' else 500})")
    selected = x.loc[groups]
    y = np.arange(len(groups))
    fig, axs = plt.subplots(
        1, 2, figsize=(8.5, 3.65), sharey=True, layout="constrained"
    )
    axes_style(axs)
    for ax, c, low, hi, ref, title, label in [
        (
            axs[0],
            "decode_speed",
            "decode_lo",
            "decode_hi",
            1,
            "Decode speedup",
            "AR decode time / LoopSpec decode time",
        ),
        (
            axs[1],
            "delta_pp",
            "lo_pp",
            "hi_pp",
            0,
            "Change in answer accuracy",
            "LoopSpec minus AR (percentage points)",
        ),
    ]:
        pts = selected[c].to_numpy()
        ax.errorbar(
            pts,
            y,
            xerr=[pts - selected[low].to_numpy(), selected[hi].to_numpy() - pts],
            fmt="o",
            color=BLUE,
            capsize=2,
        )
        ax.axvline(ref, color="#666", lw=1)
        ax.axhline(1.5, color="#bbb", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel(label)
    axs[1].axvline(-2, color=RED, ls=":", lw=1.2, label="−2 pp margin")
    axs[1].legend(
        loc="upper center", bbox_to_anchor=(0.52, -0.2), fontsize=8, frameon=False
    )
    axs[0].set_yticks(y, labels)
    axs[0].invert_yaxis()
    save(fig, "loopspec_speed_quality")


def flash_figure(arc, profile):
    fig, axs = plt.subplots(1, 3, figsize=(9.2, 2.65), layout="constrained")
    modes = ["hf_dense", "flashloop"]
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.16)
        ax.set_axisbelow(True)
    x = np.arange(3)
    for mode, label, color in zip(modes, ["Dense HF SDPA", "FlashLoop"], [BLUE, GREEN]):
        sub = profile[profile["mode"] == mode].groupby("prompt_tokens")
        for ax, metric, unit, title, scale in [
            (axs[0], "kv_bytes", "Cache storage (MiB)", "Physical KV", 2**20),
            (axs[1], "total_s", "GPU seconds / request", "16-token generation", 1),
        ]:
            v = sub[metric].mean().to_numpy() / scale
            lo = sub[metric].min().to_numpy() / scale
            hi = sub[metric].max().to_numpy() / scale
            ax.plot(x, v, "o-", color=color, label=label)
            ax.fill_between(x, lo, hi, color=color, alpha=0.12)
            ax.set_xticks(x, ["256", "1,024", "4,096"])
            ax.set_xlabel("Input tokens")
            ax.set_ylabel(unit)
            ax.set_title(title)
    axs[0].set_ylim(0, profile.kv_bytes.max() / 2**20 * 1.10)
    axs[1].set_ylim(0, profile.total_s.max() * 1.10)
    axs[0].legend(frameon=False, fontsize=8)
    vals = arc.groupby("mode").correct.sum().loc[modes].to_numpy()
    b = axs[2].bar(
        ["Dense", "FlashLoop"], 100 * vals / 512, color=[BLUE, GREEN], width=0.56
    )
    axs[2].bar_label(b, labels=[f"{n}/512" for n in vals], padding=3)
    axs[2].set_ylim(0, 100)
    axs[2].set_ylabel("Correct answers (%)")
    axs[2].set_title("ARC-Challenge")
    save(fig, "flashloop_memory_latency")


def main():
    out = []

    def load(parts):
        return pd.concat(
            [pd.read_csv(p, keep_default_na=False) for p in sorted(ROOT.glob(parts))],
            ignore_index=True,
        )

    arc = load("arc[0-9].csv")
    arc["time"] = arc.total_s
    arc["correct"] = arc.gold == arc.pred
    out.append(comparison(arc, "hf_dense", "flashloop", "ARC", 512))
    profiles = load("profile.csv")
    assert (
        profiles.groupby(["prompt_tokens", "mode"]).size().eq(4).all()
        and len(profiles) == 24
    )
    assert (
        profiles.groupby(["prompt_tokens", "repeat"])
        .prompt_sha256.nunique()
        .eq(1)
        .all()
    )
    flash_figure(arc, profiles)

    def load_joint(parts):
        d = load(parts)
        d["correct"] = pd.to_numeric(d.answer, errors="coerce") == pd.to_numeric(d.gold)
        d["capped"] = d.reason == "limit"
        d["time"] = d.prefill_s + d.decode_s
        pair = d[d["mode"] == "joint"]
        assert (pair.out_tokens - 1 == pair.proposed).all()
        assert (pair.accepted <= pair.proposed).all()
        return d

    d = load_joint("joint[0-9].csv")
    holdout = load_joint("holdout[0-9].csv")
    inputs = ROOT.parent.parent / "data/gsm8k_test.jsonl"
    pilot_ids = json.loads((ROOT.parent / "kv_rounds/protocol.json").read_text())["ids"]
    available = [
        i for i in range(len(inputs.read_text().splitlines())) if i not in pilot_ids
    ]
    assert set(d.item) == set(pilot_ids)
    assert set(holdout.item) == set(random.Random(1202).sample(available, 512))
    out += [comparison(d, "full", m, "joint/" + m, 128) for m in ("shared", "joint")]
    out.append(comparison(d, "shared", "joint", "joint/verifier", 128))
    out.append(comparison(holdout, "full", "joint", "joint/holdout", 512))
    joint_figure(d, holdout)
    shorts = []
    for label, part, n in [
        ("pilot", "short[0-9].csv", 128),
        ("confirm", "confirm.csv", 384),
    ]:
        v = load(part)
        shorts.append(set(v.item))
        v["time"] = v.prefill_s + v.decode_s
        v["output_sha256"] = v.tokens
        out.append(comparison(v, "ar", "loopspec-dual", "short-" + label, n))
    assert not shorts[0].intersection(shorts[1])
    archive = load("archive.csv")
    archive["time"] = archive.prefill_s + archive.decode_s
    for (model, ds), g in archive.groupby(["model", "dataset"]):
        out.append(
            comparison(
                g,
                "ar",
                "loopspec-dual",
                model + "/" + ds,
                300 if ds == "gsm8k" else 500,
            )
        )
    summary = pd.DataFrame(out)
    summary.to_csv(ROOT / "comparisons.csv", index=False, float_format="%.8g")
    spec_figure(summary)


if __name__ == "__main__":
    main()
