"""Audit the seven-checkpoint continuous-serving factorial and draw its paired figure."""

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from tokenizers import Tokenizer

from kv_rounds import score
from score_serving_budget import correct, ratio, rate, read, save_csv
from plot_infra_cost import paired_bounds

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "results/serving_budget"
OUT = RAW / "continuous"
BUDGETS = (10, 14, 18, 24, 32, 40, 48, 56, 72)
# Corpus labels in donor_selection.csv and deployed pass counts.
MODELS = {
    "ouro-1.4b": ("Ouro-1.4B", 4),
    "ouro-2.6b": ("Ouro-2.6B", 4),
    "dory1.0-4b-bf16": ("Dory-4B", 2),
    "huginn-0125": ("Huginn", 32),
    "parcae-770m": ("Parcae-770M", 8),
    "inkling-2-mini": ("Inkling fixed", 3),
    "tml-d24-varloop-research": ("Inkling variable", 5),
}
STYLES = {
    "full": ("Baseline", "#294f78", "o", "-"),
    "spec": ("Spec decoding", "#bd5b16", "^", "--"),
    "shared": ("KV sharing", "#00776b", "s", ":"),
    "joint": ("Both", "#813f82", "D", "-."),
}


def summarize(weights):
    held = read(ROOT / "results/batch_kv/confirmation_ids.json")
    donors = list(
        csv.DictReader(
            (ROOT / "results/kv_rounds/donor_selection.csv").read_text().splitlines()
        )
    )
    fresh = set(held) - set(read(ROOT / "results/kv_rounds/protocol.json")["ids"])
    assert len(fresh) == 57
    pool = read(ROOT / "results/terminal_kv/gsm128/protocol.json")
    tune = random.Random(61200).sample(pool["inherited"] + pool["additional"], 48)
    assert set(tune).isdisjoint(held)
    dataset = (ROOT / "data/gsm8k_test.jsonl").read_bytes()
    assert (
        hashlib.sha256(dataset).hexdigest()
        == read(RAW / "environment.json")["dataset_sha256"]
    )
    gold = [
        json.loads(s)["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        for s in dataset.splitlines()
    ]
    measures, trials, pairs = [], [], []
    for model, (label, depth) in MODELS.items():
        (selected,) = [
            r for r in donors if (r["model"], int(r["depth"])) == (label, depth)
        ]
        donor = min(map(int, selected["highest_observed_donors"].split(",")))
        tk = Tokenizer.from_file(str(weights / model / "tokenizer.json"))
        for budget in BUDGETS:
            directory = RAW / model / f"{budget}GiB"
            if (directory / "expanded-grid").is_dir():
                directory = directory / "expanded-grid"
            by_arm, devices, orders = {}, set(), {}
            for arm in STYLES:
                info = dict(
                    model=model,
                    budget_GiB=budget,
                    arm=arm,
                    depth=depth,
                    shared_pass=donor if arm in ("shared", "joint") else "",
                    draft_pass=(depth + 1) // 2 if arm in ("spec", "joint") else "",
                )
                failure = directory / "load-oom.json"
                probe = read(
                    failure if failure.exists() else directory / f"probe-{arm}.json"
                )
                assert (probe["model"], probe["budget_gib"]) == (model, budget)
                if failure.exists():
                    assert not probe["feasible"]
                else:
                    assert (probe["arm"], probe["batch"]) == (arm, 1)
                devices.add(probe["gpu"])
                status = (
                    "measured"
                    if probe["feasible"]
                    else probe.get("reason", "peak exceeds budget")
                )
                candidates = []
                if probe["feasible"]:
                    for f in directory.glob(f"tune-{arm}-*.json"):
                        r = read(f)
                        assert r["order"] == tune and (
                            r["arm"],
                            r["model"],
                            r["budget_gib"],
                        ) == (arm, model, budget)
                        devices.add(r["gpu"])
                        if r["feasible"]:
                            assert r["peak_bytes"] <= budget * (1 << 30)
                            candidates.append(r)
                    if not candidates:
                        last = read(directory / f"tune-{arm}-1.json")
                        assert not last["feasible"]
                        status = "one-slot tuning queue exceeds budget"
                stats = dict(
                    batch="",
                    peak_GiB="",
                    output_tokens_s="",
                    min_tokens_s="",
                    max_tokens_s="",
                    correct_64="",
                    correct_repeats="",
                    correct_fresh_57="",
                    correct_per_min="",
                    accuracy_pct="",
                    acceptance="",
                    gpu=probe["gpu"],
                )
                if status == "measured":
                    best = max(candidates, key=ratio)
                    runs = []
                    for repeat in range(3):
                        r = read(directory / f"held-{repeat}-{arm}.json")
                        assert r["feasible"] and r["peak_bytes"] <= budget * (1 << 30)
                        assert (r["model"], r["budget_gib"], r["arm"], r["batch"]) == (
                            model,
                            budget,
                            arm,
                            best["batch"],
                        )
                        assert r["order"] == random.Random(61201 + repeat).sample(
                            held, len(held)
                        )
                        assert orders.setdefault(repeat, r["order"]) == r["order"]
                        assert (
                            sorted(a["item"] for a in r["finished"]) == sorted(held)
                            and r["requests"] == 64
                        )
                        assert (
                            sum(len(a["tokens"]) for a in r["finished"]) == r["tokens"]
                        )
                        for a in r["finished"]:
                            assert 1 <= len(a["tokens"]) <= 128
                            assert a["reason"] in ("limit", "eos", "boundary")
                            if a["reason"] == "limit":
                                assert len(a["tokens"]) == 128
                            answer = score(
                                tk.decode(a["tokens"], skip_special_tokens=False),
                                a["reason"],
                            )
                            assert a["answer"] == answer and a["correct"] == (
                                answer == gold[a["item"]]
                            )
                        assert len(correct(r)) == r["correct"]
                        assert r["proposed"] == (
                            r["tokens"] - 64 if info["draft_pass"] else 0
                        )
                        assert 0 <= r["accepted"] <= r["proposed"]
                        devices.add(r["gpu"])
                        runs.append(r)
                        trials.append(
                            dict(
                                **info,
                                repeat=repeat,
                                gpu=r["gpu"],
                                batch=r["batch"],
                                peak_GiB=r["peak_bytes"] / (1 << 30),
                                tokens=r["tokens"],
                                seconds=r["seconds"],
                                output_tokens_s=ratio(r),
                                correct_64=r["correct"],
                                accepted=r["accepted"],
                                proposed=r["proposed"],
                            )
                        )
                    by_arm[arm] = runs
                    proposed = sum(r["proposed"] for r in runs)
                    stats.update(
                        batch=best["batch"],
                        peak_GiB=max(r["peak_bytes"] for r in runs) / (1 << 30),
                        output_tokens_s=rate(runs),
                        min_tokens_s=min(map(ratio, runs)),
                        max_tokens_s=max(map(ratio, runs)),
                        correct_64=runs[0]["correct"],
                        correct_repeats="/".join(str(r["correct"]) for r in runs),
                        correct_fresh_57=len(correct(runs[0]) & fresh),
                        correct_per_min=60
                        * sum(r["correct"] for r in runs)
                        / sum(r["seconds"] for r in runs),
                        accuracy_pct=100 * runs[0]["correct"] / 64,
                        acceptance=sum(r["accepted"] for r in runs) / proposed
                        if proposed
                        else "",
                    )
                measures.append(dict(**info, status=status, **stats))
            assert len(devices) == 1, (model, budget, devices)
            for a, b in (
                ("full", "shared"),
                ("spec", "joint"),
                ("full", "spec"),
                ("shared", "joint"),
                ("full", "joint"),
            ):
                if a not in by_arm or b not in by_arm:
                    continue
                ref, new = (correct(by_arm[k][0]) for k in (a, b))
                wins, losses = len(new - ref), len(ref - new)
                lo, hi = paired_bounds(wins, losses, 64)
                pairs.append(
                    dict(
                        model=model,
                        budget_GiB=budget,
                        reference=a,
                        treatment=b,
                        throughput_ratio=rate(by_arm[b]) / rate(by_arm[a]),
                        wrong_to_right=wins,
                        right_to_wrong=losses,
                        accuracy_delta_pp=100 * (wins - losses) / 64,
                        lo95_pp=lo,
                        hi95_pp=hi,
                    )
                )
    return measures, trials, pairs


def mean_accuracies(trials):
    by_cell = defaultdict(list)
    for trial in trials:
        by_cell[trial["model"], trial["budget_GiB"], trial["arm"]].append(
            trial["correct_64"]
        )
    averages = []
    for model in MODELS:
        common = [
            b
            for b in BUDGETS
            if all(len(by_cell[model, b, arm]) == 3 for arm in STYLES)
        ]
        if not common:
            raise ValueError(f"No common feasible budgets for {model}")
        for arm in STYLES:
            mean_correct = fmean(fmean(by_cell[model, b, arm]) for b in common)
            averages.append(
                dict(
                    model=model,
                    arm=arm,
                    budgets_GiB="/".join(map(str, common)),
                    n_budgets=len(common),
                    question_count=64,
                    orders_per_budget=3,
                    mean_accuracy_pct=100 * mean_correct / 64,
                )
            )
    return averages


def plot(rows, averages, out):
    accuracy = {(r["model"], r["arm"]): r["mean_accuracy_pct"] for r in averages}
    with plt.rc_context(
        {
            "font.size": 8,
            "axes.labelsize": 8.5,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    ):
        fig, axes = plt.subplots(
            7, 2, figsize=(6.76, 7.8), gridspec_kw={"width_ratios": [1.86, 1]}
        )
        fig.subplots_adjust(
            top=0.876, bottom=0.06, left=0.124, right=0.995, hspace=0.20, wspace=0.14
        )
        for i, (model, (label, depth)) in enumerate(MODELS.items()):
            ax, table = axes[i]
            entries = {
                (r["arm"], r["budget_GiB"]): r for r in rows if r["model"] == model
            }
            ax.set_xlim(min(BUDGETS) - 2, max(BUDGETS) + 2)
            ax.set_xticks(BUDGETS, labels=BUDGETS)
            ax.grid(axis="y", color="#d9dfe4", lw=0.55)
            ax.set_axisbelow(True)
            ax.spines[["left", "bottom"]].set_color("#83919b")
            ax.tick_params(length=2, pad=2)
            ax.set_ylabel(label + "\n(token/s)", fontweight="normal")
            ax.yaxis.set_major_locator(
                MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10], integer=True)
            )
            for j, (arm, (name, color, mark, style)) in enumerate(STYLES.items()):
                series = [entries[arm, b] for b in BUDGETS]
                y = np.array([r["output_tokens_s"] or np.nan for r in series], float)
                lo = np.array([r["min_tokens_s"] or np.nan for r in series], float)
                hi = np.array([r["max_tokens_s"] or np.nan for r in series], float)
                ax.errorbar(
                    BUDGETS,
                    y,
                    yerr=np.maximum(0, [y - lo, hi - y]),
                    color=color,
                    ls=style,
                    lw=1.25,
                    marker=mark,
                    ms=4.8 - j * 0.34,
                    mfc="white",
                    mew=1.0,
                    elinewidth=0.7,
                    capsize=1.7,
                )
                table.text(
                    j,
                    0.5,
                    f"{accuracy[model, arm]:.1f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9.2,
                )
            # Feasibility symbols occupy a fixed strip at the top of the panel,
            # independent of the numerical throughput scale.
            for b in BUDGETS:
                failed = {
                    arm for arm in STYLES if entries[arm, b]["status"] != "measured"
                }
                if failed:
                    if failed == set(STYLES):
                        marker = "x"
                        assert all(
                            entries[arm, b]["status"]
                            == "allocator OOM loading checkpoint"
                            for arm in failed
                        )
                    elif failed == {"full", "spec"}:
                        marker = "+"
                    else:
                        raise ValueError(
                            f"Unlabelled feasibility pattern: {model}, {b}, {failed}"
                        )
                    ax.plot(
                        b,
                        0.93,
                        marker=marker,
                        ls="none",
                        ms=4.8,
                        mew=1.1,
                        color="#59616a",
                        transform=ax.get_xaxis_transform(),
                    )
            ax.set_ylim(bottom=0)
            table.set(xlim=(-0.5, len(STYLES) - 0.5), ylim=(0, 1))
            table.set_yticks([])
            table.set_xticks(range(len(STYLES)), labels=["Base", "Spec", "KV", "Both"])
            table.xaxis.tick_top()
            table.tick_params(length=0, pad=2, labeltop=(i == 0))
            table.spines[:].set_visible(False)
            for col in (0, 2):
                table.axvspan(col - 0.5, col + 0.5, color="#f1f4f5", zorder=-1)
            if i == 0:
                table.xaxis.set_label_position("top")
                table.set_xlabel("Mean accuracy (%)", labelpad=4)
                for tick, (_, color, _, _) in zip(
                    table.get_xticklabels(), STYLES.values(), strict=True
                ):
                    tick.set_color(color)
            ax.tick_params(labelbottom=(i == len(MODELS) - 1))
            if i == len(MODELS) - 1:
                ax.set_xlabel("Single-GPU memory budget (GiB)")
        keys = [
            Line2D(
                [], [], color=c, ls=ls, marker=m, mfc="white", lw=1.35, ms=4.7, label=n
            )
            for n, c, m, ls in STYLES.values()
        ]
        fig.legend(
            handles=keys,
            loc="upper center",
            bbox_to_anchor=(0.52, 0.995),
            ncol=4,
            frameon=False,
            columnspacing=1.6,
        )
        oom = [
            Line2D([], [], ls="none", marker=mark, color="#59616a", ms=5, label=label)
            for mark, label in (
                ("x", "Load OOM (all four)"),
                ("+", "Full KV OOM (base and spec)"),
            )
        ]
        fig.legend(
            handles=oom,
            loc="upper center",
            bbox_to_anchor=(0.52, 0.956),
            ncol=2,
            frameon=False,
            columnspacing=1.7,
            handlelength=1.1,
            fontsize=7.8,
        )
        for ext in ("pdf", "png"):
            fig.savefig(out / f"throughput_accuracy.{ext}", dpi=225)
        plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "weights",
        type=Path,
        help="Directory containing the seven matching checkpoint tokenizers",
    )
    args = parser.parse_args()
    measures, trials, pairs = summarize(args.weights)
    OUT.mkdir(exist_ok=True)
    save_csv(OUT, "throughput_accuracy.csv", measures)
    save_csv(OUT, "trials.csv", trials)
    save_csv(OUT, "paired.csv", pairs)
    averages = mean_accuracies(trials)
    save_csv(OUT, "mean_accuracy.csv", averages)
    plot(measures, averages, OUT)
