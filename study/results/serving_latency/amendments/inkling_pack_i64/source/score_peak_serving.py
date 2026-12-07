"""Audit saturated streams and plot calibrated peak throughput with live concurrency."""

import csv
import json
import random
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from score_recurrent_serving import BUDGETS, MODELS, STYLES
from score_serving_budget import rate, ratio, save_csv
from kv_rounds import score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/serving_budget/peak_backlog"
HELD = ROOT / "results/batch_kv/confirmation_ids.json"
SEEDS = (61201, 61202)


def read(path):
    return json.loads(path.read_text())


def audit_window(row, order, confirm):
    assert row["order"] == order
    b = row["batch"]
    start, end = row["start_slots"], row["end_slots"]
    assert len(start) == len(end) == b
    for slots, arrival in ((start, row["first_arrival"]), (end, row["next_arrival"])):
        assert len({s for s, _ in slots}) == b
        assert all(0 <= s < arrival and 1 <= length < 128 for s, length in slots)
    completed = row["completions"]
    assert (
        row["requests"] == len(completed) == row["next_arrival"] - row["first_arrival"]
    )
    assert row["requests"] >= (16 if confirm else 8)
    assert row["ticks"] >= (128 if confirm else 64)
    assert row["seconds"] > 0 and row["tokens"] > 0
    assert all(order[r["serial"] % len(order)] == r["item"] for r in completed)
    arrivals = set(range(row["first_arrival"], row["next_arrival"]))
    assert {s for s, _ in start} | arrivals == {s for s, _ in end} | {
        r["serial"] for r in completed
    }
    assert row["tokens"] == (
        sum(r["length"] for r in completed)
        + sum(n for _, n in end)
        - sum(n for _, n in start)
    )
    assert row["proposed"] == (
        row["tokens"] - row["requests"] if row["arm"] in ("spec", "joint") else 0
    )
    assert 0 <= row["accepted"] <= row["proposed"]


def summarize(out, weights=None):
    held = read(HELD)
    pool = read(ROOT / "results/terminal_kv/gsm128/protocol.json")
    tune = random.Random(61200).sample(pool["inherited"] + pool["additional"], 48)
    assert set(tune).isdisjoint(held)
    gold = [
        json.loads(line)["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        for line in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    summary, trials, search_rows = [], [], []
    for model in MODELS:
        tokenizer = None
        if weights:
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(str(weights / model / "tokenizer.json"))
        for budget in BUDGETS:
            d = out / model / f"{budget}GiB"
            load = d / "load-oom.json"
            devices = set()
            for arm in STYLES:
                keys = dict(model=model, budget_GiB=budget, arm=arm)
                result = read(load if load.is_file() else d / f"result-{arm}.json")
                assert result["model"] == model and result["budget_gib"] == budget
                devices.add(result["gpu"])
                if load.is_file():
                    assert (
                        not result["feasible"]
                        and result["reason"] == "allocator OOM loading checkpoint"
                    )
                    status = "load OOM"
                else:
                    assert result["arm"] == arm
                    status = result["status"]
                point = dict(
                    **keys,
                    status=status,
                    concurrency="",
                    search_tokens_s="",
                    output_tokens_s="",
                    min_tokens_s="",
                    max_tokens_s="",
                    mean_accuracy_pct="",
                    peak_GiB="",
                    gpu=result["gpu"],
                )
                summary.append(point)
                candidates = {}
                for path in sorted(d.glob(f"search-{arm}-*.json")):
                    row = read(path)
                    assert (
                        row["model"],
                        row["budget_gib"],
                        row["arm"],
                        row["gpu"],
                    ) == (model, budget, arm, result["gpu"])
                    if row["feasible"]:
                        assert row["peak_bytes"] <= budget * 2**30
                        audit_window(row, tune, False)
                        candidates[row["batch"]] = ratio(row)
                    search_rows.append(
                        dict(
                            **keys,
                            concurrency=row["batch"],
                            feasible=row["feasible"],
                            output_tokens_s=ratio(row) if row["feasible"] else "",
                        )
                    )
                if status != "measured":
                    assert status in ("load OOM", "one-slot OOM", "confirmation OOM")
                    continue
                b = result["batch"]
                assert candidates[b] == result["search_tokens_s"]
                assert result["largest_tested_feasible"] in candidates
                assert (
                    result["first_larger_failure"] > result["largest_tested_feasible"]
                )
                for other, speed in candidates.items():
                    if speed > candidates[b]:
                        assert any(
                            not read(p)["feasible"]
                            for p in d.glob(f"confirm-{arm}-{other}-*.json")
                        )
                runs = []
                accuracies = []
                for i, seed in enumerate(SEEDS):
                    row = read(d / f"confirm-{arm}-{b}-{i}.json")
                    assert (
                        row["model"],
                        row["budget_gib"],
                        row["arm"],
                        row["gpu"],
                        row["batch"],
                    ) == (model, budget, arm, result["gpu"], b)
                    assert row["feasible"] and row["peak_bytes"] <= budget * 2**30
                    order = random.Random(seed).sample(held, len(held))
                    audit_window(row, order, True)
                    answers = row["answers"]
                    assert [a["item"] for a in answers] == order and len(
                        set(order)
                    ) == 64
                    for a in answers:
                        assert a["correct"] == (a["answer"] == gold[a["item"]])
                        assert 1 <= len(a["tokens"]) <= 128
                        assert a["reason"] in ("boundary", "eos", "limit")
                        assert a["reason"] != "limit" or len(a["tokens"]) == 128
                        if tokenizer:
                            assert (
                                score(
                                    tokenizer.decode(
                                        a["tokens"], skip_special_tokens=False
                                    ),
                                    a["reason"],
                                )
                                == a["answer"]
                            )
                    acc = 100 * fmean(a["correct"] for a in answers)
                    accuracies.append(acc)
                    runs.append(row)
                    trials.append(
                        dict(
                            **keys,
                            order=i,
                            concurrency=b,
                            ticks=row["ticks"],
                            tokens=row["tokens"],
                            seconds=row["seconds"],
                            completions=row["requests"],
                            output_tokens_s=ratio(row),
                            accuracy_pct=acc,
                            peak_GiB=row["peak_bytes"] / 2**30,
                        )
                    )
                assert rate(runs) == result["confirmed_tokens_s"]
                point.update(
                    concurrency=b,
                    search_tokens_s=candidates[b],
                    output_tokens_s=rate(runs),
                    min_tokens_s=min(map(ratio, runs)),
                    max_tokens_s=max(map(ratio, runs)),
                    mean_accuracy_pct=fmean(accuracies),
                    peak_GiB=max(r["peak_bytes"] for r in runs) / 2**30,
                )
            assert len(devices) == 1, (model, budget, devices)
    return summary, trials, search_rows


def plot(rows, out):
    data = {(r["model"], r["budget_GiB"], r["arm"]): r for r in rows}
    fig, axes = plt.subplots(
        len(MODELS),
        3,
        figsize=(8.1, 8.7),
        gridspec_kw={"width_ratios": [1.65, 1.65, 1.05]},
    )
    fig.subplots_adjust(
        left=0.092, right=0.994, top=0.91, bottom=0.064, wspace=0.22, hspace=0.28
    )
    budgets = list(BUDGETS)
    for i, (model, (label, _)) in enumerate(MODELS.items()):
        speed_ax, slots_ax, table = axes[i]
        common = [
            b
            for b in budgets
            if all(data[model, b, a]["status"] == "measured" for a in STYLES)
        ]
        for j, (arm, (name, color, marker, ls)) in enumerate(STYLES.items()):
            series = [data[model, b, arm] for b in budgets]
            style = dict(
                color=color,
                marker=marker,
                ls=ls,
                lw=1.25,
                ms=3.5,
                markerfacecolor="white",
                markeredgewidth=0.85,
            )
            values = [r["output_tokens_s"] or float("nan") for r in series]
            errors = [
                [max(0, y - r[k]) if r[k] else 0 for r, y in zip(series, values)]
                for k in ("min_tokens_s",)
            ]
            errors.append(
                [
                    max(0, r["max_tokens_s"] - y) if r["max_tokens_s"] else 0
                    for r, y in zip(series, values)
                ]
            )
            speed_ax.errorbar(
                budgets, values, yerr=errors, elinewidth=0.65, capsize=1.5, **style
            )
            slots_ax.plot(
                budgets, [r["concurrency"] or float("nan") for r in series], **style
            )
            if common:
                acc = fmean(data[model, b, arm]["mean_accuracy_pct"] for b in common)
                table.text(
                    j,
                    0.5,
                    f"{acc:.1f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=8.4,
                )
        for ax, unit in ((speed_ax, "token/s"), (slots_ax, "requests")):
            ax.set_xlim(7, 75)
            ax.set_xticks([10, 24, 40, 56, 72])
            ax.set_xticks(budgets, minor=True)
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            ax.grid(axis="y", color="#d6dce2", lw=0.5)
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(labelbottom=i == len(MODELS) - 1, length=2, pad=2)
            if i == len(MODELS) - 1:
                ax.set_xlabel("GPU memory budget (GiB)")
            ax.set_ylabel(label + "\n(" + unit + ")" if ax is speed_ax else unit)
            for b in budgets:
                status = [data[model, b, a]["status"] for a in STYLES]
                if all(s == "load OOM" for s in status):
                    ax.plot(
                        b,
                        0.94,
                        marker="x",
                        color="#505964",
                        ms=4,
                        transform=ax.get_xaxis_transform(),
                    )
                elif any(s != "measured" for s in status):
                    ax.plot(
                        b,
                        0.94,
                        marker="+",
                        color="#505964",
                        ms=5,
                        transform=ax.get_xaxis_transform(),
                    )
        table.set(xlim=(-0.5, 3.5), ylim=(0, 1), yticks=[])
        table.set_xticks(range(4), ["Base", "Spec", "KV", "Both"])
        table.xaxis.tick_top()
        table.tick_params(labeltop=i == 0, length=0, pad=2)
        table.spines[:].set_visible(False)
        for j in (0, 2):
            table.axvspan(j - 0.5, j + 0.5, color="#f1f4f5", zorder=-1)
        if i == 0:
            table.xaxis.set_label_position("top")
            table.set_xlabel("Mean accuracy (%)", labelpad=4)
    keys = [
        Line2D([], [], color=c, marker=m, ls=s, ms=4, mfc="white", label=n)
        for n, c, m, s in STYLES.values()
    ]
    fig.legend(
        handles=keys,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.997),
    )
    keys = [
        Line2D([], [], color="#505964", marker=m, ls="none", ms=5, label=n)
        for m, n in (("x", "Load OOM"), ("+", "Serving OOM (see per-method table)"))
    ]
    fig.legend(
        handles=keys,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.971),
    )
    for ext in ("pdf", "png"):
        fig.savefig(out / f"throughput_concurrency.{ext}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--weights",
        type=Path,
        help="Also replay answer extraction from stored token IDs.",
    )
    args = parser.parse_args()
    summary, trials, search_rows = summarize(args.out, args.weights)
    for name, rows in (
        ("peaks", summary),
        ("confirmations", trials),
        ("search", search_rows),
    ):
        save_csv(args.out, name + ".csv", rows)
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8.5, "pdf.fonttype": 42}):
        plot(summary, args.out)
