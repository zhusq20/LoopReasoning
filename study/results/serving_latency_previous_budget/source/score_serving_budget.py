"""Audit the memory-matched serving trials and render publication figures."""

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_infra_cost import paired_bounds

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/serving_budget"
MODELS = ("ouro-1.4b", "ouro-2.6b")
BUDGETS = (10, 14, 18)
CONTINUOUS = ("full", "spec", "shared", "joint")
STATIC = ("static", "static-spec", "static-shared", "static-joint")
STYLES = {
    "static": ("#686868", "x", ":", "Fixed batch, full KV"),
    "full": ("#24638a", "o", "-", "Continuous, full KV"),
    "spec": ("#954a16", "^", "--", "Continuous, full KV + draft"),
    "shared": ("#167861", "s", "-.", "Continuous, shared KV"),
    "joint": ("#653c91", "D", "-", "Continuous, shared KV + draft"),
}
GIB = 1 << 30


def read(path):
    return json.loads(path.read_text())


def save_csv(out, name, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ratio(r):
    return r["tokens"] / r["seconds"]


def rate(rows):
    return sum(r["tokens"] for r in rows) / sum(r["seconds"] for r in rows)


def correct(row):
    return {x["item"] for x in row["finished"] if x["correct"]}


def audit_window(row):
    start = dict(row["start_slots"])
    end = dict(row["end_slots"])
    assert len(start) == len(end) == row["batch"]
    first, last = row["first_arrival"], row["next_arrival"]
    complete = row["completions"]
    finished = {c["serial"] for c in complete}
    assert len(finished) == len(complete) == last - first == row["requests"]
    assert set(start) | set(range(first, last)) == finished | set(end)
    assert finished.isdisjoint(end)
    assert row["tokens"] == sum(c["length"] for c in complete) + sum(
        end.values()
    ) - sum(start.values())
    assert all(
        c["item"] == row["order"][c["serial"] % len(row["order"])] for c in complete
    )
    assert row["ticks"] >= 256 and len(complete) >= 16


def summarize(out):
    raw = []
    summary = []
    tuning = []
    comparisons = []
    held = read(ROOT / "results/batch_kv/confirmation_ids.json")
    donor_questions = set(read(ROOT / "results/kv_rounds/protocol.json")["ids"])
    fresh = set(held) - donor_questions
    assert len(fresh) == 57
    data = [
        json.loads(s) for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    for model in MODELS:
        check = read(out / model / "14GiB/check.json")
        assert all(
            row["equal"] == row["verified"] and row["forced_mismatches"] > 0
            for row in check.values()
        )
        for budget in BUDGETS:
            directory = out / model / f"{budget}GiB"
            gpu = set()
            tuned = {}
            for arm in (*STATIC, *CONTINUOUS):
                probe = read(directory / f"probe-{arm}.json")
                candidates = []
                # Names with a common prefix (static, static-spec) share a glob.
                for path in sorted(directory.glob(f"tune-{arm}-*.json")):
                    row = read(path)
                    if row["arm"] != arm:
                        continue
                    assert row["model"] == model and row["budget_gib"] == budget
                    assert len(set(row["order"])) == 48 and set(
                        row["order"]
                    ).isdisjoint(held)
                    gpu.add(row["gpu"])
                    if row["feasible"]:
                        assert row["peak_bytes"] <= budget * GIB
                        candidates.append(row)
                    tuning.append(
                        dict(
                            model=model,
                            budget_GiB=budget,
                            arm=arm,
                            batch=row["batch"],
                            fits=row["feasible"],
                            peak_GiB=row.get("peak_bytes", 0) / GIB or "",
                            output_tokens_s=ratio(row) if row.get("seconds") else "",
                            reason=row.get("reason", ""),
                        )
                    )
                best = max(candidates, key=ratio)
                assert best["slot_bytes"] == probe["slot_bytes"]
                tuned[arm] = best["batch"]
            for workload, arms, n in (
                ("held", (*STATIC, *CONTINUOUS), 3),
                ("backlog", CONTINUOUS, 2),
            ):
                by_arm = {}
                for arm in arms:
                    runs = []
                    for rep in range(n):
                        row = read(directory / f"{workload}-{rep}-{arm}.json")
                        assert (
                            row["model"],
                            row["arm"],
                            row["budget_gib"],
                            row["batch"],
                        ) == (model, arm, budget, tuned[arm])
                        assert row["order"] == random.Random(61201 + rep).sample(
                            held, len(held)
                        )
                        gpu.add(row["gpu"])
                        assert row["feasible"] and row["peak_bytes"] <= budget * GIB
                        assert 0 <= row["accepted"] <= row["proposed"]
                        if workload == "backlog":
                            audit_window(row)
                        else:
                            answers = row["finished"]
                            assert sorted(x["item"] for x in answers) == sorted(held)
                            assert (
                                sum(len(x["tokens"]) for x in answers) == row["tokens"]
                            )
                            assert row["requests"] == len(held) and all(
                                1 <= len(x["tokens"]) <= 128 for x in answers
                            )
                            for x in answers:
                                gold = (
                                    data[x["item"]]["answer"]
                                    .rsplit("####", 1)[1]
                                    .strip()
                                    .replace(",", "")
                                )
                                assert x["correct"] == (x["answer"] == gold)
                            assert sum(x["correct"] for x in answers) == row["correct"]
                            spec = arm.removeprefix("static-") in ("spec", "joint")
                            assert row["proposed"] == (
                                row["tokens"] - len(held) if spec else 0
                            )
                        runs.append(row)
                        raw.append(
                            dict(
                                model=model,
                                budget_GiB=budget,
                                workload=workload,
                                arm=arm,
                                rep=rep,
                                gpu=row["gpu"],
                                batch=row["batch"],
                                peak_GiB=row["peak_bytes"] / GIB,
                                tokens=row["tokens"],
                                seconds=row["seconds"],
                                output_tokens_s=ratio(row),
                                requests=row["requests"],
                                correct=row.get("correct", ""),
                                accepted=row["accepted"],
                                proposed=row["proposed"],
                            )
                        )
                    by_arm[arm] = runs
                    seconds = sum(r["seconds"] for r in runs)
                    accepts = sum(r["accepted"] for r in runs)
                    proposals = sum(r["proposed"] for r in runs)
                    summary.append(
                        dict(
                            model=model,
                            budget_GiB=budget,
                            workload=workload,
                            arm=arm,
                            batch=tuned[arm],
                            peak_GiB=max(r["peak_bytes"] for r in runs) / GIB,
                            output_tokens_s=sum(r["tokens"] for r in runs) / seconds,
                            min_tokens_s=min(map(ratio, runs)),
                            max_tokens_s=max(map(ratio, runs)),
                            requests_s=sum(r["requests"] for r in runs) / seconds,
                            mean_completed_output_tokens=(
                                sum(r["tokens"] for r in runs)
                                if workload == "held"
                                else sum(
                                    c["length"] for r in runs for c in r["completions"]
                                )
                            )
                            / sum(r["requests"] for r in runs),
                            correct_per_min=(
                                60 * sum(r["correct"] for r in runs) / seconds
                                if workload == "held"
                                else ""
                            ),
                            correct_first_64=runs[0].get("correct", ""),
                            correct_outside_donor_sweep_57=(
                                len(correct(runs[0]) & fresh)
                                if workload == "held"
                                else ""
                            ),
                            capped_first_64=(
                                sum(x["reason"] == "limit" for x in runs[0]["finished"])
                                if workload == "held"
                                else ""
                            ),
                            acceptance=accepts / proposals if proposals else "",
                        )
                    )
                pairs = [("full", "joint"), ("spec", "joint"), ("shared", "joint")]
                if workload == "held":
                    pairs.extend(
                        [
                            ("static", "joint"),
                            ("static-joint", "joint"),
                            ("static", "full"),
                        ]
                    )
                for reference, treatment in pairs:
                    a, b = by_arm[reference], by_arm[treatment]
                    ratios = [ratio(y) / ratio(x) for x, y in zip(a, b, strict=True)]
                    diffs = dict(
                        improved="",
                        harmed="",
                        accuracy_delta_pp="",
                        lo95_pp="",
                        hi95_pp="",
                    )
                    if workload == "held":
                        base, joint = correct(a[0]), correct(b[0])
                        improved, harmed = len(joint - base), len(base - joint)
                        lo, hi = paired_bounds(improved, harmed, len(held))
                        diffs = dict(
                            improved=improved,
                            harmed=harmed,
                            accuracy_delta_pp=100 * (improved - harmed) / len(held),
                            lo95_pp=lo,
                            hi95_pp=hi,
                        )
                    comparisons.append(
                        dict(
                            model=model,
                            budget_GiB=budget,
                            workload=workload,
                            reference=reference,
                            treatment=treatment,
                            pooled_ratio=rate(b) / rate(a),
                            min_ratio=min(ratios),
                            max_ratio=max(ratios),
                            **diffs,
                        )
                    )
            assert len(gpu) == 1, gpu
    for name, rows in (
        ("throughput.csv", summary),
        ("trials.csv", raw),
        ("tuning.csv", tuning),
        ("paired.csv", comparisons),
    ):
        save_csv(out, name, rows)
    return summary


def plot(out, summary, workload):
    arms = list(CONTINUOUS) if workload == "backlog" else ["static", *CONTINUOUS]
    with plt.rc_context({"font.size": 8, "axes.labelsize": 9, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
        for model, ax in zip(MODELS, axes):
            for arm in arms:
                color, marker, line, label = STYLES[arm]
                rows = [
                    r
                    for r in summary
                    if (r["model"], r["workload"], r["arm"]) == (model, workload, arm)
                ]
                y = [r["output_tokens_s"] for r in rows]
                ax.errorbar(
                    BUDGETS,
                    y,
                    yerr=[
                        [v - r["min_tokens_s"] for v, r in zip(y, rows)],
                        [r["max_tokens_s"] - v for v, r in zip(y, rows)],
                    ],
                    label=label,
                    color=color,
                    marker=marker,
                    linestyle=line,
                    lw=1.6,
                    ms=4.4,
                    capsize=2,
                    elinewidth=0.8,
                )
            ax.set(
                xlabel="Single-GPU memory budget (GiB)",
                xticks=BUDGETS,
                xlim=(9.5, 18.5),
                ylabel=f"Ouro-{model.split('-')[1].upper()} output (tokens/s)",
                ylim=(0, None),
            )
            ax.grid(axis="y", alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncols=3 if workload == "held" else 2,
            frameon=False,
            handlelength=2.2,
            columnspacing=1.4,
            fontsize=8,
        )
        fig.subplots_adjust(left=0.100, right=0.985, top=0.77, bottom=0.17, wspace=0.33)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{workload}.{ext}", dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    out = p.parse_args().out
    summary = summarize(out)
    for workload in ("held", "backlog"):
        plot(out, summary, workload)
