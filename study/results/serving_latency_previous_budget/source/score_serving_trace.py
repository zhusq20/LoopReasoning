"""Check the request denominators, score both gates, and draw Section 6's serving curves."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results/inkling_serving"
ARMS = ["a-tight", "b-tight", "a-wide", "b-wide", "qnv-tight", "qnv-wide", "qbf-wide"]
N = 192


def contents(path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def quality(out):
    scores, matrices, pairs = [], {}, []
    for model in ("inkling", "inkling-expanded", "qwen-nvfp4", "qwen-bf16"):
        src = out / "quality" / model
        budgets = json.loads((src / "budgets.json").read_text())
        for task, cap in budgets.items():
            d = contents(src / f"test-{task}-{cap}.json.gz")
            items = sorted(d["items"], key=lambda r: r["id"])
            n = len(items)
            assert (
                n == len({r["id"] for r in items}) == ({"doc": 200, "math": 500}[task])
            )
            values = np.array([r["score"] for r in items])
            groups = defaultdict(list)
            for i, r in enumerate(items):
                groups[r["doc_id"]].append(i)
            # The same group sample is used by every model. Questions sharing a paper move together.
            rng = np.random.default_rng(602)
            summed = np.array([values[idx].sum() for idx in groups.values()])
            counts = np.array([len(idx) for idx in groups.values()])
            draw = rng.integers(0, len(groups), (10000, len(groups)))
            boot = summed[draw].sum(1) / counts[draw].sum(1)
            assert np.isclose(d["mean"], values.mean()) and all(
                len(r["tokens"]) <= cap for r in items
            )
            prompt_ids = [r["id"] for r in items]
            if model == "inkling":
                matrices[task] = (values, boot, prompt_ids, list(groups))
            else:
                base, base_boot, ids, keys = matrices[task]
                assert prompt_ids == ids and list(groups) == keys
                lo, hi = np.percentile(boot - base_boot, [2.5, 97.5])
                pairs.append(
                    dict(
                        model=model,
                        task=task,
                        delta=(values - base).mean(),
                        ci_low=lo,
                        ci_high=hi,
                        lower_above_minus_005=bool(lo >= -0.05),
                    )
                )
            lo, hi = np.percentile(boot, [2.5, 97.5])
            scores.append(
                dict(
                    model=model,
                    task=task,
                    n=n,
                    documents=len(groups),
                    budget=cap,
                    mean=values.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    pass_gate=bool(values.mean() >= (0.40 if task == "math" else 0.30)),
                    mean_output_tokens=np.mean([len(r["tokens"]) for r in items]),
                    capped=sum(r["stop"] == "length" for r in items),
                    gpu_s=d["seconds"],
                    completed_per_gpu_s=n / d["seconds"],
                )
            )
    write(out / "quality.csv", scores)
    write(out / "paired_quality.csv", pairs)


def checked_requests(run, reference):
    rows = run["requests"]
    assert len(rows) == run["count"] == len(reference)
    assert len({r["source_row"] for r in reference}) == len(reference)
    for r, t in zip(rows, reference, strict=True):
        assert r["source_row"] == int(t["source_row"])
        assert r["input_tokens"] == int(t["input_tokens"])
        assert r["expected_output"] == int(t["output_tokens"])
        assert len(r["tokens"]) == sum(k for _, k in r["stamps"])
        assert r["error"] or len(r["tokens"]) == r["expected_output"]
        if r["error"] is not None:
            assert not r["pass"]
            continue
        ttft = r["stamps"][0][0] - r["arrival"]
        tpot = (r["stamps"][-1][0] - r["stamps"][0][0]) / (len(r["tokens"]) - 1)
        assert np.isclose(r["ttft"], ttft) and np.isclose(r["tpot"], tpot)
        assert r["pass"] == (
            ttft <= (1 if run["profile"] == "short" else 3) and tpot <= 0.1
        )
    assert sum(r["pass"] for r in rows) == run["passed"]
    assert np.isclose(run["seconds"], max(r["end"] for r in rows))
    return rows


def summarize(out):
    with (out / "azure_trace.csv").open() as f:
        trace = list(csv.DictReader(f))
    repeats, points, limits = [], [], []
    for arm in ARMS:
        runs = defaultdict(list)
        for p in (out / "replay" / arm).glob("*.json.gz"):
            d = contents(p)
            ref = [r for r in trace if r["profile"] == d["profile"]]
            rows = checked_requests(d, ref)
            n, ok = len(rows), d["passed"]
            assert n == N
            v = dict(
                arm=arm,
                profile=d["profile"],
                rate=d["rate"],
                rep=d["repeat"],
                n=n,
                ok=ok,
                fraction=ok / n,
                goodput=ok / d["seconds"],
                duration_s=d["seconds"],
                error=sum(r["error"] is not None for r in rows),
                peak_running=max(s[1] for s in d["samples"]),
                peak_kv_fraction=max(s[2] for s in d["samples"]),
                preemptions=d["preemptions"],
                ttft_p90=np.quantile(
                    [r["ttft"] for r in rows if r["ttft"] is not None], 0.9
                ),
                tpot_p90=np.quantile(
                    [r["tpot"] for r in rows if r["tpot"] is not None], 0.9
                ),
            )
            runs[(d["profile"], d["rate"])].append(v)
            repeats.append(v)
        expected = {"short": {8, 16, 20, 24, 32, 64}, "long": {2, 4, 6, 8, 10, 12, 16}}
        assert set(runs) == {
            (profile, rate) for profile, rates in expected.items() for rate in rates
        }, arm
        for (profile, rate), group in sorted(runs.items()):
            assert sorted(r["rep"] for r in group) == [0, 1, 2], (arm, profile, rate)
            fractions = [r["fraction"] for r in group]
            points.append(
                dict(
                    arm=arm,
                    profile=profile,
                    rate=rate,
                    mean=np.mean(fractions),
                    low=min(fractions),
                    high=max(fractions),
                    all_passed=min(fractions) >= 0.9,
                    ok=sum(r["ok"] for r in group),
                    offered=N * 3,
                    goodput=sum(r["ok"] for r in group)
                    / sum(r["duration_s"] for r in group),
                    peak_running=max(r["peak_running"] for r in group),
                    preemptions=sum(r["preemptions"] for r in group),
                )
            )
        for profile in ("short", "long"):
            curve = [p for p in points if p["arm"] == arm and p["profile"] == profile]
            best = max((p for p in curve if p["all_passed"]), key=lambda p: p["rate"])
            higher = min(p["rate"] for p in curve if p["rate"] > best["rate"])
            individual = [
                max(
                    r["rate"]
                    for r in repeats
                    if r["arm"] == arm
                    and r["profile"] == profile
                    and r["rep"] == j
                    and r["fraction"] >= 0.9
                )
                for j in range(3)
            ]
            limits.append(
                dict(
                    **best,
                    next_rate_failed=higher,
                    rep_min=min(individual),
                    rep_max=max(individual),
                )
            )
    write(
        out / "repetitions.csv",
        sorted(repeats, key=lambda r: (r["arm"], r["profile"], r["rate"], r["rep"])),
    )
    write(out / "rates.csv", points)
    write(out / "limits.csv", limits)
    return points


def checks(out):
    assert contents(out / "va-routes-logits.json.gz") == contents(
        out / "vb-routes-logits.json.gz"
    )
    a, b = [json.loads((out / f"{arm}-fixed-outputs.json").read_text()) for arm in "ab"]
    assert len(a) == len(b) == 12 and [r["ids"] for r in a] == [r["ids"] for r in b]
    with (out / "hbm.csv").open() as f:
        hbm = list(csv.DictReader(f))
    assert len(hbm) == 120
    summary = []
    for arm in "ab":
        idle = contents(out / f"{arm}-idle.json.gz")
        for width in (256, 2048):
            probe = [r for r in idle if r["input_tokens"] == width]
            assert len(probe) == 10 and all(
                r["error"] is None and len(r["tokens"]) == 33 for r in probe
            )
            for batch in (1, 4):
                for phase in ("prefill", "decode"):
                    counter = [
                        r
                        for r in hbm
                        if r["layout"] == arm
                        and int(r["batch"]) == batch
                        and int(r["prompt_tokens"]) == width
                        and r["phase"] == phase
                    ]
                    assert len(counter) == (3 if phase == "prefill" else 12)
                    if phase == "prefill":
                        durations = [r["stamps"][0][0] - r["arrival"] for r in probe]
                    else:
                        durations = [
                            (r["stamps"][-1][0] - r["stamps"][0][0]) / 32 for r in probe
                        ]
                    summary.append(
                        dict(
                            layout=arm,
                            prompt_tokens=width,
                            batch=batch,
                            phase=phase,
                            hbm_samples=len(counter),
                            median_dram_read_gib=np.median(
                                [int(r["dram_read_bytes"]) / 2**30 for r in counter]
                            ),
                            median_profiled_forward_ms=np.median(
                                [int(r["duration_ns"]) / 1e6 for r in counter]
                            ),
                            median_streaming_ms=np.median(durations) * 1000
                            if batch == 1
                            else "",
                        )
                    )
    write(out / "fixed_work.csv", summary)
    confirmation = []
    main_long_ids = set()
    for folder, reps, n, profiles in [
        ("crossover", 2, 192, {"short": 20, "long": 8}),
        ("long_confirmation", 1, 768, {"long": 8}),
    ]:
        trace_file = "azure_trace.csv" if n == 192 else "azure_long_confirmation.csv"
        with (out / trace_file).open() as f:
            trace = list(csv.DictReader(f))
        for arm in ARMS[:4]:
            for profile, rate in profiles.items():
                reference = [r for r in trace if r["profile"] == profile]
                ids = {r["source_row"] for r in reference}
                if profile == "long" and folder == "crossover":
                    main_long_ids = ids
                elif folder == "long_confirmation":
                    assert len(main_long_ids) == N and ids.isdisjoint(main_long_ids)
                for rep in range(reps):
                    run = contents(
                        out / folder / arm / f"{profile}-{rate}-{rep}-{n}.json.gz"
                    )
                    assert (
                        run["profile"],
                        run["rate"],
                        run["repeat"],
                        run["count"],
                    ) == (profile, rate, rep, n)
                    checked_requests(run, reference)
                    confirmation.append(
                        dict(
                            check=folder,
                            arm=arm,
                            profile=profile,
                            rate=rate,
                            rep=rep,
                            n=n,
                            ok=run["passed"],
                            fraction=run["passed"] / n,
                            goodput=run["passed"] / run["seconds"],
                            preemptions=run["preemptions"],
                            peak_running=max(s[1] for s in run["samples"]),
                        )
                    )
    write(out / "confirmation.csv", confirmation)


def plot(out, points):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.9), sharey=True)
    styles = [
        ("a", "Shared Inkling", "#215a86", "o"),
        ("b", "Expanded Inkling", "#bf5c29", "s"),
        ("qnv", "Qwen NVFP4", "#268171", "^"),
        ("qbf", "Qwen BF16", "#685683", "D"),
    ]
    for row, (budget, bname) in enumerate(
        [("tight", "37.75 GiB"), ("wide", "118.84 GiB")]
    ):
        for col, profile in enumerate(["short", "long"]):
            ax = axes[row, col]
            ax.axhline(90, ls=":", lw=1, color="#59626a")
            for arm, name, color, marker in styles:
                data = sorted(
                    (
                        p
                        for p in points
                        if p["arm"] == arm + "-" + budget and p["profile"] == profile
                    ),
                    key=lambda p: p["rate"],
                )
                if not data:
                    continue
                x = [p["rate"] for p in data]
                y = [p["mean"] * 100 for p in data]
                ax.plot(
                    x,
                    y,
                    lw=1.4,
                    ms=6 if arm == "a" else 4,
                    marker=marker,
                    markerfacecolor="none" if arm in ("a", "qbf") else color,
                    linestyle={"a": "-", "b": "--", "qnv": "-.", "qbf": ":"}[arm],
                    color=color,
                    label=name,
                )
                ax.vlines(
                    x,
                    [p["low"] * 100 for p in data],
                    [p["high"] * 100 for p in data],
                    lw=1,
                    color=color,
                )
            ax.set_title(f"{bname}  ·  {profile} requests", fontsize=11)
            ax.set_xscale("log", base=2)
            ticks = (
                [8, 16, 20, 24, 32, 64]
                if profile == "short"
                else [2, 4, 6, 8, 10, 12, 16]
            )
            ax.set_xticks(ticks, labels=[str(t) for t in ticks])
            ax.set_ylim(-3, 104)
            ax.set_yticks([0, 25, 50, 75, 90, 100])
            ax.grid(axis="y", alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 1:
                ax.set_xlabel("Arriving requests / s / GPU")
            if col == 0:
                ax.set_ylabel("Meeting both latency targets (%)")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "serving-curves.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--quality-only", action="store_true")
    args = p.parse_args()
    quality(args.out)
    if not args.quality_only:
        plot(args.out, summarize(args.out))
        checks(args.out)
