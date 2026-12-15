"""Validate complete paired records and produce the E1, E2 and E3 estimates."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from plot_infra_cost import paired_bounds

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/supplement_pipeline"
DEPTH = ROOT / "results/draft_depth"
MODELS = {
    "parcae-770m": "Parcae 770M",
    "huginn-0125": "Huginn",
    "dory1.0-4b-bf16": "Dory 4B",
    "ouro-1.4b": "Ouro 1.4B",
    "ouro-2.6b": "Ouro 2.6B",
    "inkling-2-mini": "Inkling-F",
    "tml-d24-varloop-research": "Inkling-V",
}


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def check_ids(observed, expected):
    if len(observed) != len(expected) or set(observed) != set(expected):
        raise ValueError(
            f"Unpaired or incomplete records ({len(observed)} of {len(expected)})"
        )


def indices(n):
    return np.random.default_rng(15602).integers(n, size=(5000, n))


def estimate(x, y, ix):
    x, y = np.asarray(x), np.asarray(y)
    lo, hi = np.quantile(x[ix].sum(1) / y[ix].sum(1), [0.025, 0.975])
    return x.sum() / y.sum(), lo, hi


def e1(out):
    proto = json.loads((DEPTH / "protocol.json").read_text())
    math = json.loads((ROOT / "results/math_draft_transfer/protocol.json").read_text())
    reference_prompts = json.loads((OUT / "e1_reference_prompts.json").read_text())
    policy = json.loads((OUT / "depth_policy.json").read_text())
    summary, comparisons = [], []
    for name in MODELS:
        stem = out / "e1" / f"wave-{name}"
        calpath = Path(f"{stem}-calibration.jsonl")
        cal = read(calpath)
        check_ids([r["id"] for r in cal], proto["calibration"])
        selection = json.loads(Path(f"{stem}-decode-selection.json").read_text())
        assert (
            hashlib.sha256(calpath.read_bytes()).hexdigest() == selection["cal_sha256"]
        )
        d = selection["selected"]
        T = proto["target"][name]
        assert d == min(
            proto["candidates"][name],
            key=lambda k: (sum(r["arms"][str(k)]["decode_s"] for r in cal), k),
        )
        calibrated = d
        d = policy["fixed_pipeline_depths"].get(name, calibrated)
        checks = read(Path(f"{stem}-check.jsonl"))
        assert len({r["id"] for r in checks}) == len(checks) == 8
        assert all(
            len(r["serial"]) == 16
            and set(r["arms"]) == {str(k) for k in proto["candidates"][name]}
            and all(v["predictions"] == r["serial"] for v in r["arms"].values())
            for r in checks
        )
        version = checks[0]["engine_sha256"]
        assert all(r["engine_sha256"] == version for r in [*checks, *cal])
        if name.startswith(("tml-", "inkling")):
            regressions = read(Path(f"{stem}-regression.jsonl"))
            check_ids([r["id"] for r in regressions], proto["test"][:4])
            assert all(
                r["engine_sha256"] == version
                and len(r["serial"]) == 24
                and r["arms"][str(d)]["tokens"] == r["serial"]
                for r in regressions
            )
        for phase, ids in [
            ("test", proto["test"]),
            ("math", [r["id"] for r in math["items"][:-1]]),
            ("solutions", proto["solution_test"]),
        ]:
            paths = sorted(stem.parent.glob(f"{stem.name}-{phase}*.jsonl"))
            rows = [r for path in paths for r in read(path)]
            check_ids([r["id"] for r in rows], ids)
            assert all(r["engine_sha256"] == version for r in rows)
            prompts = sorted((r["id"], r["prompt_sha256"]) for r in rows)
            digest = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
            assert digest == reference_prompts[name][phase]
            baseline = [r["arms"]["serial"] for r in rows]
            ix = indices(len(rows))
            old_rows = [
                r
                for f in sorted(
                    (OUT / "before_batching/e1").glob(f"wave-{name}-{phase}*.jsonl")
                )
                for r in read(f)
            ]
            check_ids([r["id"] for r in old_rows], ids)
            old_by_id = {r["id"]: r for r in old_rows}
            old = [old_by_id[r["id"]] for r in rows]
            assert all(
                a["prompt_sha256"] == b["prompt_sha256"]
                and a["arms"]["serial"]["tokens"] == b["arms"]["serial"]["tokens"]
                for a, b in zip(old, rows)
            )
            old_pipe = [r["arms"]["pipeline"] for r in old]
            new_pipe = [r["arms"]["pipeline"] for r in rows]
            before = np.array([z["decode_s"] for z in old_pipe])
            after = np.array([z["decode_s"] for z in new_pipe])
            gain, lower, upper = estimate(before, after, ix)
            comparisons.append(
                dict(
                    model=name,
                    phase=phase,
                    questions=len(rows),
                    previous_depth=old_pipe[0]["draft"],
                    current_depth=d,
                    previous_ms_per_token=1000
                    * before.sum()
                    / sum(len(z["tokens"]) - 1 for z in old_pipe),
                    current_ms_per_token=1000
                    * after.sum()
                    / sum(len(z["tokens"]) - 1 for z in new_pipe),
                    previous_over_current_time=gain,
                    lo=lower,
                    hi=upper,
                    previous_serial_matches=sum(
                        a["tokens"] == b["tokens"] for a, b in zip(old_pipe, baseline)
                    ),
                    current_serial_matches=sum(
                        a["tokens"] == b["tokens"] for a, b in zip(new_pipe, baseline)
                    ),
                )
            )
            block_times = [r["arms"]["nonpipe"]["decode_s"] for r in rows]
            for arm in ("nonpipe", "pipeline"):
                other = [r["arms"][arm] for r in rows]
                n0, n1 = [
                    np.array([len(v["tokens"]) - 1 for v in s])
                    for s in (baseline, other)
                ]
                t0, t1 = [
                    np.array([v["decode_s"] for v in s]) for s in (baseline, other)
                ]
                if phase != "solutions":
                    assert np.all(n0 == 23) and np.all(n1 == 23)
                else:
                    assert max(n0.max(), n1.max()) < 256
                steps = np.array([v["decode_loop_steps"] for v in other])
                assert all(
                    v["decode_loop_steps"] == n * T for v, n in zip(baseline, n0)
                )
                if arm == "pipeline":
                    assert all(
                        v["draft"] == d and v["peak_live"] <= int(np.ceil(T / d))
                        for v in other
                    )
                    assert np.all(steps >= n1 * d)
                speed, lo, hi = estimate(t0, t1, ix)
                over_block, block_lo, block_hi = estimate(block_times, t1, ix)
                wall_ratio = t0[ix].sum(1) / t1[ix].sum(1)
                rate_lo, rate_hi = np.quantile(
                    wall_ratio * n1[ix].sum(1) / n0[ix].sum(1), [0.025, 0.975]
                )
                hits, proposed = [
                    sum(v[k] for v in other) for k in ("accepted", "proposed")
                ]
                same = sum(a["tokens"] == b["tokens"] for a, b in zip(baseline, other))
                matched = sum(
                    sum(x == y for x, y in zip(a["tokens"][1:], b["tokens"][1:]))
                    for a, b in zip(baseline, other)
                )
                _, gamma_lo, gamma_hi = estimate(n1 * T, steps, ix)
                _, accept_lo, accept_hi = estimate(
                    [v["accepted"] for v in other], [v["proposed"] for v in other], ix
                )
                summary.append(
                    dict(
                        model=name,
                        phase=phase,
                        pipeline_calibration_winner=calibrated,
                        pipeline_depth_policy="specified"
                        if name in policy["fixed_pipeline_depths"]
                        else "calibrated",
                        arm=arm,
                        T=T,
                        draft=d
                        if arm == "pipeline"
                        else json.loads(
                            (DEPTH / f"single-{name}-decode-selection.json").read_text()
                        )["selected"],
                        questions=len(rows),
                        speed=speed,
                        lo=lo,
                        hi=hi,
                        speed_relative_to_nonpipe=over_block,
                        relative_to_nonpipe_lo=block_lo,
                        relative_to_nonpipe_hi=block_hi,
                        steps_per_timed_token=steps.sum() / n1.sum(),
                        wall_ms_per_loop_step=1000 * t1.sum() / steps.sum(),
                        throughput_speed=speed * n1.sum() / n0.sum(),
                        throughput_lo=rate_lo,
                        throughput_hi=rate_hi,
                        serial_tps=n0.sum() / t0.sum(),
                        tps=n1.sum() / t1.sum(),
                        serial_tokens=int((n0 + 1).sum()),
                        output_tokens=int((n1 + 1).sum()),
                        steps=steps.sum(),
                        peak_live=max(v["peak_live"] for v in other)
                        if arm == "pipeline"
                        else None,
                        pipeline_step_ceiling=T / d if arm == "pipeline" else None,
                        gamma=n1.sum() * T / steps.sum(),
                        gamma_lo=gamma_lo,
                        gamma_hi=gamma_hi,
                        accepted=hits,
                        proposed=proposed,
                        acceptance=hits / proposed,
                        acceptance_lo=accept_lo,
                        acceptance_hi=accept_hi,
                        identical=same,
                        identical_fraction=same / len(rows),
                        matching_positions=matched,
                        matching_position_fraction=matched / np.maximum(n0, n1).sum(),
                        compared_positions=np.maximum(n0, n1).sum(),
                    )
                )
    table = pd.DataFrame(summary)
    table.to_csv(out / "e1.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "e1_before_after.csv", index=False)
    figure9c(table, out)


def figure9c(table, out):
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.86), sharex=True, sharey=True)
    y = np.arange(len(MODELS))
    for ax, phase, label in zip(axes, ("test", "math"), ("GSM8K", "MATH-500")):
        rows = table[table.phase == phase]
        pipe, old = (
            rows[rows.arm == k].set_index("model").loc[list(MODELS)]
            for k in ("pipeline", "nonpipe")
        )
        ax.barh(y, pipe.speed, height=0.48, color="#24748a")
        ax.errorbar(
            pipe.speed,
            y,
            xerr=[pipe.speed - pipe.lo, pipe.hi - pipe.speed],
            fmt="none",
            ecolor="#183c49",
            capsize=2,
        )
        ax.scatter(old.speed, y, facecolor="white", edgecolor="#1b3844", s=24, zorder=5)
        ax.vlines(
            pipe["T"] / pipe.draft, y - 0.30, y + 0.30, color="#777777", linewidth=1.5
        )
        ax.axvline(1, color="#3c4649", linestyle=":", linewidth=0.8)
        ax.set_xlabel(f"{label} decode speedup (×)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(left=0)
    labels = [
        f"{MODELS[m]}  ({int(t.draft)}/{int(t['T'])})" for m, t in pipe.iterrows()
    ]
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    fig.legend(
        handles=[
            Patch(facecolor="#24748a", label="Pipeline (95% CI)"),
            Line2D(
                [],
                [],
                marker="o",
                mfc="white",
                mec="#1b3844",
                ls="",
                label="Non-pipeline",
            ),
            Line2D(
                [],
                [],
                marker="|",
                ms=10,
                color="#777777",
                ls="",
                label="Step ceiling T/d",
            ),
        ],
        loc="upper center",
        ncol=3,
        frameon=False,
    )
    fig.subplots_adjust(left=0.20, right=0.99, bottom=0.17, top=0.83, wspace=0.09)
    for suffix in ("pdf", "png"):
        fig.savefig(
            out / f"figure9c.{suffix}", dpi=220, bbox_inches="tight", pad_inches=0.035
        )
    plt.close(fig)


def e2(out):
    proto = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    n_data = len((ROOT / "data/gsm8k_test.jsonl").read_text().splitlines())
    ids = random.Random(1202).sample(
        [i for i in range(n_data) if i not in proto["ids"]], 512
    )
    summary, pairs = [], []
    for name in ("ouro-1.4b", "ouro-2.6b"):
        raw = pd.concat(
            [
                pd.read_csv(
                    p, keep_default_na=False, dtype={"gold": str, "answer": str}
                )
                for p in sorted((out / "e2").glob(f"{name}-*.csv"))
            ]
        )
        arms = dict(A="full", B="shared", E="joint")
        if name == "ouro-1.4b":
            arms.update(C="pipe2", D="pipe1")
        tables = {}
        for arm, mode in sorted(arms.items()):
            tab = raw[raw["mode"] == mode].set_index("item")
            check_ids(tab.index, ids)
            t = tables[arm] = tab.loc[ids]
            assert (t.out_tokens.between(1, 256)).all()
            t["correct"] = pd.to_numeric(t.answer, errors="coerce") == pd.to_numeric(
                t.gold
            )
            tps = (t.out_tokens - 1).sum() / t.decode_s.sum()
            summary.append(
                dict(
                    model=name,
                    arm=arm,
                    correct=t.correct.sum(),
                    questions=len(t),
                    total_output_tokens=t.out_tokens.sum(),
                    decode_s=t.decode_s.sum(),
                    mean_decode_s=t.decode_s.mean(),
                    decode_tps=tps,
                    prompt_MiB=t.kv_prompt_bytes.mean() / 2**20,
                    generated_capacity_MiB=t.kv_decode_capacity_bytes.mean() / 2**20,
                    accepted=t.accepted.sum(),
                    proposed=t.proposed.sum(),
                )
            )
        ix = indices(512)
        for a, b in [
            ("A", "B"),
            ("A", "C"),
            ("A", "D"),
            ("B", "E"),
            ("C", "E"),
            ("D", "E"),
            ("C", "D"),
            ("A", "E"),
        ]:
            if a not in arms or b not in arms:
                continue
            s, t = tables[a], tables[b]
            assert np.array_equal(s.prompt_sha256, t.prompt_sha256) and np.array_equal(
                s.gold, t.gold
            )
            c0, c1 = s.correct, t.correct
            fixed, harmed = int((~c0 & c1).sum()), int((c0 & ~c1).sum())
            acc_lo, acc_hi = paired_bounds(fixed, harmed, 512)
            speed, lo, hi = estimate(s.decode_s, t.decode_s, ix)
            pairs.append(
                dict(
                    model=name,
                    baseline=a,
                    comparison=b,
                    questions=512,
                    speed=speed,
                    lo=lo,
                    hi=hi,
                    tps_ratio=(t.out_tokens - 1).sum()
                    / (s.out_tokens - 1).sum()
                    * speed,
                    same_tokens=(s.output_sha256 == t.output_sha256).sum(),
                    fixed=fixed,
                    harmed=harmed,
                    accuracy_delta_pp=100 * (fixed - harmed) / 512,
                    accuracy_lo=acc_lo,
                    accuracy_hi=acc_hi,
                )
            )
    pd.DataFrame(summary).to_csv(out / "e2_arms.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "e2_pairs.csv", index=False)


def e3(out):
    ids = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())["ids"]
    rows = []
    for batch in (1, 4, 16):
        modes = [read(out / "e3" / f"b{batch}-d{d}.jsonl") for d in (0, 1, 2)]
        for d, rec in enumerate(modes):
            assert [i for r in rec for i in r["ids"]] == ids
            assert all(
                r["tokens_at_ready"] == [1] * batch
                and all(len(s) == 24 for s in r["tokens"])
                and r["captures"] == 0
                and r["graph_replays"] > 0
                for r in rec
            )
            t = np.array([r["decode_s"] for r in rec])
            speed, lo, hi = estimate(
                [r["decode_s"] for r in modes[0]], t, indices(len(rec))
            )
            rows.append(
                dict(
                    concurrency=batch,
                    draft=d,
                    requests=128,
                    groups=len(rec),
                    speed=speed,
                    lo=lo,
                    hi=hi,
                    decode_tps=128 * 23 / t.sum(),
                    end_to_end_tps=128 * 24 / sum(r["seconds"] for r in rec),
                    identical=sum(
                        x == y
                        for a, b in zip(modes[0], rec)
                        for x, y in zip(a["tokens"], b["tokens"])
                    ),
                    graph_replays=sum(r["graph_replays"] for r in rec),
                )
            )
    pd.DataFrame(rows).to_csv(out / "e3.csv", index=False)


def cost(out):
    """Separate the depth-step count, effective step cost, and fixed-trace controls."""
    proto = json.loads((DEPTH / "protocol.json").read_text())
    decomposition, controls = [], []
    for name in MODELS:
        short = [
            r
            for phase in ("test", "math")
            for f in sorted(
                (OUT / "before_batching/e1").glob(f"wave-{name}-{phase}*.jsonl")
            )
            for r in read(f)
        ]
        assert len(short) == 64
        for arm in ("nonpipe", "pipeline"):
            x = [r["arms"][arm] for r in short]
            nt = sum(len(a["tokens"]) - 1 for a in x)
            steps = sum(a["decode_loop_steps"] for a in x)
            ms = 1000 * sum(a["decode_s"] for a in x)
            decomposition.append(
                dict(
                    model=name,
                    arm=arm,
                    questions=len(x),
                    tokens=nt,
                    ms_per_token=ms / nt,
                    steps_per_token=steps / nt,
                    ms_per_counted_step=ms / steps,
                    acceptance=sum(a["accepted"] for a in x)
                    / sum(a["proposed"] for a in x),
                )
            )
        prof = read(out / "cost" / f"{name}.jsonl")
        check_ids([r["id"] for r in prof], proto["test"][:4])
        for mode in prof[0]["arms"]:
            rows = [r for r in prof if mode in r["arms"]]
            a = [r["arms"][mode] for r in rows]
            n = sum(r["decode_tokens"] for r in rows)
            ms = sum(b["ms"] for b in a)
            T, d0 = rows[0]["target"], rows[0]["nonpipe_draft"]
            if mode == "nonpipe":
                rounds = sum(
                    int(k.split("_")[1])
                    * v["calls"]
                    * (d0 if k.startswith("draft") else T)
                    for b in a
                    for k, v in b["stages"].items()
                )
            else:
                rounds = sum(
                    int(k) * v for b in a for k, v in b["active_rounds"].items()
                )
            if mode not in ("nonpipe", "pipeline"):
                assert all(
                    r["arms"][mode]["active_rounds"]
                    == r["arms"]["pipeline"]["active_rounds"]
                    for r in rows
                )
            base = dict(
                model=name,
                mode=mode,
                questions=len(rows),
                tokens=n,
                ms_per_token=ms / n,
                sequential_steps=sum(b["steps"] for b in a),
                position_rounds=rounds,
                position_rounds_per_token=rounds / n,
                full_mismatches=sum(b["full_mismatches"] for b in a),
                changed_shallow=sum(b.get("changed_shallow", 0) for b in a),
            )
            keys = {label for b in a for label in b["stages"]}
            for label in sorted(keys):
                spans = [b["stages"][label] for b in a if label in b["stages"]]
                elapsed = sum(v["ms"] for v in spans)
                controls.append(
                    dict(
                        **base,
                        stage=label,
                        calls=sum(v["calls"] for v in spans),
                        stage_ms_per_token=elapsed / n,
                        wall_fraction=elapsed / ms,
                    )
                )
    pd.DataFrame(decomposition).to_csv(out / "cost_per_step.csv", index=False)
    pd.DataFrame(controls).to_csv(out / "cost_controls.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="*", metavar="e1|e2|e3|cost")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    for name in args.experiments or ("e1", "e2", "e3"):
        {"e1": e1, "e2": e2, "e3": e3, "cost": cost}[name](args.out)
