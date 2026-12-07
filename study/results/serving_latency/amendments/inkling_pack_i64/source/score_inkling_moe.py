"""Score all 500 official answers, paired contrasts and matched-work hardware measurements."""

import argparse
import csv
import gzip
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from score_infra_archive import grade

ARMS = {
    "one": (1, 0),
    "two": (2, 0),
    "three": (3, 0),
    "reuse_first": (3, 1),
    "reuse_second": (3, 2),
}
PAIRS = [
    ("one", "three"),
    ("reuse_first", "three"),
    ("one", "two"),
    ("two", "three"),
    ("reuse_second", "three"),
    ("one", "reuse_first"),
]


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summaries(items):
    n = len(items)
    correct = sum(x["correct"] for x in items)
    ci = binomtest(correct, n).proportion_ci(method="wilson")
    visits = sum(x["expert_calls"] for x in items)
    return dict(
        n=n,
        correct=correct,
        accuracy=correct / n,
        ci_lo=ci.low,
        ci_hi=ci.high,
        wrong=n - correct,
        invalid=sum(not x["extracted"] for x in items),
        capped=sum(x["stop"] == "cap" for x in items),
        early_stop=sum(x["stop"] == "stop" for x in items),
        output_tokens_mean=np.mean([x["generated"] for x in items]),
        output_tokens_median=np.median([x["generated"] for x in items]),
        output_tokens_p95=np.percentile([x["generated"] for x in items], 95),
        logical_expert_calls=visits,
        calls_per_correct=visits / correct if correct else "",
    )


def paired(first, last, rng):
    change = np.asarray(
        [
            int(b["correct"]) - int(a["correct"])
            for a, b in zip(first, last, strict=True)
        ]
    )
    n = len(change)
    up = int((change == 1).sum())
    down = int((change == -1).sum())
    # Multinomial resampling from empirical {-1,0,+1} is the paired question bootstrap.
    draws = rng.multinomial(n, np.array([up, down, n - up - down]) / n, size=20000)
    ci = np.percentile((draws[:, 0] - draws[:, 1]) * 100 / n, [2.5, 97.5])
    p = binomtest(up, up + down, 0.5).pvalue if up + down else 1.0
    return dict(
        n=n,
        wrong_to_right=up,
        right_to_wrong=down,
        both_correct=sum(a["correct"] and b["correct"] for a, b in zip(first, last)),
        both_wrong=sum(
            not a["correct"] and not b["correct"] for a, b in zip(first, last)
        ),
        delta_pp=100 * change.mean(),
        ci_lo_pp=ci[0],
        ci_hi_pp=ci[1],
        exact_p=p,
    )


def routing_interaction(items):
    """Compare reselection gains across checkpoints while pairing all answers by problem."""
    correct = {(r["id"], r["model"], r["arm"]): int(r["correct"]) for r in items}
    ids = sorted({r["id"] for r in items})
    rng = np.random.default_rng(53126)
    contrasts = []
    for arm in ("reuse_first", "reuse_second"):
        gain = {
            model: np.array(
                [correct[q, model, "three"] - correct[q, model, arm] for q in ids]
            )
            for model in ("fixed", "variable")
        }
        difference = gain["fixed"] - gain["variable"]
        values, counts = np.unique(difference, return_counts=True)
        draws = rng.multinomial(len(ids), counts / len(ids), size=20000)
        lo, hi = np.percentile(draws @ values * 100 / len(ids), [2.5, 97.5])
        contrasts.append(
            dict(
                anchor=arm,
                n=len(ids),
                fixed_gain_pp=100 * gain["fixed"].mean(),
                variable_gain_pp=100 * gain["variable"].mean(),
                fixed_minus_variable_pp=100 * difference.mean(),
                ci_lo_pp=lo,
                ci_hi_pp=hi,
            )
        )
    return contrasts


def raw_records(out, model, arm):
    packed = out / "answers" / f"{model}-{arm}.jsonl.gz"
    paths = sorted((out / model / arm).glob("[0-9][0-9].json"))
    if paths:
        if len(paths) != 50:
            raise ValueError(f"{model}/{arm}: {len(paths)}/50 batches")
        for i, p in enumerate(paths):
            b = json.loads(p.read_text())
            assert (b["model"], b["arm"], b["batch"], len(b["items"])) == (
                model,
                arm,
                i,
                10,
            )
            yield from b["items"]
    else:
        with gzip.open(packed, "rt") as f:
            for line in f:
                yield json.loads(line)


def pack_archive(path, rows):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        with gzip.GzipFile(filename="", mode="wb", fileobj=temp, mtime=0) as archive:
            for row in rows:
                line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                archive.write((line + "\n").encode())
    Path(temp.name).replace(path)


def timing_records(directory, pattern, archive_name, expected_count):
    paths = sorted(directory.glob(pattern))
    packed = directory / archive_name
    if paths:
        if len(paths) != expected_count:
            raise ValueError(
                f"{directory}/{pattern}: {len(paths)}/{expected_count} batches"
            )
        rows = [json.loads(p.read_bytes()) for p in paths]
        pack_archive(packed, rows)
    else:
        with gzip.open(packed, "rt") as f:
            rows = [json.loads(line) for line in f]
        if len(rows) != expected_count:
            raise ValueError(f"{packed}: {len(rows)}/{expected_count} batches")
    return rows


def route_measures(ids, depth, anchor):
    assert len(ids) == 12
    union = []
    overlap12 = []
    overlap23 = []
    for layer in ids:
        assert len(layer) == depth
        sets = list(map(set, layer))
        assert all(len(s) == 8 and min(s) >= 0 and max(s) < 128 for s in sets)
        if anchor:
            assert all(s == sets[anchor - 1] for s in sets[anchor:])
        union.append(len(set.union(*sets)))
        if depth >= 2:
            overlap12.append(len(sets[0] & sets[1]) / 8)
        if depth >= 3:
            overlap23.append(len(sets[1] & sets[2]) / 8)
    return (
        np.mean(union),
        np.mean(overlap12) if overlap12 else "",
        np.mean(overlap23) if overlap23 else "",
    )


def score(out, data):
    lookup = {x["unique_id"]: x for x in data}
    assert len(lookup) == 500
    overview = []
    groups = []
    pairs = []
    all_items = []
    routes = []
    subpairs = []
    rng = np.random.default_rng(630421)
    (out / "answers").mkdir(exist_ok=True)
    for model in ("fixed", "variable"):
        by_arm = {}
        for arm, (depth, anchor) in ARMS.items():
            archive = list(raw_records(out, model, arm))
            assert sorted(x["id"] for x in archive) == sorted(lookup)
            items = []
            for x in sorted(archive, key=lambda x: x["id"]):
                gold = lookup[x["id"]]
                tokens = len(x["output_ids"])
                assert 1 <= tokens <= 96
                assert x["stop"] in ("cap", "stop", "box") and (
                    x["stop"] != "cap" or tokens == 96
                )
                extracted, correct = (
                    grade(
                        "math500", "\\boxed{" + x["answer"] + "}", gold["answer"], False
                    )
                    if x["stop"] == "box" and x["answer"].strip()
                    else ("", False)
                )
                distinct, o12, o23 = route_measures(x["prompt_routes"], depth, anchor)
                items.append(
                    dict(
                        model=model,
                        arm=arm,
                        id=x["id"],
                        subject=gold["subject"],
                        level=gold["level"],
                        gold=gold["answer"],
                        extracted=extracted,
                        correct=bool(correct),
                        stop=x["stop"],
                        prompt_tokens=x["prompt_tokens"],
                        generated=tokens,
                        expert_calls=(x["prompt_tokens"] + tokens - 1)
                        * 8
                        * (12 + 12 * depth),
                        distinct=distinct,
                        overlap12=o12,
                        overlap23=o23,
                    )
                )
            packed = out / "answers" / f"{model}-{arm}.jsonl.gz"
            if (out / model / arm).is_dir():
                pack_archive(packed, archive)
            by_arm[arm] = items
            all_items.extend(items)
            overview.append(dict(model=model, arm=arm, depth=depth, **summaries(items)))
            per_q = np.asarray([x["distinct"] for x in items])
            union_ci = np.percentile(
                rng.choice(per_q, (10000, len(per_q))).mean(1), [2.5, 97.5]
            )
            routes.append(
                dict(
                    model=model,
                    arm=arm,
                    n_questions=len(items),
                    layers_per_question=12,
                    distinct_experts_per_middle_layer=per_q.mean(),
                    distinct_ci_lo=union_ci[0],
                    distinct_ci_hi=union_ci[1],
                    pass1_2_overlap=np.mean([x["overlap12"] for x in items])
                    if depth >= 2
                    else "",
                    pass2_3_overlap=np.mean([x["overlap23"] for x in items])
                    if depth >= 3
                    else "",
                )
            )
            for axis in ("subject", "level"):
                for val in sorted({x[axis] for x in items}):
                    groups.append(
                        dict(
                            model=model,
                            arm=arm,
                            group=axis,
                            value=val,
                            **summaries([x for x in items if x[axis] == val]),
                        )
                    )
        for first, last in PAIRS:
            a, b = by_arm[first], by_arm[last]
            assert all(
                x["id"] == y["id"] and x["prompt_tokens"] == y["prompt_tokens"]
                for x, y in zip(a, b)
            )
            pairs.append(
                dict(
                    model=model,
                    source=first,
                    target=last,
                    **paired(a, b, rng),
                    holm_primary_p="",
                )
            )
            for axis in ("subject", "level"):
                for val in sorted({x[axis] for x in a}):
                    subpairs.append(
                        dict(
                            model=model,
                            source=first,
                            target=last,
                            group=axis,
                            value=val,
                            **paired(
                                [x for x in a if x[axis] == val],
                                [x for x in b if x[axis] == val],
                                rng,
                            ),
                        )
                    )
    primary = sorted(
        [x for x in pairs if (x["source"], x["target"]) in PAIRS[:2]],
        key=lambda x: x["exact_p"],
    )
    floor = 0.0
    for i, x in enumerate(primary):
        floor = max(floor, min(1.0, (len(primary) - i) * x["exact_p"]))
        x["holm_primary_p"] = floor
    for name, table in [
        ("quality", overview),
        ("paired", pairs),
        ("subgroups", groups),
        ("subgroup_pairs", subpairs),
        ("routes", routes),
        ("item_scores", all_items),
        ("routing_interaction", routing_interaction(all_items)),
    ]:
        write(out / (name + ".csv"), table)


def timings(out):
    table = []
    deltas = []
    rng = np.random.default_rng(5312)
    for model in ("fixed", "variable"):
        mdir = out / "timing" / model
        if not (mdir / "runtime.json").is_file():
            raise ValueError(f"Missing timing environment for {model}")
        for batch in (1, 8):
            raw = timing_records(mdir, f"b{batch}-g*.json", f"b{batch}.jsonl.gz", 10)
            assert [(r["batch"], r["group"]) for r in raw] == [
                (batch, i) for i in range(10)
            ]
            for arm in ARMS:
                times = [r["arms"][arm] for r in raw]
                table.append(
                    dict(
                        model=mdir.name,
                        batch=batch,
                        arm=arm,
                        groups=len(raw),
                        co_tenant_groups=sum(
                            bool(
                                r["other_gpu_processes_before"]
                                or r["other_gpu_processes_after"]
                            )
                            for r in raw
                        ),
                        prefill_ms=1000 * np.median([x["prefill_s"] for x in times]),
                        decode_ms_per_step=1000
                        * np.median([x["decode_s"] / 16 for x in times]),
                        total_s=np.median([x["total_s"] for x in times]),
                        decode_positions_s=np.median(
                            [x["decode_tokens_s"] for x in times]
                        ),
                        kv_mib=np.median(
                            [x["matched_attention_kv_bytes"] / 2**20 for x in times]
                        ),
                        peak_gib=np.median(
                            [x["peak_allocated_bytes"] / 2**30 for x in times]
                        ),
                    )
                )
                for ref in (
                    ["one"]
                    if arm in ("two", "three")
                    else ["three"]
                    if arm.startswith("reuse")
                    else []
                ):
                    ratios = np.array(
                        [
                            r["arms"][arm]["total_s"] / r["arms"][ref]["total_s"]
                            for r in raw
                        ]
                    )
                    ci = np.percentile(
                        np.median(rng.choice(ratios, (20000, len(ratios))), axis=1),
                        [2.5, 97.5],
                    )
                    deltas.append(
                        dict(
                            model=mdir.name,
                            batch=batch,
                            source=ref,
                            target=arm,
                            n=len(raw),
                            median_paired_time_ratio=np.median(ratios),
                            ci_lo=ci[0],
                            ci_hi=ci[1],
                        )
                    )
    if table:
        write(out / "hardware.csv", table)
        write(out / "hardware_pairs.csv", deltas)


def full_answer_cost(out, data):
    # Free answers stop independently. Pair all policies within a batch on the same
    # physical GPU and bootstrap batches, the smallest independent timing unit.
    gold = {r["unique_id"]: r["answer"] for r in data}
    rng = np.random.default_rng(12036)
    summary, ratios, batches = [], [], []
    for model in ("fixed", "variable"):
        raw = timing_records(
            out / "full_times" / model, "[0-9][0-9].json", "b10.jsonl.gz", 50
        )
        assert [(r["model"], r["batch"]) for r in raw] == [
            (model, i) for i in range(50)
        ]
        assert sorted(i for r in raw for i in r["ids"]) == sorted(gold)
        resamples = rng.integers(0, len(raw), (20000, len(raw)))
        measures = {}
        for arm in ARMS:
            old = {x["id"]: x["output_ids"] for x in raw_records(out, model, arm)}
            times, correct, identical = [], [], 0
            for group in raw:
                t = group["arms"][arm]
                elapsed = t["seconds"]
                success = 0
                for name, x in zip(group["ids"], t["outputs"], strict=True):
                    identical += int(x["output_ids"] == old[name])
                    if x["stop"] == "box" and x["answer"].strip():
                        _, ok = grade(
                            "math500", r"\boxed{" + x["answer"] + "}", gold[name], False
                        )
                        success += int(ok)
                times.append(elapsed)
                correct.append(success)
                batches.append(
                    dict(
                        model=model,
                        arm=arm,
                        batch=group["batch"],
                        gpu=group["gpu"],
                        seconds=elapsed,
                        correct=success,
                    )
                )
            tt = np.asarray(times)
            cc = np.asarray(correct)
            time_boot = tt[resamples].sum(1)
            correct_boot = cc[resamples].sum(1)
            cost_boot = time_boot / np.maximum(1, correct_boot)
            nt = tt.sum()
            nc = cc.sum()
            cost = nt / nc
            measures[arm] = (nt, cost, time_boot, cost_boot)
            summary.append(
                dict(
                    model=model,
                    arm=arm,
                    questions=500,
                    batches=50,
                    correct=nc,
                    identical_token_sequences=identical,
                    total_s=nt,
                    seconds_per_question=nt / 500,
                    questions_per_s=500 / nt,
                    seconds_per_correct=cost,
                    cost_ci_lo=np.percentile(cost_boot, 2.5),
                    cost_ci_hi=np.percentile(cost_boot, 97.5),
                    co_tenant_batches=sum(
                        bool(
                            x["other_gpu_processes_before"]
                            or x["other_gpu_processes_after"]
                        )
                        for x in raw
                    ),
                )
            )
        for source, target in PAIRS:
            t1, c1, bt1, bc1 = measures[source]
            t2, c2, bt2, bc2 = measures[target]
            ti = np.percentile(bt2 / bt1, [2.5, 97.5])
            ci = np.percentile(bc2 / bc1, [2.5, 97.5])
            ratios.append(
                dict(
                    model=model,
                    source=source,
                    target=target,
                    time_ratio=t2 / t1,
                    time_ci_lo=ti[0],
                    time_ci_hi=ti[1],
                    cost_per_correct_ratio=c2 / c1,
                    cost_ci_lo=ci[0],
                    cost_ci_hi=ci[1],
                )
            )
    for name, tab in [
        ("full_cost", summary),
        ("full_cost_pairs", ratios),
        ("full_cost_batches", batches),
    ]:
        write(out / (name + ".csv"), tab)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--timing-only", action="store_true")
    mode.add_argument("--quality-only", action="store_true")
    mode.add_argument("--full-cost-only", action="store_true")
    a = p.parse_args()
    protocol = Path(__file__).resolve().parent / "results/inkling_moe/protocol.json"
    assert (
        hashlib.sha256(a.data.read_bytes()).hexdigest()
        == json.loads(protocol.read_text())["sha256"]
    )
    data = [json.loads(x) for x in a.data.read_text().splitlines()]
    if a.quality_only:
        score(a.out, data)
    elif a.timing_only:
        timings(a.out)
    elif a.full_cost_only:
        full_answer_cost(a.out, data)
    else:
        score(a.out, data)
        timings(a.out)
        full_answer_cost(a.out, data)
