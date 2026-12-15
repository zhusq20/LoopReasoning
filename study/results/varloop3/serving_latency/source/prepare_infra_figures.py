"""Build the seven-checkpoint figures from paired decode records and scored solutions."""

import hashlib
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from score_draft_depth import read, summarize

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "infra_figures"
DRAFT = RESULTS / "draft_depth"
MATH = RESULTS / "math_draft_transfer"
TERMINAL = RESULTS / "terminal_kv"
NAMES = {
    "parcae-770m": ("Parcae 770M", "parcae"),
    "huginn-0125": ("Huginn", "huginn"),
    "dory1.0-4b-bf16": ("Dory 4B", "dory"),
    "ouro-1.4b": ("Ouro 1.4B", "ourosmall"),
    "ouro-2.6b": ("Ouro 2.6B", "ourolarge"),
    "inkling-2-mini": ("Inkling 2 Mini", "fixedink"),
    "tml-d24-varloop-research": ("TML-d24-varloop-research", "varink"),
}


def interval(row, metric, lower, upper):
    x = row[metric]
    assert (
        np.isfinite([lower, x, upper]).all()
        and lower <= x + 1e-10
        and x <= upper + 1e-10
    )
    row[metric + "_minus"] = max(0, x - lower)
    row[metric + "_plus"] = max(0, upper - x)


def save(name, rows):
    assert {v["model"] for v in rows} == set(NAMES) and len(rows) == len(NAMES)
    pd.DataFrame(rows).to_csv(OUT / name, index=False, float_format="%.9g")


def read_shards(directory, pattern, ids):
    rows = [r for f in sorted(directory.glob(pattern)) for r in read(f)]
    assert len(rows) == len(ids) == len(set(ids)) and {r["id"] for r in rows} == set(
        ids
    ), (directory, pattern, len(rows))
    return sorted(rows, key=lambda r: ids.index(r["id"]))


def spec_table(corpus, ids):
    rows = []
    for m, (name, color) in NAMES.items():
        sel = json.loads((DRAFT / f"single-{m}-decode-selection.json").read_text())
        assert (
            hashlib.sha256(
                (DRAFT / f"single-{m}-calibration.jsonl").read_bytes()
            ).hexdigest()
            == sel["cal_sha256"]
        )
        key = str(sel["selected"])
        if corpus == "gsm":
            observations = read_shards(DRAFT, f"single-{m}-test.jsonl", ids)
        else:
            observations = read_shards(MATH, f"single-{m}-math-*.jsonl", ids)
        trajectories = read_shards(OUT / "decode_states", f"{m}-{corpus}.jsonl", ids)
        movement = []
        for r, t in zip(observations, trajectories, strict=True):
            assert (
                r["model"] == t["model"] == m
                and r["target"] == t["depth"] == sel["target"]
            )
            assert t["corpus"] == corpus and t["prompt_sha256"] == r["prompt_sha256"]
            assert t["token_ids"] == r["arms"]["0"]["tokens"][1:]
            delta = t["relative_update_pct"]
            assert len(delta) == 23 and np.isfinite(delta).all() and min(delta) >= 0
            movement.append(np.mean(delta))
        obs = [
            {**r, "arms": {k: r["arms"][k] for k in ("0", key)}} for r in observations
        ]
        base, estimate = summarize("single", m, "fixed_window", obs, "0", key)
        assert (
            len(ids) == 32
            and base["gamma"] == 1
            and estimate["generated_after_prefill"] == 736
        )
        hits = np.array([r["arms"][key]["accepted"] for r in obs])
        proposed = np.array([r["arms"][key]["proposed"] for r in obs])
        ix = np.random.default_rng(15602).integers(len(ids), size=(5000, len(ids)))
        acc_ci = np.quantile(
            100 * hits[ix].sum(1) / proposed[ix].sum(1), [0.025, 0.975]
        )
        move_ci = np.quantile(np.asarray(movement)[ix].mean(1), [0.025, 0.975])
        move = np.mean(movement)
        row = dict(
            model=m,
            name=name,
            color=color,
            depth_label=f"{name} ({key}/{sel['target']})",
            draft=int(key),
            verify=sel["target"],
            move=move,
            log_move=np.log1p(move),
            accepted=int(hits.sum()),
            proposed=int(proposed.sum()),
            accept=estimate["accept"],
            gamma=estimate["gamma"],
            speed=estimate["speed"],
            steps=estimate["steps"],
            post_prefill_tokens=736,
            ar_decode_s=base["decode_s"],
            draft_decode_s=estimate["decode_s"],
            identical=estimate["identical"],
        )
        interval(row, "move", *move_ci)
        interval(row, "log_move", *np.log1p(move_ci))
        interval(row, "accept", *acc_ci)
        interval(row, "gamma", estimate["gamma_lo"], estimate["gamma_hi"])
        interval(row, "speed", estimate["lo"], estimate["hi"])
        rows.append(row)
    return rows


def wilson(p, n):
    z = norm.ppf(0.975)
    center = p + z * z / (2 * n)
    margin = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * np.clip(
        np.array([center - margin, center + margin]) / (1 + z * z / n), 0, 1
    )


def kv_table(order, target):
    protocol = json.loads((TERMINAL / "gsm128/protocol.json").read_text())
    qpath = RESULTS.parent / "data/gsm8k_test.jsonl"
    assert hashlib.sha256(qpath.read_bytes()).hexdigest() == protocol["dataset_sha256"]
    dataset = read(qpath)
    ids = protocol["inherited"] + protocol["additional"]
    assert len(ids) == len(set(ids)) == 128 and protocol["target"] == target
    rows = []
    for m in order:
        name, color = NAMES[m]
        wiki = read_shards(TERMINAL, f"wiki-{m}-*.jsonl", list(range(4)))
        gsm = read_shards(TERMINAL, f"gsm-{m}-*.jsonl", protocol["inherited"])
        gsm += read_shards(
            TERMINAL / "gsm128", f"gsm-{m}-*.jsonl", protocol["additional"]
        )
        assert all(r["R"] == target[m] and r["model"] == m for r in gsm + wiki)
        row = dict(
            model=m,
            name=name,
            color=color,
            verify=target[m],
            n_questions=len(ids),
            wiki_passages=len(wiki),
        )
        targets = np.array([r["ref"][1:] for r in wiki])
        assert targets.shape == (4, 511) and all(
            r["prompt_tokens"] == 1024 for r in wiki
        )
        correct = {}
        picks = {}
        for layout in ("full", "terminal"):
            hits = []
            for r in gsm:
                assert (
                    r["mode"] == "gsm"
                    and r["arms"]["full"]["first"] == r["arms"]["terminal"]["first"]
                )
                gold = Decimal(
                    dataset[r["id"]]["answer"]
                    .rsplit("####", 1)[1]
                    .strip()
                    .replace(",", "")
                )
                a = r["arms"][layout]
                assert (
                    gold == Decimal(r["gold"])
                    and 0 < len(a["tokens"]) <= protocol["limit"]
                )
                hit = a["answer"] is not None and Decimal(a["answer"]) == gold
                assert hit == a["correct"]
                hits.append(hit)
            correct[layout] = np.array(hits, dtype=int)
            rate = np.mean(hits)
            row[layout + "_correct"] = sum(hits)
            row[layout + "_accuracy"] = 100 * rate
            interval(row, layout + "_accuracy", *wilson(rate, len(hits)))
            picks[layout] = np.array([r["arms"][layout]["picks"] for r in wiki])
            assert picks[layout].shape == targets.shape
            row[layout + "_top1"] = 100 * np.mean(picks[layout] == targets)
            row[layout + "_ppl"] = np.exp(
                np.mean([r["arms"][layout]["nll"] for r in wiki])
            )
            memory = [r["arms"][layout]["kv_bytes"] for r in wiki]
            assert len(set(memory)) == 1
            row[layout + "_mib"] = memory[0] / 2**20
        delta = correct["terminal"] - correct["full"]
        row["delta_pp"] = 100 * delta.mean()
        ix = np.random.default_rng(3404).integers(len(ids), size=(5000, len(ids)))
        row["delta_lo"], row["delta_hi"] = 100 * np.quantile(
            delta[ix].mean(1), [0.025, 0.975]
        )
        row["fix"], row["harm"] = (int((delta == v).sum()) for v in (1, -1))
        row["kv_saved"] = 100 * (1 - row["terminal_mib"] / row["full_mib"])
        row["agreement"] = 100 * np.mean(picks["full"] == picks["terminal"])
        y = len(order) - order.index(m) - 1
        row.update(y=y, upper_lane=y + 0.21, lower_lane=y - 0.21)
        rows.append(row)
    save("kv.csv", rows)


def write_spec_tables(gsm):
    math = json.loads((MATH / "protocol.json").read_text())
    assert set(gsm["calibration"]).isdisjoint(gsm["test"])
    sets = [
        spec_table("gsm", gsm["test"]),
        spec_table("math", [row["id"] for row in math["items"][:-1]]),
    ]
    order = list(NAMES)
    for rows, corpus, offset in zip(sets, ("gsm", "math"), (0.21, -0.21), strict=True):
        rows.sort(key=lambda r: order.index(r["model"]))
        for i, row in enumerate(rows):
            row["y"] = len(order) - i - 1
            row["lane"] = row["y"] + offset
        save(f"spec_{corpus}.csv", rows)
    return order


def partitioned_table(order, target):
    protocol = json.loads((TERMINAL / "gsm128/protocol.json").read_text())
    ids = protocol["inherited"] + protocol["additional"]
    samples = np.random.default_rng(3404).integers(len(ids), size=(10000, len(ids)))
    layouts = ("full", "generated", "prompt", "both")
    table, plotting = [], []
    for y, model in enumerate(order):
        rows = read_shards(TERMINAL / "partitioned", f"{model}-*.jsonl", ids)
        original = read_shards(TERMINAL, f"gsm-{model}-*.jsonl", protocol["inherited"])
        original += read_shards(
            TERMINAL / "gsm128", f"gsm-{model}-*.jsonl", protocol["additional"]
        )
        allocated = read_shards(
            TERMINAL / "partitioned", f"allocator-{model}.jsonl", ids
        )
        name, color = NAMES[model]
        plot = dict(model=model, name=name, color=color, y=6 - y)
        mem = {
            k: np.array([r["arms"]["full"][k + "_bytes"] for r in rows])
            for k in ("live", "exact", "matched", "reserve")
        }
        mem["cuda"] = np.array([r["cuda_bytes"]["full"] for r in allocated])
        per_loop = np.array([r["arms"]["full"]["correct"] for r in rows], dtype=int)
        for offset, layout in zip((0.32, 0.105, -0.105, -0.32), layouts, strict=True):
            correct = []
            amounts = {k: [] for k in mem}
            lengths = []
            for r, old, allocation in zip(rows, original, allocated, strict=True):
                assert allocation["model"] == model and allocation["id"] == r["id"]
                size = allocation["cuda_bytes"][layout]
                assert size >= r["arms"][layout]["live_bytes"]
                amounts["cuda"].append(size)
                assert all(
                    r[k] == old[k]
                    for k in ("model", "id", "R", "gold", "prompt_sha", "prompt_tokens")
                )
                p = r["prompt_tokens"]
                arm = r["arms"][layout]
                used = len(arm["tokens"]) - 1
                assert (
                    0 <= used < 256
                    and set(r["arms"]) == set(layouts)
                    and r["R"] == target[model]
                )
                assert arm["tokens"][0] == old["arms"]["full"]["first"]
                if layout in ("full", "both"):
                    ref = old["arms"]["full" if layout == "full" else "terminal"]
                    assert all(
                        arm[k] == ref[k]
                        for k in ("tokens", "correct", "answer", "reason")
                    )
                    assert arm["reserve_bytes"] == ref["kv_bytes"]
                hit = arm["answer"] is not None and Decimal(arm["answer"]) == Decimal(
                    r["gold"]
                )
                assert hit == arm["correct"]
                correct.append(hit)
                lengths.append(used + 1)
                # Independently check every measured GPU storage size from the two archived endpoints.
                rates = {
                    k: old["arms"][k]["kv_bytes"] // (p + 256)
                    for k in ("full", "terminal")
                }
                assert all(
                    rates[k] * (p + 256) == old["arms"][k]["kv_bytes"] for k in rates
                )
                b_prompt = rates["terminal" if layout in ("both", "prompt") else "full"]
                b_tail = rates[
                    "terminal" if layout in ("both", "generated") else "full"
                ]
                for k, n in [
                    ("live", (used + 15) // 16 * 16),
                    ("exact", used),
                    ("matched", len(old["arms"]["full"]["tokens"]) - 1),
                    ("reserve", 256),
                ]:
                    size = arm[k + "_bytes"]
                    assert size == p * b_prompt + n * b_tail
                    amounts[k].append(size)
            acc = np.mean(correct)
            delta = 100 * (np.array(correct, dtype=int) - per_loop)
            row = dict(
                model=model,
                name=name,
                depth=target[model],
                layout=layout,
                questions=len(rows),
                accuracy=100 * acc,
                delta_pp=delta.mean(),
                fixed_wrong=int((delta > 0).sum()),
                lost_correct=int((delta < 0).sum()),
                mean_prompt_tokens=np.mean([r["prompt_tokens"] for r in rows]),
                mean_output_tokens=np.mean(lengths),
                cap_pct=100
                * np.mean([r["arms"][layout]["reason"] == "limit" for r in rows]),
                missing_answer_pct=100
                * np.mean([r["arms"][layout]["answer"] is None for r in rows]),
            )
            row["accuracy_lo"], row["accuracy_hi"] = wilson(acc, len(rows))
            row["delta_lo"], row["delta_hi"] = np.quantile(
                delta[samples].mean(axis=1), [0.025, 0.975]
            )
            for k, sizes in amounts.items():
                saving = 100 * (1 - np.asarray(sizes) / mem[k])
                row[k + "_mib"] = np.mean(sizes) / 2**20
                row[k + "_saved_pct"] = saving.mean()
                row[k + "_saved_lo"], row[k + "_saved_hi"] = np.quantile(
                    saving[samples].mean(axis=1), [0.025, 0.975]
                )
            plot[layout + "_lane"] = 6 - y + offset
            for key, low, high, label in [
                ("accuracy", "accuracy_lo", "accuracy_hi", "acc"),
                ("cuda_saved_pct", "cuda_saved_lo", "cuda_saved_hi", "mem"),
            ]:
                col = layout + "_" + label
                plot[col] = row[key]
                interval(plot, col, row[low], row[high])
            table.append(row)
        plotting.append(plot)
    pd.DataFrame(table).to_csv(
        OUT / "kv_partitions.csv", index=False, float_format="%.9g"
    )
    save("kv_plot.csv", plotting)


if __name__ == "__main__":
    gsm = json.loads((DRAFT / "protocol.json").read_text())
    order = write_spec_tables(gsm)
    kv_table(order, gsm["target"])
    partitioned_table(order, gsm["target"])
