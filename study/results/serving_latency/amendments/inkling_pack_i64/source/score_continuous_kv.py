"""Audit saturated request streams, grade matched outputs and draw Section 6.1."""

import argparse
import csv
import json
import random
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from plot_infra_cost import paired_bounds
from score_batch_kv import NAMES

ROOT = Path(__file__).resolve().parent
ARMS = ("full", "shared_common", "shared")
GIB = 2**30


def load(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stats(rows):
    seconds = sum(w["seconds"] for w in rows)
    tokens = sum(w["output"] for w in rows)
    completed = sum(w["completed"] for w in rows)
    return dict(
        seconds=seconds,
        output=tokens,
        completed=completed,
        tokens_per_s=tokens / seconds,
        requests_per_s=completed / seconds,
        mean_completed_length=sum(w["completed_tokens"] for w in rows) / completed,
        cap_fraction=sum(w["hit_cap"] for w in rows) / completed,
        prefill_fraction=sum(w["prefill_seconds"] for w in rows) / seconds,
    )


def audit_trial(trial, budget_gib=4):
    b, ticks, queue = trial["batch"], trial["steps_per_window"], trial["queue"]
    assert ticks == 128 and trial["warmup_windows"] == 1 and len(trial["windows"]) == 4
    assert len(queue) == len(set(queue)) == 64
    assert (
        trial["kv_budget"] == budget_gib * GIB and trial["process_limit"] == 120 * GIB
    )
    kv = trial["kv_bytes"]
    assert (
        kv <= trial["kv_budget"] and kv <= trial["peak_bytes"] <= trial["process_limit"]
    )
    assert kv % b == 0 and (
        trial["arm"] == "shared_common" or kv + kv // b > trial["kv_budget"]
    )
    last_slots = None
    windows = []
    for idx, w in enumerate(trial["windows"]):
        begin, end = w["start_slots"], w["end_slots"]
        assert last_slots is None or begin == last_slots
        last_slots = end
        a, z = [{k for k, _ in slots} for slots in (begin, end)]
        assert len(begin) == len(end) == len(a) == len(z) == b
        assert all(0 < n < trial["cap"] for _, n in begin + end)
        done = w["finished"]
        done_ids = {r["serial"] for r in done}
        assert len(done_ids) == len(done) == w["completed"] == sum(w["refill_counts"])
        assert z.isdisjoint(done_ids)
        assert a | set(range(max(a) + 1, max(z) + 1)) == z | done_ids
        assert len(w["refill_counts"]) == ticks and all(
            n >= 0 for n in w["refill_counts"]
        )
        assert w["decode_tokens"] == ticks * b and w["output"] == ticks * b + len(done)
        finished_tokens = sum(len(r["output"]) for r in done)
        assert w["output"] == finished_tokens + sum(n for _, n in end) - sum(
            n for _, n in begin
        )
        for r in done:
            assert r["item"] == queue[r["serial"] % len(queue)]
            assert 0 < len(r["output"]) <= trial["cap"] and r["reason"] in (
                "eos",
                "boundary",
                "limit",
            )
            assert r["reason"] != "limit" or len(r["output"]) == trial["cap"]
        assert w["seconds"] >= w["prefill_seconds"] + w["decode_seconds"] > 0
        if idx == 0:
            assert a.isdisjoint(z)
        windows.append(
            dict(
                model=trial["model"],
                rep=trial["rep"],
                arm=trial["arm"],
                window=idx,
                warmup=int(idx == 0),
                batch=b,
                ticks=ticks,
                seconds=w["seconds"],
                output=w["output"],
                completed=len(done),
                decode_tokens=w["decode_tokens"],
                decode_seconds=w["decode_seconds"],
                prefill_seconds=w["prefill_seconds"],
                completed_tokens=finished_tokens,
                hit_cap=sum(r["reason"] == "limit" for r in done),
            )
        )
    return windows


def timing(dest, model, budget_gib=4):
    trials, windows = [], []
    queues = {}
    profiles = {}
    two_runs = {}
    for arm in ARMS:
        for rep in (0, 1):
            trial = load(dest / f"{model}-{rep}-{arm}.json")
            assert (model, rep, arm) == (trial["model"], trial["rep"], trial["arm"])
            assert queues.setdefault(rep, trial["queue"]) == trial["queue"]
            profile = {
                k: trial[k]
                for k in ("gpu", "depth", "source", "batch", "cap", "width", "kv_bytes")
            }
            assert profiles.setdefault(arm, profile) == profile
            ww = audit_trial(trial, budget_gib)
            windows.extend(ww)
            tp = stats(ww[1:])
            two_runs[arm, rep] = tp["tokens_per_s"]
            trials.append(
                dict(
                    model=model,
                    rep=rep,
                    arm=arm,
                    **profile,
                    peak_allocated_gib=trial["peak_bytes"] / GIB,
                    **tp,
                )
            )
    assert set(queues[0]).isdisjoint(queues[1])
    manifest = load(ROOT / "results/terminal_kv/gsm128/protocol.json")
    ids = manifest["inherited"] + manifest["additional"]
    perm = random.Random(61101).sample(ids, len(ids))
    assert queues == {0: perm[:64], 1: random.Random(61102).sample(perm[64:], 64)}
    for k in ("gpu", "depth", "cap", "width"):
        assert len({p[k] for p in profiles.values()}) == 1
    assert (
        profiles["full"]["source"] is None
        and profiles["shared"]["source"] == profiles["shared_common"]["source"]
    )
    assert (
        profiles["full"]["batch"]
        == profiles["shared_common"]["batch"]
        < profiles["shared"]["batch"]
    )
    assert (
        len(
            {
                profiles[k]["kv_bytes"] // profiles[k]["batch"]
                for k in ("shared", "shared_common")
            }
        )
        == 1
    )
    merged = {
        arm: stats([w for w in windows if w["arm"] == arm and not w["warmup"]])
        for arm in ARMS
    }
    summary = dict(
        model=model,
        gpu=profiles["full"]["gpu"],
        full_batch=profiles["full"]["batch"],
        shared_batch=profiles["shared"]["batch"],
    )
    for arm, values in merged.items():
        for field in (
            "tokens_per_s",
            "requests_per_s",
            "mean_completed_length",
            "cap_fraction",
            "prefill_fraction",
            "completed",
        ):
            summary[f"{arm}_{field}"] = values[field]
    for arm in ("shared_common", "shared"):
        summary[f"{arm}_token_ratio"] = (
            merged[arm]["tokens_per_s"] / merged["full"]["tokens_per_s"]
        )
        summary[f"{arm}_request_ratio"] = (
            merged[arm]["requests_per_s"] / merged["full"]["requests_per_s"]
        )
        for rep in (0, 1):
            summary[f"{arm}_rep{rep}_token_ratio"] = (
                two_runs[arm, rep] / two_runs["full", rep]
            )
    return summary, trials, windows


def grade(dest, model, weights_root, held, dataset, archived):
    if weights_root:
        from kv_rounds import score, stop_reason
        from tokenizers import Tokenizer

        path = weights_root / model
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        eos = {1} if model == "parcae-770m" else set()
        for filename in ("config.json", "generation_config.json"):
            if (path / filename).is_file():
                v = load(path / filename).get("eos_token_id")
                if v is not None:
                    eos.update(v if isinstance(v, list) else [v])
    answers, scores = [], []
    for arm in ("full", "shared"):
        raw = load(dest / f"{model}-quality-{arm}.json")
        trial = load(dest / f"{model}-0-{arm}.json")
        for k in (
            "model",
            "arm",
            "gpu",
            "batch",
            "cap",
            "width",
            "depth",
            "kv_bytes",
            "source",
        ):
            assert raw[k] == trial[k]
        assert raw["peak_bytes"] <= trial["process_limit"]
        assert [r["item"] for r in raw["finished"]] == held
        correct = []
        for serial, r in enumerate(raw["finished"]):
            item, ids = r["item"], r["output"]
            assert serial == r["serial"] and 0 < len(ids) <= raw["cap"]
            gold = dataset[item]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            if weights_root:
                assert all(
                    not stop_reason(tok, ids[:n], eos) for n in range(1, len(ids))
                )
                reason = stop_reason(tok, ids, eos)
                assert reason == r["reason"] or (
                    reason is None and r["reason"] == "limit" and len(ids) == raw["cap"]
                )
                value = score(tok.decode(ids, skip_special_tokens=False), r["reason"])
            else:
                value = archived[model, arm, item]["answer"] or None
            good = int(value is not None and Decimal(value) == Decimal(gold))
            answers.append(
                dict(
                    model=model,
                    arm=arm,
                    item=item,
                    serial=serial,
                    output_tokens=len(ids),
                    reason=r["reason"],
                    answer=value,
                    gold=gold,
                    correct=good,
                )
            )
            correct.append(good)
        scores.append(correct)
    pairs = list(zip(*scores))
    gained, lost = pairs.count((0, 1)), pairs.count((1, 0))
    lo, hi = paired_bounds(gained, lost, len(held))
    return dict(
        model=model,
        questions=len(held),
        full_correct=sum(scores[0]),
        shared_correct=sum(scores[1]),
        gained=gained,
        lost=lost,
        delta_pp=100 * (gained - lost) / len(held),
        lo95=lo,
        hi95=hi,
    ), answers


def plot(dest, summary):
    plt.rcParams.update(
        {
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(3.35, 2.85))
    ax.axvline(1, color="#666666", linewidth=1, linestyle="--", zorder=0)
    for arm, label, color, marker, dy in (
        ("shared_common", "Shared KV at full-KV concurrency", "#225573", "o", -0.15),
        ("shared", "Shared KV at its own KV limit", "#AD4D17", "D", 0.15),
    ):
        for i, r in enumerate(summary):
            y = i + dy
            repeats = [r[f"{arm}_rep{k}_token_ratio"] for k in (0, 1)]
            ax.plot(
                [min(repeats), max(repeats)],
                [y, y],
                color=color,
                lw=1.8,
                solid_capstyle="round",
            )
            ax.plot(
                r[f"{arm}_token_ratio"],
                y,
                color=color,
                marker=marker,
                ms=4.8,
                ls="none",
                label=label if i == 0 else None,
            )
    ax.set_yticks(range(len(summary)), [NAMES[r["model"]] for r in summary])
    ax.set_ylim(len(summary) - 0.5, -0.5)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.grid(axis="x", color="#dedede", linewidth=0.6, zorder=0)
    ax.set_xlabel("Output tokens/s relative to full KV (×)", fontsize=8.5)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.42, 1.025),
        frameon=False,
        fontsize=8,
        ncol=1,
        handletextpad=0.4,
        borderaxespad=0,
        labelspacing=0.3,
    )
    fig.subplots_adjust(left=0.315, right=0.96, bottom=0.16, top=0.82)
    fig.savefig(dest / "continuous_kv.pdf")
    fig.savefig(dest / "continuous_kv.png", dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/continuous_kv")
    ap.add_argument(
        "--models-dir", type=Path, help="Decode and regrade the archived emitted IDs."
    )
    args = ap.parse_args()
    dest = args.out
    held = load(ROOT / "results/batch_kv/confirmation_ids.json")
    dataset = [
        json.loads(s) for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    archived = {}
    if not args.models_dir:
        with (dest / "answers.csv").open() as f:
            archived = {
                (r["model"], r["arm"], int(r["item"])): r for r in csv.DictReader(f)
            }
    summary, trials, windows, accuracy, answers = [], [], [], [], []
    for model in NAMES:
        s, t, w = timing(dest, model)
        q, a = grade(dest, model, args.models_dir, held, dataset, archived)
        summary.append(s)
        trials.extend(t)
        windows.extend(w)
        accuracy.append(q)
        answers.extend(a)
    for name, rows in (
        ("summary", summary),
        ("trials", trials),
        ("windows", windows),
        ("accuracy", accuracy),
        ("answers", answers),
    ):
        write_csv(dest / f"{name}.csv", rows)
    plot(dest, summary)
    if (dest / "wide").is_dir():
        wide, wt, ww = timing(dest / "wide", "ouro-1.4b", 32)
        for name, rows in (("summary", [wide]), ("trials", wt), ("windows", ww)):
            write_csv(dest / "wide" / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
