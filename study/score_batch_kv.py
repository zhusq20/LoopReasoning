"""Audit the raw paired GPU records, tabulate results, and render Section 6.1."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from plot_infra_cost import paired_bounds

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "results/batch_kv"
NAMES = {
    "ouro-1.4b": "Ouro 1.4B",
    "ouro-2.6b": "Ouro 2.6B",
    "huginn-0125": "Huginn",
    "parcae-770m": "Parcae 770M",
    "dory1.0-4b-bf16": "Dory 4B",
    "inkling-2-mini": "Inkling fixed",
    "tml-d24-varloop-research": "Inkling variable",
}
COLORS = ("#185477", "#a84216")


def table(name, rows):
    with (DEST / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def throughput(rows):
    return sum(r["timed_tokens"] for r in rows) / sum(r["decode_s"] for r in rows)


def end_to_end(rows):
    return sum(r["batch"] * r["cap"] for r in rows) / sum(r["seconds"] for r in rows)


def summarize(model, ids, confirm):
    rows = [json.loads(s) for s in (DEST / f"{model}.jsonl").read_text().splitlines()]
    by_key = {r["key"]: r for r in rows}
    assert len(by_key) == len(rows)
    assert {r["model"] for r in rows} == {model} and len({r["gpu"] for r in rows}) == 1
    source = rows[0]["donor"]
    assert (
        by_key["mirror"]["max_error"] == 0 and by_key["mirror"]["logit_vectors"] == 12
    )
    shape = {s: by_key[f"gate-{s}"] for s in (None, source)}
    assert shape[None]["prompt_bytes"] == shape[source]["prompt_bytes"]
    timed = [r for r in rows if r["key"].startswith("time-")]
    held = [r for r in rows if r["key"].startswith("confirm-")]
    for r in timed + held:
        assert r["seconds"] > r["decode_s"] > 0
        assert r["peak_bytes"] <= r["total_limit"] and r["kv_bytes"] <= r["kv_limit"]
        assert r["timed_tokens"] == r["batch"] * (r["cap"] - 1)
        assert all(len(seq) == r["cap"] for seq in r["output"])
        assert len(r["items"]) == len(set(r["items"])) == len(r["output"]) == r["batch"]
    first_choices = {}
    for row in rows:
        if "first" not in row:
            continue
        for item, token in zip(row["items"], row["first"], strict=True):
            assert first_choices.setdefault(item, token) == token
    points, summary = [], []
    for cap in (32, 128):
        bound = {
            s: g["kv_limit"]
            // (g["prompt_bytes"] + cap * g["generated_bytes_per_position"])
            for s, g in shape.items()
        }
        grid = sorted({1, 2, 4, 8, 16, 32, 64, *bound.values()})
        for s in (None, source):
            layout = "full" if s is None else "shared"
            selected = []
            for b in (v for v in grid if v <= bound[s]):
                runs = [by_key[f"time-{cap}-{b}-{rep}-{s}"] for rep in (0, 1)]
                for rep, r in enumerate(runs):
                    assert r["items"] == [
                        ids[(k + rep * 61) % len(ids)] for k in range(b)
                    ]
                tps = throughput(runs)
                p = dict(
                    model=model,
                    layout=layout,
                    source=s,
                    output_tokens=cap,
                    batch=b,
                    decode_tps=tps,
                    e2e_tps=end_to_end(runs),
                    replicate_1_tps=throughput(runs[:1]),
                    replicate_2_tps=throughput(runs[1:]),
                    kv_mib=runs[0]["kv_bytes"] / 2**20,
                    generated_kv_mib=runs[0]["generated_kv_bytes"] / 2**20,
                    peak_allocated_mib=max(r["peak_bytes"] for r in runs) / 2**20,
                )
                points.append(p)
                selected.append(p)
            best = max(selected, key=lambda x: x["decode_tps"])
            summary.append(
                dict(
                    model=model,
                    layout=layout,
                    source=s,
                    output_tokens=cap,
                    max_batch=bound[s],
                    best_batch=best["batch"],
                    best_decode_tps=best["decode_tps"],
                    best_decode_batch_e2e_tps=best["e2e_tps"],
                )
            )
    q = {}
    for s in (None, source):
        arms = [r for r in rows if r["key"].startswith("quality-") and r["source"] == s]
        q[s] = {a["item"]: a for r in arms for a in r["answers"]}
        assert list(q[s]) == ids[:32] and sum(len(r["answers"]) for r in arms) == 32
        for r in arms:
            assert (
                r["peak_bytes"] <= r["total_limit"] and r["kv_bytes"] <= r["kv_limit"]
            )
            for answer in r["answers"]:
                assert 1 <= len(answer["tokens"]) <= 256
                assert answer["correct"] == (
                    answer["answer"] is not None
                    and Decimal(answer["answer"]) == Decimal(answer["gold"])
                )
                assert answer["tokens"][0] == first_choices[answer["item"]]

    counts = [sum(a["correct"] for a in q[s].values()) for s in (None, source)]
    gained = sum(q[source][i]["correct"] and not q[None][i]["correct"] for i in q[None])
    lost = sum(q[None][i]["correct"] and not q[source][i]["correct"] for i in q[None])
    lo, hi = paired_bounds(gained, lost, 32)
    qa = dict(
        model=model,
        depth=rows[0]["depth"],
        source=source,
        batch=max(r["batch"] for r in rows if r["key"].startswith("quality-")),
        questions=32,
        full_correct=counts[0],
        shared_correct=counts[1],
        gained=gained,
        lost=lost,
        delta_pp=100 * (gained - lost) / 32,
        lo95=lo,
        hi95=hi,
    )
    hr = {}
    for s in (None, source):
        runs = [r for r in held if r["source"] == s]
        assert [i for r in runs for i in r["items"]] == confirm
        assert len({r["selected_batch"] for r in runs}) == 1
        best = next(
            a for a in summary if a["output_tokens"] == 128 and a["source"] == s
        )
        assert runs[0]["selected_batch"] == best["best_batch"]
        hr[s] = dict(
            tps=throughput(runs),
            e2e=end_to_end(runs),
            batches=len(runs),
            last_batch=runs[-1]["batch"],
        )
    confirm_row = dict(
        model=model,
        questions=len(confirm),
        output_tokens_per_question=128,
        full_batches=hr[None]["batches"],
        shared_batches=hr[source]["batches"],
        full_final_batch=hr[None]["last_batch"],
        shared_final_batch=hr[source]["last_batch"],
        full_decode_tps=hr[None]["tps"],
        shared_decode_tps=hr[source]["tps"],
        decode_ratio=hr[source]["tps"] / hr[None]["tps"],
        full_e2e_tps=hr[None]["e2e"],
        shared_e2e_tps=hr[source]["e2e"],
        e2e_ratio=hr[source]["e2e"] / hr[None]["e2e"],
    )
    return points, summary, qa, confirm_row


def grade_confirm(model, weights_root):
    from kv_rounds import score, stop_reason
    from tokenizers import Tokenizer

    path = weights_root / model
    tk = Tokenizer.from_file(str(path / "tokenizer.json"))
    eos = {1} if model == "parcae-770m" else set()
    for name in ("config.json", "generation_config.json"):
        if (path / name).exists():
            value = json.loads((path / name).read_text()).get("eos_token_id")
            if value is not None:
                eos.update(value if isinstance(value, list) else [value])
    dataset = [
        json.loads(s) for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    answers = []
    for line in (DEST / f"{model}.jsonl").read_text().splitlines():
        row = json.loads(line)
        if not row["key"].startswith("confirm-"):
            continue
        for i, words in zip(row["items"], row["output"]):
            for n in range(1, len(words) + 1):
                reason = stop_reason(tk, words[:n], eos)
                if reason:
                    break
            reason = reason or "limit"
            answer = score(tk.decode(words[:n], skip_special_tokens=False), reason)
            gold = dataset[i]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            answers.append(
                dict(
                    model=model,
                    layout="full" if row["source"] is None else "shared",
                    item=i,
                    batch=row["batch"],
                    stop_position=n,
                    reason=reason,
                    answer=answer,
                    gold=gold,
                    correct=int(
                        answer is not None and Decimal(answer) == Decimal(gold)
                    ),
                )
            )
    return answers


def confirm_quality(model, graded, confirm):
    arms = []
    for layout in ("full", "shared"):
        items = {
            int(a["item"]): a
            for a in graded
            if a["model"] == model and a["layout"] == layout
        }
        assert list(items) == confirm
        arms.append(items)
    pairs = [(int(arms[0][i]["correct"]), int(arms[1][i]["correct"])) for i in confirm]
    gains, losses = pairs.count((0, 1)), pairs.count((1, 0))
    low, high = paired_bounds(gains, losses, len(confirm))
    return dict(
        model=model,
        questions=len(confirm),
        full_correct=sum(x for x, _ in pairs),
        shared_correct=sum(y for _, y in pairs),
        gained=gains,
        lost=losses,
        full_hit_cap=sum(x["reason"] == "limit" for x in arms[0].values()),
        shared_hit_cap=sum(x["reason"] == "limit" for x in arms[1].values()),
        delta_pp=100 * (gains - losses) / len(confirm),
        lo95=low,
        hi95=high,
    )


def wide_pool(ids):
    raw = [
        json.loads(s) for s in (DEST / "wide/ouro-1.4b.jsonl").read_text().splitlines()
    ]
    assert all(r["kv_limit"] == 32 * 2**30 and r["gpu"] == "0" for r in raw)
    gates = {r["source"]: r for r in raw if r["key"].startswith("gate-")}
    assert next(r["max_error"] for r in raw if r["key"] == "mirror") == 0
    bounds = {
        src: r["kv_limit"]
        // (r["prompt_bytes"] + 128 * r["generated_bytes_per_position"])
        for src, r in gates.items()
    }
    grid = sorted({min(64, min(bounds.values())), *bounds.values()})
    points = []
    for src in (None, 2):
        for b in (b for b in grid if b <= bounds[src]):
            runs = [
                r
                for r in raw
                if r["key"].startswith("time-")
                and r["batch"] == b
                and r["source"] == src
            ]
            assert [r["rep"] for r in runs] == [0, 1]
            for r in runs:
                assert r["items"] == [
                    ids[(k + r["rep"] * 61) % len(ids)] for k in range(b)
                ]
                assert (
                    r["kv_bytes"] <= r["kv_limit"]
                    and r["peak_bytes"] <= r["total_limit"]
                )
                assert r["timed_tokens"] == 127 * b
            points.append(
                dict(
                    model="ouro-1.4b",
                    pool_gib=32,
                    layout="shared" if src else "full",
                    max_batch=bounds[src],
                    batch=b,
                    output_tokens=128,
                    decode_tps=throughput(runs),
                    e2e_tps=end_to_end(runs),
                    kv_mib=runs[0]["kv_bytes"] / 2**20,
                )
            )
    table("wide_pool.csv", points)


def plot(points, cap):
    plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(4, 2, figsize=(6.85, 6.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.025, wspace=0.05, hspace=0.04)
    for (key, name), ax in zip(NAMES.items(), axes.flat):
        for i, layout in enumerate(("full", "shared")):
            series = [
                p
                for p in points
                if p["model"] == key
                and p["layout"] == layout
                and p["output_tokens"] == cap
            ]
            ax.plot(
                [p["batch"] for p in series],
                [p["decode_tps"] for p in series],
                color=COLORS[i],
                marker=("o", "D")[i],
                linestyle=("-", "--")[i],
                mfc=("white", COLORS[i])[i],
                markersize=(5.3, 2.9)[i],
                lw=(1.8, 1.35)[i],
                label=("Per-loop output KV", "Shared output KV")[i],
            )
        ax.set_ylabel(f"{name}\n(tokens/s)")
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.24, lw=0.6)
        ax.set_axisbelow(True)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="center left",
        frameon=False,
        handlelength=3.2,
    )
    axes[3, 0].set_xlabel("Concurrent requests")
    axes[2, 1].set_xlabel("Concurrent requests")
    for ext in ("pdf", "png"):
        fig.savefig(DEST / f"batch_kv_{cap}.{ext}", dpi=220)
    plt.close(fig)
    caption = (
        f"Greedy batched decoding of {cap} output tokens per GSM8K request under a "
        "4 GiB attention KV budget on one L20X per checkpoint. The prompt keeps per-loop "
        "KV. Both Ouro checkpoints share pass 2 for generated positions. The other "
        "checkpoints share their final pass. Throughput counts tokens generated after "
        "prefill across all concurrent requests. Each curve ends at its largest admitted batch."
    )
    (DEST / f"batch_kv_{cap}.tex").write_text(
        "\\begin{figure*}[t]\n  \\centering\n"
        f"  \\includegraphics[width=\\textwidth]{{study/results/batch_kv/batch_kv_{cap}.pdf}}\n"
        f"  \\caption{{{caption}}}\n  \\label{{fig:batch-kv-{cap}}}\n\\end{{figure*}}\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights-root",
        type=Path,
        help="Regrade raw generated IDs with the checkpoint tokenizers",
    )
    args = parser.parse_args()
    manifest = json.loads(
        (ROOT / "results/terminal_kv/gsm128/protocol.json").read_text()
    )
    ids = manifest["inherited"] + manifest["additional"]
    confirm = json.loads((DEST / "confirmation_ids.json").read_text())
    assert (
        not set(ids).intersection(confirm) and len(set(confirm)) == len(confirm) == 64
    )
    points, peaks, quality, holdout = [], [], [], []
    for model in NAMES:
        p, s, q, h = summarize(model, ids, confirm)
        points.extend(p)
        peaks.extend(s)
        quality.append(q)
        holdout.append(h)
    for file, rows in (
        ("curves.csv", points),
        ("peaks.csv", peaks),
        ("accuracy.csv", quality),
        ("confirmation.csv", holdout),
    ):
        table(file, rows)
    common = []
    for model in NAMES:
        for cap in (32, 128):
            paired = {
                layout: {
                    r["batch"]: r
                    for r in points
                    if r["model"] == model
                    and r["output_tokens"] == cap
                    and r["layout"] == layout
                }
                for layout in ("full", "shared")
            }
            batch = max(paired["full"].keys() & paired["shared"].keys())
            full = paired["full"][batch]["decode_tps"]
            shared = paired["shared"][batch]["decode_tps"]
            common.append(
                dict(
                    model=model,
                    output_tokens=cap,
                    batch=batch,
                    full_decode_tps=full,
                    shared_decode_tps=shared,
                    decode_ratio=shared / full,
                )
            )
    table("common_batch.csv", common)
    if args.weights_root:
        graded = [
            answer
            for model in NAMES
            for answer in grade_confirm(model, args.weights_root)
        ]
        table("confirmation_answers.csv", graded)
    else:
        with (DEST / "confirmation_answers.csv").open() as f:
            graded = list(csv.DictReader(f))
    assert len(graded) == len(NAMES) * 2 * len(confirm)
    table(
        "confirmation_accuracy.csv",
        [confirm_quality(m, graded, confirm) for m in NAMES],
    )
    wide_pool(ids)
    for cap in (32, 128):
        plot(points, cap)


if __name__ == "__main__":
    main()
