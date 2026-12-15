"""Paired, question-level scoring of the Ouro generated-history KV comparison."""

import argparse
import csv
import json
from decimal import Decimal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from kv_rounds import NAMES, output_dir, score
from matplotlib import font_manager


def table(out, name, rows):
    with (out / name).open("w") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def paired(x, weights):
    means = weights @ x / len(x)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(np.mean(x)), "low": float(lo), "high": float(hi)}


def fig(rows, out, proto):
    font = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    font_manager.fontManager.addfont(font.get_file())
    plt.rcParams.update(
        {
            "font.family": font.get_name(),
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    )
    f, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), layout="constrained")
    depth = len(rows) - 1
    xs = np.arange(1, depth + 1)
    for ax, metric, title, ylabel in zip(
        axes,
        ["accuracy", "agreement"],
        ["独立写完整解法", "读同一份基线解法，预测下一词"],
        ["完整数值答案正确的题目比例（%）", "与完整缓存选同一词的比例（%，每题等权）"],
    ):
        values = (
            np.array(
                [[rows[k][metric][key] for key in ("mean", "low", "high")] for k in xs]
            )
            * 100
        )
        ax.errorbar(
            xs,
            values[:, 0],
            yerr=[values[:, 0] - values[:, 1], values[:, 2] - values[:, 0]],
            fmt="o-",
            color="#266E83",
            lw=2.1,
            capsize=4,
            zorder=3,
        )
        for x, (y, _, upper) in zip(xs, values):
            ax.annotate(
                f"{y:.2f}",
                (x, upper),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        base = rows[0][metric]["mean"] * 100
        ax.axhline(
            base,
            ls="--",
            color="#444444",
            lw=1,
            label=f"逐轮保留全部 KV（{base:.1f}%）",
        )
        ax.legend(loc="lower right", fontsize=8)
        low = min(base, values[:, 1].min())
        limits = (max(0, min(int(low) - 4, 45 if metric == "accuracy" else 93)), 104)
        ax.set(
            xlim=(0.7, depth + 0.3),
            ylim=limits,
            xticks=xs,
            xlabel="每个已生成位置留给后文的 KV 来自第几轮",
            ylabel=ylabel,
            title=title,
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    f.suptitle(
        f"{proto['model']} · GSM8K {len(proto['ids'])} 题 · 各位置均算满 {depth} 轮",
        fontsize=13,
    )
    f.savefig(out / "kv_rounds.png", dpi=190)
    f.savefig(out / "kv_rounds.pdf")
    plt.close(f)


def analyze(name):
    out = output_dir(name)
    proto = json.loads((out / "protocol.json").read_text())
    inkling = name.startswith(("inkling-", "tml-"))
    ids = proto["ids"]
    depth = len(proto["histories"]) - 1
    assert proto["histories"][1:] == list(range(1, depth + 1))
    assert len(set(ids)) == len(ids)
    items = [json.loads((out / f"item_{i}.json").read_text()) for i in ids]
    n = len(ids)
    assert [r["id"] for r in items] == ids
    weights = np.random.default_rng(406).multinomial(n, np.full(n, 1 / n), 20000)
    # Score archived text afresh. Keep the originally coded currency rule as sensitivity.
    for r in items:
        gold = Decimal(r["gold"].replace(",", ""))
        for a in r["arms"]:
            old = score(a["text"], a["stop"], include_euro=False)
            a["old_correct"] = old is not None and Decimal(old) == gold
            first = score(a["text"], a["stop"], first=True)
            a["first_correct"] = first is not None and Decimal(first) == gold
            a["prediction"] = score(a["text"], a["stop"])
            a["correct"] = (
                a["prediction"] is not None and Decimal(a["prediction"]) == gold
            )
    correct = np.array([[a["correct"] for a in r["arms"]] for r in items], dtype=float)
    first_correct = np.array(
        [[a["first_correct"] for a in r["arms"]] for r in items], dtype=float
    )
    results, rows, common = [], [], []
    for r in items:
        arms = r["arms"]
        assert [a["source"] for a in arms] == list(range(depth + 1))
        assert len({a["ids"][0] for a in arms}) == 1
        pairs = r["common_prefix"]
        assert len(pairs) == len(arms[0]["ids"]) - 1 and all(
            x["position"] == i and x["full"] == arms[0]["ids"][i]
            for i, x in enumerate(pairs, 1)
        )
        if not inkling:
            assert not pairs or all(t == pairs[0]["full"] for t in pairs[0]["shared"])
        for x in pairs:
            assert all(0 <= v <= 1.00002 for v in x["tv"])
        for a in arms:
            results.append(
                {
                    "id": r["id"],
                    "gold": r["gold"],
                    "source": a["source"],
                    "correct": int(a["correct"]),
                    "answer": a["prediction"],
                    "before_euro_fix": int(a["old_correct"]),
                    "first_explicit_answer_correct": int(a["first_correct"]),
                    "stop": a["stop"],
                    "generated_tokens": len(a["ids"]),
                }
            )
    table(out, "item_scores.csv", results)
    for k in range(depth + 1):
        agree = []
        tv = []
        same_readout = []
        first_changes = []
        duplicate_positions = 0
        duplicate_changes = 0
        before_sharing_changes = 0
        npositions = 0
        for r in items:
            pairs = r["common_prefix"]
            # Position zero always receives identically computed prompt KV; include it.
            hits = [True] + [(k == 0 or x["full"] == x["shared"][k - 1]) for x in pairs]
            full_ids, free_ids = r["arms"][0]["ids"], r["arms"][k]["ids"]
            first_change = next((i for i, hit in enumerate(hits) if not hit), None)
            if first_change is not None:
                first_changes.append(first_change + 1)  # one-based in summaries
            if k:
                # Free and forced readers have the same policy and identical text up to
                # the first free divergence. Count repeated-read numerical disagreement.
                for idx, x in enumerate(pairs, 1):
                    duplicate_positions += 1
                    duplicate_changes += int(free_ids[idx] != x["shared"][k - 1])
                    if free_ids[idx] != full_ids[idx]:
                        break
                if pairs:
                    before_sharing_changes += int(
                        pairs[0]["full"] != pairs[0]["shared"][k - 1]
                    )
            if not inkling:
                assert duplicate_changes == 0
            distances = [0.0] + [(0.0 if k == 0 else x["tv"][k - 1]) for x in pairs]
            agree.append(np.mean(hits))
            tv.append(np.mean(distances))
            npositions += len(hits)
            same_readout.extend(
                hit
                for hit, x in zip(hits[1:], pairs)
                if x.get("full_first_round") == x["full"]
            )
        common.append(np.array(agree))
        arms = [r["arms"][k] for r in items]
        lengths = [len(a["ids"]) for a in arms]
        rows.append(
            {
                "source": k,
                "n": n,
                "correct": int(correct[:, k].sum()),
                "correct_first_explicit_answer": int(first_correct[:, k].sum()),
                "accuracy": paired(correct[:, k], weights),
                "before_euro_fix": sum(a["old_correct"] for a in arms),
                "fixes_vs_full": int(
                    ((correct[:, k] == 1) & (correct[:, 0] == 0)).sum()
                ),
                "breaks_vs_full": int(
                    ((correct[:, k] == 0) & (correct[:, 0] == 1)).sum()
                ),
                "missing_answer": sum(a["prediction"] is None for a in arms),
                "cap": sum(a["stop"] == "limit" for a in arms),
                "generated_tokens_mean": float(np.mean(lengths)),
                "generated_tokens_median": float(np.median(lengths)),
                "common_positions": npositions,
                "same_policy_and_text_duplicate_positions": duplicate_positions,
                "same_policy_and_text_duplicate_top_changes": duplicate_changes,
                "changed_top_before_any_shared_history": before_sharing_changes,
                "agreement": paired(np.array(agree), weights),
                "questions_with_any_changed_top": len(first_changes),
                "median_first_changed_position_among_changed": float(
                    np.median(first_changes)
                )
                if first_changes
                else None,
                "tv": paired(np.array(tv), weights),
                "baseline_shallow_deep_same_n": len(same_readout)
                if same_readout
                else None,
                "agreement_when_baseline_first_final_same_pooled": float(
                    np.mean(same_readout)
                )
                if same_readout
                else None,
            }
        )
    contrasts = []
    comparisons = (
        [(1, depth)]
        + [(k, k + 1) for k in range(1, depth)]
        + [(k, 0) for k in range(1, depth + 1)]
    )
    for a, b in dict.fromkeys(comparisons):
        x = correct[:, b] - correct[:, a]
        both_numeric = np.array(
            [
                item["arms"][a]["prediction"] is not None
                and item["arms"][b]["prediction"] is not None
                for item in items
            ]
        )
        both_finished = np.array(
            [all(item["arms"][k]["stop"] != "limit" for k in (a, b)) for item in items]
        )
        agreements = []
        for item in items:
            pairs = item["common_prefix"]
            matches = 1  # all conditions see the same prompt for the first prediction
            for position in pairs:
                tops = [position["full"], *position["shared"]]
                matches += tops[a] == tops[b]
            agreements.append(matches / (len(pairs) + 1))
        contrasts.append(
            {
                "earlier": a,
                "later": b,
                "fixes": int((x > 0).sum()),
                "breaks": int((x < 0).sum()),
                "both_gave_numeric_answer": int(both_numeric.sum()),
                "fixes_among_both_numeric": int((x[both_numeric] > 0).sum()),
                "breaks_among_both_numeric": int((x[both_numeric] < 0).sum()),
                "accuracy_delta": paired(x, weights),
                "accuracy_delta_first_explicit_answer": paired(
                    first_correct[:, b] - first_correct[:, a], weights
                ),
                "both_stopped_before_limit": int(both_finished.sum()),
                "fixes_when_both_stopped_before_limit": int(
                    (x[both_finished] > 0).sum()
                ),
                "breaks_when_both_stopped_before_limit": int(
                    (x[both_finished] < 0).sum()
                ),
                "fixed_text_agreement_delta": paired(common[b] - common[a], weights),
                "fixed_text_pair_agreement": paired(np.array(agreements), weights),
            }
        )
    difference = (
        None
        if depth == 2
        else paired(
            (correct[:, 2] - correct[:, 1])
            - (correct[:, depth] - correct[:, depth - 1]),
            weights,
        )
    )
    (out / "summary.json").write_text(
        json.dumps(
            {
                "rows": rows,
                "contrasts": contrasts,
                "early_gain_minus_last_gain": difference,
                "early_minus_last_gain_in_fixed_text_agreement": None
                if depth == 2
                else paired(
                    (common[2] - common[1]) - (common[depth] - common[depth - 1]),
                    weights,
                ),
            },
            indent=2,
        )
        + "\n"
    )
    if name != "inkling-2-mini-base":
        fig(rows, out, proto)
    for r in rows:
        print(
            r["source"],
            r["correct"],
            r["missing_answer"],
            r["cap"],
            r["accuracy"],
            r["agreement"],
            r["tv"],
        )
    for r in contrasts:
        print(r)
    print("early gain minus late gain", difference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=NAMES, default="ouro-2.6b")
    analyze(parser.parse_args().model)
