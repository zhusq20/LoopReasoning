"""Question-paired summaries for Inkling's matched-text and free-generation experiments."""

import json
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tokenizers import Tokenizer

STUDY = Path(__file__).resolve().parent
NATURAL = STUDY / "results/inkling_reasoning_length"
DEST = STUDY / "results/inkling_draft_dynamics"
PAIRS = ((1, 3), (3, 5))


def read_json(path):
    return json.loads(path.read_text())


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    # Inputs are one value per question, including differences already paired by ID.
    ids = np.random.default_rng(11292026).integers(
        len(values), size=(20000, len(values))
    )
    lo, hi = np.quantile(values[ids].mean(1), [0.025, 0.975])
    return [float(values.mean()), float(lo), float(hi)]


def repeated_verbatim(ids, width=8):
    """Count each token covered by a repeated, nonoverlapping earlier window once."""
    first = {}
    covered = set()
    for i in range(len(ids) - width + 1):
        window = tuple(ids[i : i + width])
        if first.setdefault(window, i) + width <= i:
            covered.update(range(i, i + width))
    return len(covered)


def native_tables(rows, tk):
    method = read_json(DEST / "method.json")
    traces, lex, at_cut = [], [], []
    n_verified, n_pred = 0, 0
    cuts = {r["gsm8k_index"]: r["cut"] for r in read_json(DEST / "continue_1.json")}
    for (qid, source), r in rows.items():
        with np.load(DEST / f"trace_{source}_{qid}.npz") as f:
            n = len(r["reasoning_ids"])
            target, top = f["target"], f["top"]
            assert list(target[:-1]) == r["reasoning_ids"] and int(
                target[-1]
            ) == tk.token_to_id("<|end_message|>")
            n_verified += int((top[:, source - 1] == target).sum())
            n_pred += n + 1
            for a, b in PAIRS:
                traces.append(
                    {
                        "qid": qid,
                        "source": source,
                        "a": a,
                        "b": b,
                        "draft_tokens": n,
                        **{
                            k: float(f[f"{k}_{a}{b}"][:-1].mean())
                            for k in ("core", "cos", "exit", "tv")
                        },
                        "flip": float((top[:-1, a - 1] != top[:-1, b - 1]).mean()),
                    }
                )
                if source == 1:
                    idx = cuts[qid]
                    at_cut.append(
                        {
                            "qid": qid,
                            "a": a,
                            "b": b,
                            "cut": idx,
                            "core_at_cut": float(f[f"core_{a}{b}"][idx]),
                            "tv_at_cut": float(f[f"tv_{a}{b}"][idx]),
                        }
                    )
            # After each annotated sentence, including the decision after the last.
            sites = np.r_[f["starts"][1:], n]
            word_p = f["word_p"][sites].mean(0)
            for idx, word in enumerate(method["words"]):
                if not method["word_ids"][idx]:
                    continue  # A multi-token word cannot be scored as one next-token event.
                lex.append(
                    {
                        "qid": qid,
                        "source": source,
                        "word": word,
                        "sites": len(sites),
                        **{
                            f"p{d}": float(word_p[d - 1, idx]) for d in method["depths"]
                        },
                    }
                )
    features = pd.DataFrame(traces)
    features.to_csv(DEST / "features_by_draft.csv", index=False)
    lex = pd.DataFrame(lex)
    cols = [f"p{d}" for d in method["depths"]]
    by_q = lex.groupby(["word", "qid"])[cols].mean()
    word_stats = by_q.groupby("word").mean()
    for a, b in PAIRS:
        ci = (
            (by_q[f"p{b}"] - by_q[f"p{a}"])
            .groupby("word")
            .apply(lambda x: mean_ci(x)[1:])
        )
        word_stats[[f"diff_{a}{b}_lo", f"diff_{a}{b}_hi"]] = ci.to_list()
    word_stats.to_csv(DEST / "word_probabilities.csv")
    return (
        features,
        pd.DataFrame(at_cut),
        {
            "same_source_top_matches": n_verified,
            "replayed_targets": n_pred,
            "sentence_ends": int(lex[lex.word == method["words"][0]].sites.sum()),
        },
    )


def behavior_table(rows, tk, extra):
    counts = []
    sources = [(DEST / "sentence_labels.csv", rows)]
    for tag, records in extra.items():
        sources.append(
            (
                DEST / f"{tag}_update_sentence_labels.csv",
                {(r["gsm8k_index"], tag): r for r in records},
            )
        )
    for path, corpus in sources:
        sentences = pd.read_csv(path, keep_default_na=False)
        for (qid, source), group in sentences.groupby(["gsm8k_index", "source_depth"]):
            r = corpus[qid, source]
            ids = r["reasoning_ids"]
            assert group.start.iloc[0] == 0 and group.end.iloc[-1] == len(ids)
            assert np.array_equal(
                group.end.iloc[:-1].values, group.start.iloc[1:].values
            )
            if source not in extra:
                with np.load(DEST / f"trace_{source}_{qid}.npz") as f:
                    np.testing.assert_array_equal(group.start.values, f["starts"])
            for s in group.itertuples():
                assert tk.decode(ids[s.start : s.end]) == s.text
            by_label = (group.end - group.start).groupby(group.label).sum()
            counts.append(
                {
                    "qid": qid,
                    "source": str(source),
                    "tokens": len(ids),
                    "verbatim_8": repeated_verbatim(ids),
                    **by_label,
                }
            )
        assert len(corpus) == sentences.groupby(["gsm8k_index", "source_depth"]).ngroups
    behavior = pd.DataFrame(counts).fillna(0)
    behavior.to_csv(DEST / "behavior_by_draft.csv", index=False)
    return behavior


def main():
    rows = {
        (r["gsm8k_index"], d): r
        for d in (1, 3, 5)
        for r in read_json(NATURAL / f"passes_{d}.json")["rows"]
    }
    tk = Tokenizer.from_file(
        str(STUDY.parent.parent / "models/tml-d24-varloop-research/tokenizer.json")
    )
    extra = {
        tag: read_json(DEST / f"natural_{tag}_update.json")
        for tag in ("short", "long")
        if (DEST / f"{tag}_update_sentence_labels.csv").exists()
    }
    features, at_cut, checks = native_tables(rows, tk)
    behavior = behavior_table(rows, tk, extra)
    summary = {"validation": checks, "features": {}, "behavior": {}, "paired": {}}
    ft = (
        features.groupby(["a", "b", "qid"])[["core", "cos", "exit", "tv", "flip"]]
        .mean()
        .reset_index()
    )
    for (a, b), group in ft.groupby(["a", "b"]):
        summary["features"][f"{a}{b}"] = {
            col: mean_ci(group[col]) for col in ("core", "cos", "exit", "tv", "flip")
        }
    core = ft.pivot(index="qid", columns="a", values="core")
    summary["core_early_minus_late"] = mean_ci(core[1] - core[3])
    for source, group in behavior.groupby("source"):
        summary["behavior"][source] = {
            col: float(group[col].mean())
            for col in behavior.columns
            if col not in ("qid", "source")
        }
        summary["behavior"][source]["pooled_repeat_fraction"] = (
            group["repeat"].sum() / group.tokens.sum()
        )
    native_behavior = behavior[behavior.source.isin(["1", "3", "5"])].copy()
    native_behavior["source"] = native_behavior.source.astype(int)
    continuations = {}
    for d in (1, 3, 5):
        for r in read_json(DEST / f"continue_{d}.json"):
            assert r["stop"] == tk.token_to_id("<|end_message|>")
            continuations[r["gsm8k_index"], d] = r["length"]
    summary["matched_suffix"] = {
        str(d): mean_ci([n for (_, depth), n in continuations.items() if depth == d])
        for d in (1, 3, 5)
    }
    for tag in extra:
        after_result = read_json(DEST / f"continue_{tag}_update.json")
        assert len(after_result) == len(rows) // 3
        summary["matched_suffix"][f"{tag}_stopped"] = sum(
            r["stop"] == tk.token_to_id("<|end_message|>") for r in after_result
        )
        summary["matched_suffix"][tag] = mean_ci([r["length"] for r in after_result])
        diffs = [r["length"] - continuations[r["gsm8k_index"], 3] for r in after_result]
        summary["matched_suffix"][f"{tag}_minus_three"] = mean_ci(diffs)
        summary["matched_suffix"][f"{tag}_longer_than_three"] = int(
            np.sum(np.array(diffs) > 0)
        )
        summary["matched_suffix"][f"{tag}_abs_gap_three"] = mean_ci(np.abs(diffs))
        if tag == "long":
            native_gap = [
                continuations[r["gsm8k_index"], 5] - continuations[r["gsm8k_index"], 3]
                for r in after_result
            ]
            summary["matched_suffix"]["long_minus_five"] = mean_ci(
                np.subtract(diffs, native_gap)
            )
            summary["matched_suffix"]["long_abs_gap_minus_native_abs_gap"] = mean_ci(
                np.abs(diffs) - np.abs(native_gap)
            )
    paired = []
    for a, b in PAIRS:
        group = ft[(ft.a == a) & (ft.b == b)].merge(at_cut, on=["a", "b", "qid"])
        for col in ("tokens", "repeat", "answer_format", "new_reasoning", "verbatim_8"):
            wide = native_behavior.pivot(index="qid", columns="source", values=col)
            group[f"delta_{col}"] = group.qid.map(wide[b] - wide[a])
        group["delta_suffix"] = [
            continuations[q, b] - continuations[q, a] for q in group.qid
        ]
        paired.append(group)
        fields = {f: mean_ci(group[f]) for f in group.columns if f.startswith("delta_")}
        fields["rho_core_vs_abs_suffix"] = float(
            spearmanr(group.core_at_cut, group.delta_suffix.abs()).statistic
        )
        fields["rho_core_vs_abs_repeat"] = float(
            spearmanr(group.core, group.delta_repeat.abs()).statistic
        )
        fields["mean_abs_delta_suffix"] = float(group.delta_suffix.abs().mean())
        summary["paired"][f"{a}{b}"] = fields
    pd.concat(paired).to_csv(DEST / "paired_questions.csv", index=False)
    for tag, records in extra.items():
        graded = []
        for r in records:
            lines = r["final"].strip().splitlines()
            m = (
                re.fullmatch(r"ANSWER:\s*\$?([\d,]+(?:\.\d+)?)\.?", lines[-1])
                if lines
                else None
            )
            graded.append(
                bool(
                    m
                    and r["ended"]
                    and Decimal(m[1].replace(",", ""))
                    == Decimal(r["gold"].replace(",", ""))
                )
            )
        summary[f"{tag}_answers"] = {
            "correct": sum(graded),
            "total": len(graded),
            "ended": sum(r["ended"] for r in records),
        }
        edited = behavior[behavior.source == tag].set_index("qid").sort_index()
        summary[f"{tag}_minus_native"] = {}
        for source in ("1", "3", "5"):
            baseline = behavior[behavior.source == source].set_index("qid").sort_index()
            summary[f"{tag}_minus_native"][source] = {
                col: mean_ci(edited[col] - baseline[col])
                for col in ("tokens", "repeat", "answer_format", "verbatim_8")
            }
    (DEST / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
