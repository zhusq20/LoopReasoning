"""Pair the depth-by-budget contrast on the same questions in every condition."""

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "paired_multihop"


def read_shards(stem):
    counts = {int(f.stem.rsplit("_", 1)[-1]) for f in OUT.glob(f"{stem}_*_of_*.csv")}
    for count in sorted(counts):
        parts = [OUT / f"{stem}_{i}_of_{count}.csv" for i in range(count)]
        if all(f.exists() for f in parts):
            return pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)
    raise FileNotFoundError(f"Incomplete or missing output for {stem}")


def equivalent_choice(text, options):
    clean = unicodedata.normalize("NFKC", text).strip()
    # Only a final explicit answer line may supersede earlier reasoning.
    marked = re.search(r"(?:^|\n)\s*ANSWER:\s*([^\n]+?)\s*$", clean, re.I)
    if marked:
        clean = marked[1].strip()
    clean = clean.strip("*`").strip().removesuffix(".").strip()
    letter = re.fullmatch(r"(?:([A-E])|\(([A-E])\))", clean, re.I)
    if letter:
        return (letter[1] or letter[2]).upper()
    for idx, opt in enumerate(options):
        if clean.casefold() == opt.casefold():
            return "ABCDE"[idx]
    return None


def read_surfaces():
    direct = read_shards("lookup_dots")
    assert len(direct) == 300 * 5 * 5
    assert not direct.duplicated(["id", "dots", "loop"]).any()
    direct = direct.rename(columns={"dots": "budget", "loop": "depth"}).assign(
        task="N-hop", actual=lambda d: d.budget
    )
    sources = []
    for field, mode in [
        ("option_pred", "direct_options"),
        ("free_choice", "direct_free_letter"),
    ]:
        sources.append(
            direct.assign(
                condition=mode,
                correct=direct[field].eq(direct.gold),
                valid=direct.free_choice.ge(0),
            )
        )
    controlled = pd.concat(
        [pd.read_csv(OUT / f"controlled_budgets_d{d}.csv") for d in (1, 3, 5)]
    )
    assert len(controlled) == 3 * (128 * 5 * 2 + 300 * 4 * 2)
    for t, x in controlled.groupby("task"):
        pairs = x.pivot(
            index=["id", "depth", "budget"], columns="condition", values="actual"
        )
        assert (pairs.iloc[:, 0] == pairs.iloc[:, 1]).all()
        zero = x[x.budget.eq(0)].pivot(
            index=["id", "depth"], columns="condition", values="correct"
        )
        assert (zero.iloc[:, 0] == zero.iloc[:, 1]).all()
    sources.append(controlled.assign(valid=controlled.ended))
    lookup = controlled[controlled.task.eq("N-hop")].copy()
    items = [
        json.loads(line)
        for line in (ROOT.parent / "data/fictional1000.jsonl").read_text().splitlines()
    ]
    options = {r["id"]: r["options"] for r in items}
    parsed = pd.Series(
        [
            equivalent_choice(t, options[i])
            for i, t in zip(lookup.id, lookup.answer.fillna(""))
        ],
        index=lookup.index,
    )
    lookup["valid"] = lookup.ended & parsed.notna()
    lookup["correct"] = lookup.ended & parsed.eq(lookup.gold)
    lookup["condition"] += "_equivalent"
    sources.append(lookup)
    completions = pd.concat(
        [pd.read_csv(OUT / f"lookup_completions_d{d}.csv") for d in (1, 3, 5)]
    )
    assert len(completions) == 300 * 5 * 3
    sources.append(completions.assign(valid=completions.ended))
    answer = completions.answer.fillna("").str.strip()
    first_line = answer.str.split("\n").str[0].str.strip()
    fmt = completions.assign(
        letter_only=answer.isin(list("ABCDE")),
        first_line_correct=first_line.eq(completions.gold),
        prose_start=answer.str.startswith("We need"),
    )
    fmt.groupby(["budget", "depth"])[
        ["correct", "letter_only", "ended", "first_line_correct", "prose_start"]
    ].sum().to_csv(OUT / "lookup_answer_format.csv")
    extended = pd.concat([read_shards(f"long_gsm_d{d}") for d in (1, 3, 5)])
    assert len(extended) == 3 * 128 * 4 * 2
    extended["valid"] = extended.ended
    sources.append(extended[extended.budget.gt(192)])
    extended.query("condition == 'generated'").groupby(["depth", "budget"]).agg(
        n=("id", "size"),
        ended=("draft_ended", "sum"),
        mean=("actual", "mean"),
        median=("actual", "median"),
        max=("actual", "max"),
    ).to_csv(OUT / "long_draft_lengths.csv")
    repeats = []
    for mode, condition in [("cot", "generated"), ("filler", "matched_dots")]:
        archived = pd.concat(
            [
                pd.read_csv(ROOT / "loop_evidence" / f"{mode}_depth_{d}.csv")
                for d in (1, 3, 5)
            ]
        )
        new = extended[extended.condition.eq(condition) & extended.budget.eq(192)]
        replay = new.merge(
            archived[archived.budget.eq(192)],
            on=["id", "depth"],
            suffixes=("_new", "_old"),
            validate="one_to_one",
        )
        assert len(replay) == 128 * 3
        replay["different_correct"] = replay.correct_new.ne(replay.correct_old)
        replay["different_length"] = replay.actual.ne(replay.draft_tokens)
        repeats.append(
            replay.groupby("depth")[["different_correct", "different_length"]]
            .sum()
            .assign(condition=condition)
        )
        sources.append(
            archived.assign(
                actual=archived.draft_tokens,
                task="GSM8K",
                condition=condition,
                valid=archived.answer_ended,
                hop=0,
            )
        )
    pd.concat(repeats).to_csv(OUT / "long_draft_192_check.csv")
    frame = pd.concat(sources, ignore_index=True)
    cols = ["task", "condition", "id", "budget", "depth"]
    assert not frame.duplicated(cols).any()
    for task, task_rows in frame.groupby("task"):
        ids = set(task_rows.id)
        assert len(ids) == (300 if task == "N-hop" else 128)
        assert all(set(group.id) == ids for _, group in task_rows.groupby("condition"))
    frame.hop = frame.hop.fillna(0).astype(int)
    return frame


def main():
    frame = read_surfaces()
    cells = []
    contrasts = []
    for (task, condition), x in frame.groupby(["task", "condition"]):
        n = 300 if task == "N-hop" else 128
        pivot = x.pivot(
            index="id", columns=["budget", "depth"], values="correct"
        ).astype(float)
        assert len(pivot) == n and not pivot.isna().any().any()
        info = x.drop_duplicates("id").set_index("id").loc[pivot.index]
        rng = np.random.default_rng(4182)
        samples = np.hstack(
            [
                rng.choice(inds, size=(6000, len(inds)), replace=True)
                for inds in info.groupby("hop").indices.values()
            ]
        )

        def interval(v):
            values = np.asarray(v)
            return np.quantile(values[samples].mean(axis=1), [0.025, 0.975])

        def add(label, b, d, values):
            lo, hi = interval(values)
            contrasts.append(
                dict(
                    task=task,
                    condition=condition,
                    contrast=label,
                    budget=b,
                    depth=d,
                    n=n,
                    value=values.mean(),
                    low=lo,
                    high=hi,
                )
            )

        for (b, d), sub in x.groupby(["budget", "depth"]):
            vals = pivot[b, d]
            lo, hi = interval(vals)
            cells.append(
                dict(
                    task=task,
                    condition=condition,
                    budget=b,
                    depth=d,
                    n=n,
                    right=int(vals.sum()),
                    accuracy=vals.mean(),
                    low=lo,
                    high=hi,
                    valid=sub.valid.mean(),
                    mean_actual=sub.actual.mean(),
                    median_actual=sub.actual.median(),
                )
            )
            add("budget_minus_zero", b, d, vals - pivot[0, d])
        for b in sorted(x.budget.unique()):
            diff = pivot[b, 5] - pivot[b, 1]
            add("five_minus_one", b, 0, diff)
            add("interaction_vs_zero", b, 0, diff - (pivot[0, 5] - pivot[0, 1]))
            if b > 192:
                add("interaction_vs_192", b, 0, diff - (pivot[192, 5] - pivot[192, 1]))
        if condition in ("user_dots", "direct_options", "generated"):
            other = {
                "user_dots": "thought_dots",
                "direct_options": "direct_free_letter",
                "generated": "matched_dots",
            }[condition]
            y = frame[frame.task.eq(task) & frame.condition.eq(other)]
            matched = (
                y.pivot(index="id", columns=["budget", "depth"], values="correct")
                .loc[pivot.index]
                .astype(float)
            )
            z = pivot - matched
            assert not z.isna().any().any()
            for b in sorted(x.budget.unique()):
                for d in sorted(x.depth.unique()):
                    add("condition_minus_" + other, b, d, z[b, d])
                add(
                    "interaction_minus_" + other,
                    b,
                    0,
                    (z[b, 5] - z[b, 1]) - (z[0, 5] - z[0, 1]),
                )
    for name, rows in [("budget_surface", cells), ("budget_effects", contrasts)]:
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    # Report whether the forced empty math channel reproduced each archived answer.
    base = frame[
        frame.task.eq("GSM8K")
        & frame.budget.eq(0)
        & frame.condition.isin(["generated", "thought_dots"])
    ]
    z = base.pivot(index=["id", "depth"], columns="condition", values="correct")
    z["different"] = z.generated.ne(z.thought_dots)
    z.groupby("depth").different.agg(["size", "sum"]).to_csv(
        OUT / "budget_zero_check.csv"
    )
    # The same fixed-filler task broken out by hop; 30 questions per stratum.
    lookup = frame[frame.condition.isin(["direct_options", "direct_free_letter"])]
    byhop = lookup.groupby(["condition", "hop", "budget", "depth"]).correct.agg(
        ["size", "sum", "mean"]
    )
    byhop.to_csv(OUT / "lookup_surface_by_hop.csv")


if __name__ == "__main__":
    main()
