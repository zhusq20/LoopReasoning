"""Summarize paired whole-question outcomes and correct-token ranks."""

import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results/loop_evidence"


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def archive_ranks(model, directory):
    import json

    result = []
    for folder in ("coda_trajectory", "coda_more_math"):
        with (directory / folder / (model + ".jsonl")).open() as source:
            for line in source:
                row = json.loads(line)
                if row.get("task", "GSM8K") != "GSM8K":
                    continue
                dataset = row.get("dataset", "GSM8K")
                group = (
                    "GSM2"
                    if folder == "coda_trajectory"
                    else "SVAMP2"
                    if dataset == "SVAMP"
                    else "GSM3"
                    if len(row["values"]) == 3
                    else "GSM4+"
                )
                for score in row["scores"]:
                    rank = (
                        score["final_rank"]
                        if folder == "coda_trajectory"
                        else score["rank"][-1]
                    )
                    result.append(
                        dict(
                            dataset=dataset,
                            id=row["id"],
                            group=group,
                            loop=score["loop"],
                            gold_rank=rank,
                            correct=score["top_id"] == row["target_ids"][-1],
                        )
                    )
    return result


def rank_tables():
    import pandas as pd
    from scipy.stats import binomtest
    from score_more_math import REF

    counts, trajectories = [], []
    for model, ref in {**REF, "stepwise-control": 3}.items():
        exact = pd.read_csv(OUT / f"{model}_ranks.csv")
        exact["correct"] = exact.gold_rank == 1
        inputs = [("replay_exact", exact)]
        if model in REF:
            inputs.append(
                (
                    "archive_competition_rank",
                    pd.DataFrame(archive_ranks(model, OUT.parent)),
                )
            )
        for source, df in inputs:
            for group, block in [("all", df), *df.groupby("group")]:
                index = ["dataset", "id"]
                ranks = block.pivot(index=index, columns="loop", values="gold_rank")
                hits = block.pivot(index=index, columns="loop", values="correct")
                assert ranks.notna().all().all() and np.array_equal(
                    ranks.columns, range(1, ranks.shape[1] + 1)
                )
                gains = ~hits[1] & hits[ref]
                losses = hits[1] & ~hits[ref]
                base = dict(
                    source=source, model=model, group=group, n=len(ranks), ref=ref
                )
                for k in (1, 5, 10, 20):
                    inside = hits if k == 1 else ranks <= k
                    gain_in = int((gains & inside[1]).sum())
                    n = int(gains.sum())
                    ci = (
                        binomtest(gain_in, n).proportion_ci()
                        if n and model in REF and k > 1
                        else None
                    )
                    eligible = int((~hits[1] & inside[1]).sum())
                    counts.append(
                        dict(
                            **base,
                            k=k,
                            initial_errors_inside=eligible,
                            corrected_given_inside=(
                                gain_in / eligible if eligible else None
                            ),
                            wrong_to_right=n,
                            right_to_wrong=int(losses.sum()),
                            gained_inside=gain_in,
                            gained_outside=n - gain_in,
                            R=gain_in / n if n else None,
                            R_ci_low=ci.low if ci else None,
                            R_ci_high=ci.high if ci else None,
                        )
                    )
                    for t in ranks.columns:
                        row_rank = ranks[t][gains]
                        trajectories.append(
                            dict(
                                **base,
                                k=k,
                                loop=t,
                                oracle_hits=int(inside[t].sum()),
                                oracle_rate=inside[t].mean(),
                                entered_since_first=int((~inside[1] & inside[t]).sum()),
                                left_since_first=int((inside[1] & ~inside[t]).sum()),
                                all_rank_median=ranks[t].median(),
                                gained_rank_q25=row_rank.quantile(0.25),
                                gained_rank_median=row_rank.median(),
                                gained_rank_q75=row_rank.quantile(0.75),
                            )
                        )
    write_csv(OUT / "correction_sources.csv", counts)
    write_csv(OUT / "oracle_trajectories.csv", trajectories)


def interval(v):
    v = np.asarray(v, dtype=float)
    rng = np.random.default_rng(19871)
    return np.quantile(
        v[rng.integers(len(v), size=(5000, len(v)))].mean(1), [0.025, 0.975]
    )


def cot_tables():
    import pandas as pd

    cells, contrasts = [], []
    grid = {}
    for mode in ("cot", "filler"):
        for d in (1, 3, 5):
            raw = pd.read_csv(OUT / f"{mode}_depth_{d}.csv")
            for budget, rows in raw.groupby("budget"):
                rows = rows.set_index("id").sort_index()
                assert len(rows) == 128 and rows.index.is_unique
                grid[mode, d, budget] = rows
                # Minimal cached execution of this policy, including prompt and format delimiters.
                positions = (
                    rows.prompt_tokens
                    + rows.draft_tokens
                    + rows.switch_tokens
                    + rows.answer_tokens
                    - (~rows.answer_ended).astype(int)
                )
                p = rows.correct.mean()
                lo, hi = interval(rows.correct)
                cells.append(
                    dict(
                        mode=mode,
                        depth=d,
                        budget=budget,
                        n=len(rows),
                        correct=rows.correct.sum(),
                        accuracy=p,
                        low=lo,
                        high=hi,
                        mean_draft_tokens=rows.draft_tokens.mean(),
                        mean_answer_tokens=rows.answer_tokens.mean(),
                        mean_layer_token_evals=(12 + 12 * d) * positions.mean(),
                        unfinished=(~rows.answer_ended).sum(),
                    )
                )

    def contrast(k, label, values):
        lo, hi = interval(values)
        contrasts.append(
            dict(
                mode=k,
                contrast=label,
                n=len(values),
                difference=values.mean(),
                low=lo,
                high=hi,
            )
        )

    for mode in ("cot", "filler"):
        for b in (0, 32, 96, 192):
            deep = grid[mode, 5, b].correct.astype(int)
            shallow = grid[mode, 1, b].correct.astype(int)
            contrast(mode, f"depth5_minus_1_at_{b}", deep - shallow)
        diff = (
            grid[mode, 5, 192].correct.astype(int)
            - grid[mode, 1, 192].correct.astype(int)
            - grid[mode, 5, 0].correct.astype(int)
            + grid[mode, 1, 0].correct.astype(int)
        )
        contrast(mode, "depth5_minus_1_at_192_minus_at_0", diff)
    for d in (1, 3, 5):
        for b in (0, 32, 96, 192):
            c, f = grid["cot", d, b], grid["filler", d, b]
            assert c.draft_tokens.equals(f.draft_tokens)
            if b == 0:
                assert c.correct.equals(f.correct)
            contrast(
                "cot_minus_filler",
                f"depth{d}_budget{b}",
                c.correct.astype(int) - f.correct.astype(int),
            )
    write_csv(OUT / "budget_cells.csv", cells)
    write_csv(OUT / "budget_contrasts.csv", contrasts)


def bridge_tables():
    import pandas as pd

    df = pd.read_csv(OUT / "natural_bridge_patch.csv")
    df["cf"] = df.prediction == df.counterfactual
    df["orig"] = df.prediction == df.original
    result = []
    for task, block in df.groupby("task"):
        arms = {
            (t, arm): d.set_index(["group", "id"]).sort_index()
            for (t, arm), d in block.groupby(["patch_loop", "arm"])
        }
        clean = arms[0, "clean"]
        for (t, arm), d in arms.items():
            ref = "orthogonal" if arm == "donor" else "clean"
            other = arms[t, "orthogonal"] if arm == "donor" else clean
            diff = d.cf.astype(int) - other.cf.astype(int)
            lo, hi = interval(diff.groupby(level="group").mean())
            result.append(
                dict(
                    task=task,
                    patch_loop=t,
                    arm=arm,
                    baseline=ref,
                    n=len(d),
                    cf=d.cf.sum(),
                    original=d.orig.sum(),
                    difference=diff.mean(),
                    low=lo,
                    high=hi,
                    switched_from_original=(clean.orig & d.cf).sum(),
                    clean_correct=clean.orig.sum(),
                    mean_cf_margin_change=(d.cf_margin - other.cf_margin).mean(),
                )
            )
    write_csv(OUT / "bridge_summary.csv", result)


if __name__ == "__main__":
    rank_tables()
    cot_tables()
    bridge_tables()
