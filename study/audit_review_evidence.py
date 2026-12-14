"""Recompute candidate controls, bridge contingency tables and depth changes from archives."""

import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ROLES = RESULTS / "loop_roles"
VAR = "tml-d24-varloop-research"
OUT = RESULTS / "review_evidence"


def read_run(model, kind):
    with gzip.open(ROLES / model / f"{kind}.json.gz", "rt") as stream:
        return json.load(stream)


def math_questions():
    # The two archived Inkling-V runs include the numerical labels for all 714 items.
    records = {}
    for folder in ("coda_trajectory", "coda_more_math"):
        for line in (RESULTS / folder / f"{VAR}.jsonl").read_text().splitlines():
            row = json.loads(line)
            dataset = row.get("dataset", row.get("task"))
            if dataset not in ("GSM8K", "SVAMP"):
                continue
            key = f"{dataset}:{row['id']}"
            assert key not in records
            records[key] = (
                dataset,
                row.get("final") or row["values"][-1],
                min(4, len(row["target_ids"])),
                row["target_ids"][-1],
            )
    assert len(records) == 714
    return records


def reference_answers(questions):
    # Count only out-of-evaluation IDs, with the same 0-999 integer restriction.
    remaining = defaultdict(list)
    for i, line in enumerate((ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()):
        gold = json.loads(line)["answer"].split("#### ")[-1].strip().replace(",", "")
        if f"GSM8K:{i}" not in questions and re.fullmatch(r"[0-9]{1,3}", gold):
            remaining["GSM8K"].append(gold)
    for row in json.loads((ROOT / "data/svamp.json").read_text()):
        gold = row["Answer"]
        if f"SVAMP:{row['ID']}" not in questions and 0 <= gold <= 999 and int(gold) == gold:
            remaining["SVAMP"].append(str(int(gold)))
    return remaining


def frequency_sets(model, remaining, positions, greedy):
    # For 1-3 digit numbers, the first piece covers up to 1, 2 or 3 digits.
    # Recover the ID dictionary from clean numeric decodes, never their frequencies.
    width = {VAR: 3, "inkling-2-mini": 3, "parcae-770m": 2}.get(model, 1)
    ids = {}
    for key, trace in greedy.items():
        for output, top in zip(trace, positions[key]["top10"], strict=True):
            value = output["text"].strip().removesuffix(".")
            if value == output["answer"] and re.fullmatch(r"[0-9]{1,3}", value):
                prefix = value[:width]
                previous = ids.setdefault(prefix, top[0])
                assert previous == top[0]
    assert len(set(ids.values())) == len(ids)
    for dataset, answers in remaining.items():
        counts = Counter(x[:width] for x in answers)
        common = sorted(counts, key=lambda x: (-counts[x], int(x)))[:5]
        yield dict(
            model=model,
            dataset=dataset,
            n=len(answers),
            digits_per_piece=width,
            pieces=" ".join(common),
            counts=" ".join(str(counts[x]) for x in common),
            token_ids=" ".join(str(ids[x]) for x in common),
        )


def changed_interval(blocks, draws=5000):
    """Resample questions within strata, recomputing donors and the changed subset."""
    rng = np.random.default_rng(7391)
    numerator, denominator = np.zeros(draws), np.zeros(draws)
    for top, final in blocks:
        n = len(top)
        hits = (final[:, None, None] == top[None, :, :]).any(axis=2)
        own = hits.diagonal().copy()
        np.fill_diagonal(hits, False)
        # All copies of the recipient ID are excluded from its donor pool.
        weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
        shuffled = np.einsum("bj,ij->bi", weights, hits) / (n - weights)
        selected = weights * (final != top[:, 0])
        numerator += (selected * (own - shuffled)).sum(axis=1)
        denominator += selected.sum(axis=1)
    return np.quantile(100 * numerator / denominator, [0.025, 0.975])


def candidate_results(questions):
    remaining = reference_answers(questions)
    groups = defaultdict(list)
    for key, (dataset, value, steps, _) in questions.items():
        groups[dataset, len(value), steps].append(key)
    checks = json.loads((ROLES / "summary/exp1_answer.json").read_text())
    summaries, frequencies = [], []
    for model, check in checks.items():
        r = json.loads((ROLES / model / "meta.json").read_text())["R"]
        positions, greedy = (read_run(model, k) for k in ("answer_pos", "greedy"))
        assert positions.keys() == questions.keys() == greedy.keys()
        common = {}
        for row in frequency_sets(model, remaining, positions, greedy):
            frequencies.append(row)
            common[row["dataset"]] = set(map(int, row["token_ids"].split()))
        for first, last in [(1, r), (3, 5), (5, 10)] if model == VAR else [(1, r)]:
            top = {k: v["top10"][first - 1][:5] for k, v in positions.items()}
            records, blocks = [], []
            for (dataset, _, _), keys in groups.items():
                # Exact expectation of a within-stratum permutation with no fixed points.
                counts = Counter(t for k in keys for t in top[k])
                assert len(keys) > 1
                blocks.append(
                    (
                        np.array([top[k] for k in keys]),
                        np.array([positions[k]["top10"][last - 1][0] for k in keys]),
                    )
                )
                for k in keys:
                    y = positions[k]["top10"][last - 1][0]
                    own = int(y in top[k])
                    changed = y != top[k][0]
                    # Sensitivity: keep the original top choice, swap only the four alternatives.
                    u = top[k][0]
                    fixed = (
                        1.0
                        if not changed
                        else sum(y in [t for t in top[j] if t != u][:4] for j in keys if j != k)
                        / (len(keys) - 1)
                    )
                    subsets = ["all"]
                    if changed:
                        subsets.append("changed")
                        if model == VAR:
                            subsets.append(
                                "corrected" if y == questions[k][3] else "changed_to_wrong"
                            )
                    for subset in subsets:
                        records.append(
                            dict(
                                subset=subset,
                                own=own,
                                freq=int(y in common[dataset]),
                                fixed=fixed,
                                shuffle=(counts[y] - own) / (len(keys) - 1),
                            )
                        )
            for subset, data in pd.DataFrame(records).groupby("subset"):
                lo, hi = changed_interval(blocks) if subset == "changed" else (None, None)
                if first == 1 and subset == "changed":
                    assert len(data) == check["n_changed"]
                    assert np.isclose(data.own.mean(), check["changed_final_in_loop1_top5"][0])
                summaries.append(
                    dict(
                        model=model,
                        first=first,
                        last=last,
                        subset=subset,
                        n=len(data),
                        hits=data.own.sum(),
                        coverage=data.own.mean(),
                        shuffled=data.shuffle.mean(),
                        frequent=data.freq.mean(),
                        keep_first_shuffle_four=data.fixed.mean(),
                        excess_pp=100 * (data.own - data.shuffle).mean(),
                        changed_low_pp=lo,
                        changed_high_pp=hi,
                    )
                )
    return pd.DataFrame(summaries), pd.DataFrame(frequencies)


def bridge_results():
    data = pd.read_csv(RESULTS / "bridge_transfer/paired_cases.csv")
    data = data[(data.source == "entity_only") & (data["view"] == "ordinary")].copy()
    assert data.groupby("group").size().tolist() == [2] * 88
    clean = (data.bridge_clean == data.bridge_orig) & (data.final_clean == data.final_orig)
    rng = np.random.default_rng(3771)
    draws = rng.integers(0, 88, (10000, 88))
    for arm in ("target", "orthogonal"):
        b = data["bridge_" + arm] == data.bridge_cf
        f = data["final_" + arm] == data.final_cf
        for subset, mask in (("all", clean | ~clean), ("both_clean_correct", clean)):
            cells = pd.DataFrame(dict(bf=b & f, b_only=b & ~f, f_only=~b & f, neither=~b & ~f))
            groups = cells.mul(mask, axis=0).groupby(data.group).sum().to_numpy()
            bf, b_only, f_only, neither = groups.sum(axis=0)
            p, q = bf / (bf + b_only), f_only / (f_only + neither)
            a, c, d, e = groups[draws].sum(axis=1).T
            # An empty conditional group has no defined rate.
            ok = ((a + c) > 0) & ((d + e) > 0)
            diff = a[ok] / (a + c)[ok] - d[ok] / (d + e)[ok]
            lo, hi = np.quantile(100 * diff, [0.025, 0.975])
            yield dict(
                arm=arm,
                subset=subset,
                n=mask.sum(),
                both=bf,
                bridge_only=b_only,
                final_only=f_only,
                neither=neither,
                final_if_bridge=p,
                final_if_no_bridge=q,
                gap_pp=100 * (p - q),
                low_pp=lo,
                high_pp=hi,
                valid_draws=ok.sum(),
            )


def depth_results(questions):
    # Report per-item accuracy on the same prompts at 3, 5 and 10 passes.
    greedy = read_run(VAR, "greedy")
    math = pd.DataFrame(
        {d: [greedy[k][d - 1]["answer"] == v[1] for k, v in questions.items()] for d in (3, 5, 10)}
    )
    raw = pd.read_csv(RESULTS / f"paired_multihop/{VAR}.csv.gz")
    raw = raw[(raw.arm == "composed") & raw.loop.isin([3, 5, 10])]
    facts = raw.assign(ok=raw.pred == raw.gold).pivot(
        index=["group", "id"], columns="loop", values="ok"
    )
    assert len(facts) == 220 and not facts.isna().any().any()
    rng = np.random.default_rng(913)
    for task, data in (("math", math), ("MQuAKE", facts)):
        for start, end in ((3, 5), (5, 10)):
            change = data[end].astype(int) - data[start].astype(int)
            groups = change.groupby(level=0).agg(["sum", "size"]).to_numpy()
            draws = rng.integers(0, len(groups), (10000, len(groups)))
            delta, n = groups[draws].sum(axis=1).T
            lo, hi = np.quantile(100 * delta / n, [0.025, 0.975])
            yield dict(
                model=VAR,
                task=task,
                first=start,
                last=end,
                n=len(data),
                groups=len(groups),
                correct_first=data[start].sum(),
                correct_last=data[end].sum(),
                fixed=(change > 0).sum(),
                lost=(change < 0).sum(),
                gain_pp=100 * change.mean(),
                low_pp=lo,
                high_pp=hi,
            )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    items = math_questions()
    candidates, frequencies = candidate_results(items)
    for name, frame in [
        ("candidates", candidates),
        ("frequencies", frequencies),
        ("bridge", pd.DataFrame(bridge_results())),
        ("depth", pd.DataFrame(depth_results(items))),
    ]:
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6f")
