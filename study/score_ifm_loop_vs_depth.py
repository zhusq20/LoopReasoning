"""Tabulate IFM answers and paired differences, resampling the 128 fact-chain groups."""

import csv
import json
from collections import Counter

import numpy as np

from ifm_loop_vs_depth import ARMS, DATA_SHA, KEYS, MODELS, OUT, questions


def write_table(filename, rows):
    with (OUT / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    source = questions()
    by_id = {r["id"]: r for r in source}
    # Fixed input order for the bootstrap draws. The two positions within a
    # group are the same case_ids in every model and arm.
    ordered = [r for r in source if r["arm"] == "composed"]
    groups = list(dict.fromkeys(r["group"] for r in ordered))
    cases = [r["case_id"] for group in groups for r in ordered if r["group"] == group]
    position = {case_id: i for i, case_id in enumerate(cases)}
    correct, tie_credit, tallies = {}, {}, []
    encoding = {}
    for name, (revision, digest) in MODELS.items():
        result = json.loads((OUT / f"{name}.json").read_text())
        meta, rows = result["metadata"], result["rows"]
        assert (meta["model"], meta["revision"], meta["manifest_sha256"], meta["dataset_sha256"]) == (
            name, revision, digest, DATA_SHA)
        assert len(rows) == len(by_id) and {r["id"] for r in rows} == by_id.keys()
        for r in rows:
            original = by_id[r["id"]]
            assert r["model"] == name and all(original[k] == r[k] for k in KEYS)
            scores = np.array(r["scores"])
            assert scores.shape == (5,) and np.isfinite(scores).all() and r["pred"] == scores.argmax()
            tokens = (r["prompt_tokens"], r["letter_ids"])
            assert encoding.setdefault(r["id"], tokens) == tokens
        for arm in ARMS:
            subset = [r for r in rows if r["arm"] == arm]
            hits = np.empty(len(position), dtype=int)
            shared = np.empty(len(position), dtype=float)
            for r in subset:
                idx = position[r["case_id"]]
                hits[idx] = int(r["pred"] == r["gold"])
                high = max(r["scores"])
                shared[idx] = (r["scores"][r["gold"]] == high) / r["scores"].count(high)
            correct[name, arm] = hits
            tie_credit[name, arm] = shared
            picks = Counter(r["pred"] for r in subset)
            tallies.append(dict(model=name, arm=arm, correct=hits.sum(), n=len(hits),
                                accuracy_pct=100 * hits.mean(),
                                **{letter: picks[i] for i, letter in enumerate("ABCDE")},
                                tied_top=sum(r["scores"].count(max(r["scores"])) > 1 for r in subset),
                                accuracy_pct_uniform_over_ties=100 * shared.mean()))

    draws = np.random.default_rng(20261202).integers(len(groups), size=(10000, len(groups)))
    contrasts = []

    def add(label, a, tie_rule="first_A_to_E"):
        group_means = a.reshape(len(groups), 2).mean(axis=1)
        lo, hi = np.percentile(100 * group_means[draws].mean(axis=1), [2.5, 97.5])
        contrasts.append(dict(contrast=label, tie_rule=tie_rule, delta_correct=a.sum(), n=a.size,
                              difference_pp=100 * a.mean(), ci_low_pp=lo, ci_high_pp=hi))

    original_gap = correct["ouro", "composed"] - correct["d112", "composed"]
    hinted_gap = correct["ouro", "bridge_given"] - correct["d112", "bridge_given"]
    add("ouro_minus_d112:composed_minus_bridge_given", original_gap - hinted_gap)
    for name in MODELS:
        add(f"{name}:bridge_given_minus_composed", correct[name, ARMS[1]] - correct[name, ARMS[0]])
    for a, b in (("ouro", "d112"), ("ouro", "d28"), ("d112", "d28")):
        for arm in ARMS:
            add(f"{a}_minus_{b}:{arm}", correct[a, arm] - correct[b, arm])

    # Sensitivity of the prespecified main contrast to ties in the BF16 scores.
    original_gap = tie_credit["ouro", ARMS[0]] - tie_credit["d112", ARMS[0]]
    hinted_gap = tie_credit["ouro", ARMS[1]] - tie_credit["d112", ARMS[1]]
    add("ouro_minus_d112:composed_minus_bridge_given", original_gap - hinted_gap, "uniform_over_ties")
    write_table("accuracy.csv", tallies)
    write_table("contrasts.csv", contrasts)


if __name__ == "__main__":
    summarize()
