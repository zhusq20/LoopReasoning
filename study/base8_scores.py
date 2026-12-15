"""Validate item-level outputs for the eighth checkpoint and save per-figure tables."""

import argparse
import gzip
import json
import numpy as np
import pandas as pd
from score_base8 import OUT, BASE, RESULTS, R


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)


def math():
    from loop_roles import build
    from score_loop_roles import tokenizer
    from score_loop_roles import load, exp1, exp1_question, exp2_native, exp4

    data = load(BASE)
    rows = build(tokenizer(BASE))
    qids = {r["key"] for r in rows}
    assert qids == data["ans"].keys() == data["greedy"].keys() == data["cands"].keys()
    assert len(qids) == 714 and all(len(v) == 12 for v in data["greedy"].values())
    info, steps = exp1(BASE, data, rows)
    question, transitions = exp1_question(BASE, data, rows)
    native = exp2_native(BASE, data, rows)
    save("by_steps", exp4(BASE, data, rows, set(native["keys"])))
    save("transitions", steps)
    save("question_transitions", transitions)
    ref = json.load(gzip.open(RESULTS / "review2/inkling_base/base_math.json.gz", "rt"))
    assert qids == ref["greedy"].keys()
    table = []
    cases = []
    for i in range(12):
        old = ref["greedy"] if i < R else None
        for r in rows:
            q = r["key"]
            g = data["greedy"][q][i]
            y = g["answer"] if g["how"] == "done" else None
            cases.append(
                dict(
                    key=q,
                    loop=i + 1,
                    steps=r["steps"],
                    gold=r["values"][-1],
                    outcome=g["how"],
                    answer=y,
                    correct=y == r["values"][-1],
                    old_match=None
                    if old is None
                    else all(g[k] == old[q][i][k] for k in ("how", "answer")),
                    first_match=None
                    if old is None
                    else data["ans"][q]["top10"][i][0] == ref["first"][q][i][0],
                )
            )
    frame = pd.DataFrame(cases)
    frame.to_csv(OUT / "math_cases.csv.gz", index=False)
    for k, sub in frame.groupby("loop"):
        table.append(
            dict(
                loop=k,
                n=len(sub),
                correct=sub.correct.sum(),
                accuracy=sub.correct.mean(),
                complete=(sub.outcome == "done").sum(),
                old_match=sub.old_match.sum() if k <= R else None,
                first_match=sub.first_match.sum() if k <= R else None,
            )
        )
    save("math_depth", table)
    (OUT / "trajectory.json").write_text(
        json.dumps(dict(answer=info, question=question, native=native), indent=2) + "\n"
    )


def positions():
    from token_positions import input_dir
    from score_token_positions import summary, rollout

    path = input_dir(BASE)
    rows = [json.loads(s) for s in gzip.open(path / f"{BASE}.jsonl.gz", "rt")]
    save("positions", summary(BASE, rows))
    _, sampled = rollout(BASE)
    x = pd.read_csv(path / f"{BASE}_suffix_check.csv")
    assert len(x) == 144 and set(x.loop) == {1, 3}
    save(
        "position_checks",
        [
            dict(
                **sampled,
                suffix_checks=len(x),
                top_equal=x.top_equal.sum(),
                max_change=x.prob_change.abs().max(),
            )
        ],
    )


def subject():
    path = OUT / "subject"

    def read(name):
        return pd.DataFrame(
            json.loads(s) for s in gzip.open(path / (name + ".jsonl.gz"), "rt")
        )

    baseline = read("baseline")
    picked = read("steer2_twohop")
    n = min(150, len(baseline[~baseline.dev & baseline.correct]))
    assert len(picked) == n and not picked.dev.any() and picked.correct.all()
    table = read("steer2_span")
    assert len(table) == 9 * n and set(table.key) == set(picked.key)
    rows = []
    for (k, scope, when), g in table.groupby(["k", "scope", "when"]):
        assert len(g) == g.key.nunique() == n
        rows.append(
            dict(
                k=k, scope=scope, when=when, n=n, **g.category.value_counts().to_dict()
            )
        )
    save("spans", pd.DataFrame(rows).fillna(0))


def probes():
    p = RESULTS / BASE / "probe_bank"
    files = sorted(p.glob("group_*.npz"))
    assert len(files) == 375
    table = pd.read_csv(p / "readouts.csv")
    t = table.query(
        "split == 'test' and position == 'answer_prefix' and groups == 2000"
    ).copy()
    t = t[t.test_depth != 0]
    t["fit"] = np.where(
        t.train_depth == t.test_depth.astype(str), "per_loop", t.train_depth
    )
    t = t[t.fit.isin(["shared", "per_loop", "permuted"])]
    assert len(t) == 45
    save("probes", t)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("math", "positions", "subject", "probes"))
    globals()[p.parse_args().mode]()
