"""Answer changes evaluated separately with manuscript and review-2 output shapes."""

import gzip
import json
import numpy as np
import pandas as pd

from loop_roles_data import load_items
from score_base8 import OUT, BASE, RESULTS
from paper_depths import DEFAULTS
from score_loop_roles import order_event


def read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def run():
    rows = load_items()
    ids = [q["key"] for q in rows]
    assert len(ids) == len(set(ids)) == 714
    fact = pd.read_csv(OUT / "paired_multihop/trajectories.csv")
    fact = fact[fact.hop == 0]
    subsets = np.array([min(4, q["steps"]) for q in rows])
    results, endpoints = [], []
    for model, r in DEFAULTS.items():
        data = read(RESULTS / f"loop_roles/{model}/greedy.json.gz")
        runs = [("manuscript", data)]
        if model == BASE:
            locked = read(OUT / "matched_math/greedy_3.json.gz")
            assert (
                locked
                == read(RESULTS / "review2/inkling_base/base_math.json.gz")["greedy"]
            )
            expanded = read(OUT / "matched_math/greedy_12.json.gz")
            runs += [("review2", locked), ("answer_only_12", expanded)]
        for method, g in runs:
            assert set(ids) == g.keys()
            nums = [
                [c["answer"] if c["how"] == "done" else None for c in g[k]] for k in ids
            ]
            ok = np.array(
                [
                    [v == q["values"][-1] for v in values]
                    for values, q in zip(nums, rows)
                ]
            )
            first = sum(
                order_event(values, set(q["values"][:-1]), q["values"][-1], r)
                for q, values in zip(rows, nums)
            )
            acc = fact[(fact.model == model) & (fact.loop == r)]
            assert len(acc) == 1
            endpoints.append(
                dict(
                    model=model,
                    method=method,
                    loops=r,
                    fact_correct=round(float(acc.accuracy.iloc[0]) * 220),
                    math_correct=ok[:, r - 1].sum(),
                    intermediate_first=first,
                )
            )
            for steps in ("all", 2, 3, 4):
                mask = np.ones(len(rows), bool) if steps == "all" else subsets == steps
                for i in range(ok.shape[1]):
                    x = ok[mask, i]
                    y = ok[mask, i - 1]
                    results.append(
                        dict(
                            model=model,
                            method=method,
                            default=r,
                            loop=i + 1,
                            steps="4-6" if steps == 4 else steps,
                            n=len(x),
                            right=x.sum(),
                            accuracy=x.mean(),
                            fixes=(x & ~y).sum() if i else None,
                            losses=(~x & y).sum() if i else None,
                        )
                    )
    pd.DataFrame(results).to_csv(OUT / "all_math_depth.csv", index=False)
    points = pd.DataFrame(endpoints)
    points.to_csv(OUT / "all_endpoints.csv", index=False)
    print(points.to_string(index=False))


if __name__ == "__main__":
    run()
