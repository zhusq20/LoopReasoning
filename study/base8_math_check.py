"""Hold fixed the 714 inputs, batched numerical readout and padding of review 2."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from loop_roles import pass_b, build
from review2_pass_c import load_engine
from review2_inkling import first_passes, questions, write_data
from score_base8 import OUT, RESULTS, BASE, R

DEST = OUT / "matched_math"


def read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


@torch.inference_mode()
def run(weights):
    DEST.mkdir(exist_ok=True)
    old = read(RESULTS / "review2/inkling_base/base_math.json.gz")
    raw = read(RESULTS / "loop_roles" / BASE / "answer_pos.json.gz")
    e = load_engine(BASE, weights)
    rows = questions(e)
    item = build(e)
    assert [(r["key"], r["ids"]) for r in rows] == [(r["key"], r["ids"]) for r in item]
    digest = hashlib.sha256(
        json.dumps([(q["key"], q["ids"], q["cands"]) for q in rows]).encode()
    ).hexdigest()
    assert digest == old["metadata"]["input_sha256"]
    assert e.pad == 199999 and e.tk.pad_token_id == old["metadata"]["pad"] == 199998

    def collect(pad, k):
        path = DEST / f"first_{pad}.json.gz"
        e.pad, e.K = pad, k
        if not path.exists():
            write_data(path, first_passes(e, rows))
        return read(path)

    eos = collect(199999, R)
    pad = collect(199998, 12)
    info = []
    for i in range(R):

        def changes(a, b):
            return sum(a[k][i][0] != b[k][i][0] for k in a)

        info.append(
            dict(
                loop=i + 1,
                n=len(rows),
                combined_change=changes({k: v["top10"] for k, v in raw.items()}, eos),
                pad_only=changes(eos, pad),
                vs_review=changes(pad, old["first"]),
            )
        )
    print(info, flush=True)
    pd.DataFrame(info).to_csv(DEST / "first_check.csv", index=False)

    def greedy(k):
        path = DEST / f"greedy_{k}.json.gz"
        e.K = k
        if not path.exists():
            write_data(
                path,
                pass_b(e, rows, 8, {q: [x[0] for x in p[:k]] for q, p in pad.items()}),
            )
        return read(path)

    short = greedy(R)
    print("short matches", sum(short[k] == old["greedy"][k] for k in short), flush=True)
    assert all(short[k] == old["greedy"][k] for k in short)
    full = greedy(12)
    records = []
    for q in rows:
        key = q["key"]
        for i in range(12):
            a = full[key][i]
            s = short[key][i] if i < R else None
            records.append(
                dict(
                    key=key,
                    loop=i + 1,
                    correct=(a["how"] == "done" and a["answer"] == q["values"][-1]),
                    answer=a["answer"],
                    how=a["how"],
                    ref_equal=None
                    if s is None
                    else (s["how"], s["answer"]) == (a["how"], a["answer"]),
                )
            )
    frame = pd.DataFrame(records)
    frame.to_csv(DEST / "cases.csv.gz", index=False)
    frame.groupby("loop").agg(
        n=("key", "size"),
        right=("correct", "sum"),
        accuracy=("correct", "mean"),
        equal_short=("ref_equal", lambda x: x.sum(min_count=1)),
    ).to_csv(DEST / "summary.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    run(p.parse_args().weights)
