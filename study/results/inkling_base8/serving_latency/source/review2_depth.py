"""Score the reference alone at every depth from 1 through the default."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from review2_pass_c import OUT, DEPTHS, build, load_engine, pass_c


@torch.inference_mode()
def run(name, path):
    engine = load_engine(name, path, archived=True)
    engine.K = engine.R
    rows = build(engine)
    assert len(rows) == len({q["key"] for q in rows}) == 714
    for q in rows:
        gold = q["values"][-1]
        q["cands"] = {gold: q["cands"][gold]}
    size = 16 if engine.family == "dory" or name == "huginn-0125" else 32
    scores = pass_c(engine, rows, size)
    assert len(scores) == 714
    dest = OUT / "depth" / f"{name}.json.gz"
    dest.parent.mkdir(exist_ok=True)
    with gzip.open(dest.with_suffix(".tmp"), "wt") as f:
        json.dump(scores, f, allow_nan=False)
    dest.with_suffix(".tmp").replace(dest)
    print("complete", name, len(scores), engine.K)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=DEPTHS)
    p.add_argument("weights", type=Path)
    args = p.parse_args()
    run(args.model, args.weights)
