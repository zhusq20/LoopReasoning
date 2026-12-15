"""Rescore every proposed numerical string with the original pass C."""

import argparse
import gzip
import json
import math
from pathlib import Path

import torch

from loop_roles import pass_c, answer_tokens
from review2_beam import OUT as BEAM, DEPTHS, Engine, DEST, batches, build, search

OUT = BEAM.parent / "beam_pass_c"


def load_engine(name, path, *, archived=False):
    # Avoid staging two copies of the MoE checkpoint in CPU RAM.
    loaded = None
    if name.startswith(("tml-", "inkling")):
        from restore_review_bridge import Capture, load

        tokenizer, model = load(path)
        loaded = Capture(path, model), tokenizer
    engine = Engine(name, path, loaded=loaded)
    if archived:
        # These outputs are scored against the greedy run stored with its own depth.
        engine.R = json.loads((DEST / name / "meta.json").read_text())["R"]
    engine.K = 1
    return engine


def score(engine, questions, pool, batch):
    work = []
    for q in questions:
        cands = {}
        for number in pool[q["key"]]:
            prefix, ids = answer_tokens(engine.backend, q["prompt"], number)
            assert prefix == q["ids"] and ids, (q["key"], number)
            cands[number] = ids
        work.append(dict(q, cands=cands))
    raw = pass_c(engine, work, batch)
    result = {}
    for q in work:
        k = q["key"]
        result[k] = {n: (raw[k][n][0], ids) for n, ids in q["cands"].items()}
    return result


@torch.inference_mode()
def run(name, path):
    engine = load_engine(name, path, archived=True)
    rows = build(engine)
    assert len(rows) == len({q["key"] for q in rows}) == 714
    batch = json.loads((DEST / name / "meta.json").read_text())["batch"]
    proposals = {}
    for chunk in batches(rows, batch):
        for row in search(engine, chunk, 2 * batch, include_pool=True):
            proposals[row["key"]] = row
        if len(proposals) % 80 == 0:
            print("proposed", len(proposals), flush=True)
    pools = {k: r["pool"] for k, r in proposals.items()}
    # Score the search pool before accessing any evaluation targets.
    size = (
        32
        if engine.family == "ink"
        else 16
        if engine.family == "dory" or name == "huginn-0125"
        else 48
    )
    scored = score(engine, rows, pools, size)
    with gzip.open(DEST / name / "greedy.json.gz", "rt") as f:
        old = json.load(f)
    targets = {}
    for q in rows:
        k = q["key"]
        answer = old[k][engine.R - 1]
        targets[k] = [q["values"][-1]]
        if answer["how"] == "done" and answer["answer"] not in targets[k]:
            targets[k].append(answer["answer"])
    reference = score(engine, rows, targets, size)
    dest = OUT / f"{name}.jsonl.gz"
    with gzip.open(dest.with_suffix(".tmp"), "wt") as f:
        for q in rows:
            k = q["key"]
            r = proposals[k]
            candidates = scored[k]
            assert candidates.keys() == pools[k].keys()
            ranked = sorted(candidates, key=lambda n: candidates[n][0], reverse=True)
            best = ranked[:5]
            cutoff = candidates[best[-1]][0]
            bound = r["upper_bound"]
            ref = reference[k]
            result = dict(
                key=k,
                first=r["first"],
                numbers=best,
                logp=[candidates[n][0] for n in best],
                tokens=[candidates[n][1] for n in best],
                search_top5=r["numbers"],
                pool=candidates,
                upper_bound=bound,
                possible_miss=bound is not None and bound >= cutoff,
                boundary_tie=len(ranked) > 5 and candidates[ranked[5]][0] == cutoff,
                retokenized=sum(
                    toks != pools[k][n][1] for n, (_, toks) in candidates.items()
                ),
                target_logp={n: lp for n, (lp, _) in ref.items()},
                target_prob={n: math.exp(lp) for n, (lp, _) in ref.items()},
            )
            print(json.dumps(result, allow_nan=False), file=f)
    dest.with_suffix(".tmp").replace(dest)
    print("complete", name, len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=DEPTHS)
    p.add_argument("weights", type=Path)
    args = p.parse_args()
    run(args.model, args.weights)
