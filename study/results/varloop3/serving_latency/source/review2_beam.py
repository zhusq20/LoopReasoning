"""First-pass beam search with separate completed-number and prefix scores."""

import argparse
import gzip
import json
import math
import re
from pathlib import Path

import torch
from loop_roles import build, batches, MAX_TOKENS, DEST
from loop_roles_engine import DEPTHS, Engine

OUT = DEST.parent / "review2/beam"
WIDTH = 16


def expand(engine, paths, batch, first):
    # Each path is a question, an uncompleted digit-token prefix and its log P.
    for j in range(0, len(paths), batch):
        chunk = paths[j : j + batch]
        seqs = [r["ids"] + toks for r, toks, _ in chunk]
        read = [[len(s) - 1] for s in seqs]
        seeds = [r["seed"] for r, _, _ in chunk]
        z, _ = next(engine.run(seqs, 1, read, seeds))
        lp = torch.cat(z).float().log_softmax(-1)
        v = min(lp.shape[1], len(engine.digit_start))
        lp = lp[:, :v]
        stop = lp.masked_fill(engine.digit_start[:v], -torch.inf).logsumexp(-1)
        mask = engine.first_digit if first else engine.digit_start
        values, ids = lp.masked_fill(~mask[:v], -torch.inf).topk(WIDTH + 1)
        heads = lp.argmax(-1).tolist() if first else [None] * len(chunk)
        yield from zip(
            chunk, stop.tolist(), values.tolist(), ids.tolist(), heads, strict=True
        )


def search(e, questions, batch, *, include_pool=False):
    live = [(q, [], 0.0) for q in questions]
    finished = {q["key"]: {} for q in questions}
    omitted = {k: -math.inf for k in finished}
    pruned = omitted.copy()
    first = {}
    for depth in range(MAX_TOKENS + 1):
        if not live:
            break
        pending = {k: [] for k in finished}
        for (q, toks, score), stop, values, ids, head in expand(
            e, live, batch, depth == 0
        ):
            key = q["key"]
            if toks:
                match = re.match(r"\d+", e.backend.decode(toks).lstrip())
                if match:
                    number = match[0]
                    prev = finished[key].get(number, (-math.inf, []))
                    finished[key][number] = max(prev, (score + stop, toks))
            else:
                first[key] = head
            for value, token in zip(values, ids):
                if math.isfinite(value):
                    pending[key].append((score + value, toks + [token]))
        live = []
        for q in questions:
            key = q["key"]
            scores = sorted(finished[key].values(), reverse=True)
            cutoff = scores[4][0] if len(scores) >= 5 else -math.inf
            for i, (score, toks) in enumerate(sorted(pending[key], reverse=True)):
                if score < cutoff:
                    pruned[key] = max(pruned[key], score)
                    break
                if i == WIDTH or depth == MAX_TOKENS:
                    omitted[key] = max(omitted[key], score)
                    break
                live.append((q, toks, score))
    for k, numbers in finished.items():
        best = sorted(numbers, key=numbers.get, reverse=True)[:5]
        assert len(best) == 5
        record = dict(
            key=k,
            first=first[k],
            numbers=best,
            logp=[numbers[n][0] for n in best],
            tokens=[numbers[n][1] for n in best],
            possible_miss=omitted[k] >= numbers[best[-1]][0],
        )
        if include_pool:
            bound = max(pruned[k], omitted[k])
            record.update(
                pool=numbers, upper_bound=bound if math.isfinite(bound) else None
            )
        yield record


@torch.inference_mode()
def run(name, weights):
    engine = Engine(name, weights)
    questions = build(engine)
    assert len(questions) == 714
    batch = json.loads((DEST / name / "meta.json").read_text())["batch"]
    with gzip.open(DEST / name / "answer_pos.json.gz", "rt") as f:
        archived = json.load(f)
    dest = OUT / (name + ".jsonl.gz")
    with gzip.open(dest.with_suffix(".tmp"), "wt") as f:
        count = mismatches = uncertain = 0
        for chunk in batches(questions, batch):
            for row in search(engine, chunk, batch * 2):
                count += 1
                mismatches += row["first"] != archived[row["key"]]["top10"][0][0]
                uncertain += row["possible_miss"]
                print(json.dumps(row, allow_nan=False), file=f)
            print(
                name,
                count,
                "first_token_disagreements",
                mismatches,
                "uncertain",
                uncertain,
                flush=True,
            )
    assert count == 714
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=DEPTHS)
    p.add_argument("weights", type=Path)
    args = p.parse_args()
    run(args.model, args.weights)
