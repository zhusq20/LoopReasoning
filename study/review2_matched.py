"""Score answers on matched questions, evaluating each distinct prefix just once."""

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from review2_pass_c import OUT, DEPTHS, build, load_engine, answer_tokens
from score_review2 import math_questions, read_run
from score_review2_pass_c import groups, load


def paths_for(engine, rows, beam, *, greedy=None):
    info = math_questions()
    groups_by_key = groups(info)
    if greedy is None:
        greedy = read_run(engine.name, "greedy")
    assert set(info) == set(beam) == set(greedy) == {q["key"] for q in rows}
    targets = {}
    for k, (_, gold, _, _) in info.items():
        final = greedy[k][engine.R - 1]
        targets[k] = {gold}
        if final["how"] == "done":
            targets[k].add(final["answer"])
    paths = {}
    for q in rows:
        k = q["key"]
        numbers = set(beam[k]["numbers"]).union(*(targets[j] for j in groups_by_key[k]))
        paths[k] = {}
        for num in sorted(numbers):
            prefix, ids = answer_tokens(engine.backend, q["prompt"], num)
            assert prefix == q["ids"] and ids, (k, num)
            assert all(engine.texts[i][:1].isdigit() for i in ids[1:])
            paths[k][num] = tuple(ids)
        assert len(paths[k]) == len(set(paths[k].values()))
    return paths


def prefix_scores(engine, rows, paths, batch):
    nodes = []
    for q in rows:
        children = defaultdict(set)
        for path in paths[q["key"]].values():
            for i, tok in enumerate(path):
                children[path[:i]].add(tok)
            children[path]  # also score the end of a number at a leaf
        for prefix, tokens in children.items():
            nodes.append((q, prefix, sorted(tokens)))
    nodes.sort(key=lambda x: len(x[0]["ids"]) + len(x[1]))
    result = {}
    for start in range(0, len(nodes), batch):
        chunk = nodes[start : start + batch]
        seqs = [q["ids"] + list(prefix) for q, prefix, _ in chunk]
        seeds = [q["seed"] for q, _, _ in chunk]
        z, _ = next(engine.run(seqs, 1, [[len(s) - 1] for s in seqs], seeds))
        lp = torch.cat(z).float().log_softmax(-1)
        v = min(lp.shape[-1], len(engine.digit_start))
        stop = lp[:, :v].masked_fill(engine.digit_start[:v], -torch.inf).logsumexp(-1)
        indices = [(i, t) for i, (_, _, ts) in enumerate(chunk) for t in ts]
        if indices:
            a, b = zip(*indices)
            values = iter(lp[list(a), list(b)].tolist())
        for (q, prefix, tokens), end in zip(chunk, stop.tolist(), strict=True):
            result[q["key"], prefix] = end, {t: next(values) for t in tokens}
        if start % (batch * 40) == 0:
            print("prefixes", start, len(nodes), flush=True)
    return result


def joint_scores(engine, rows, paths, size):
    scores = prefix_scores(engine, rows, paths, size)
    output = {}
    for key, nums in paths.items():
        logs = {}
        for num, ids in nums.items():
            logs[num] = scores[key, ids][0] + sum(
                scores[key, ids[:i]][1][t] for i, t in enumerate(ids)
            )
        assert sum(math.exp(lp) for lp in logs.values()) <= 1 + 1e-6
        output[key] = logs
    return output


@torch.inference_mode()
def run(name, path):
    engine = load_engine(name, path, archived=True)
    rows = build(engine)
    beam = load(OUT / f"{name}.jsonl.gz")
    paths = paths_for(engine, rows, beam)
    size = (
        16
        if engine.family == "dory" or name == "huginn-0125"
        else 32
        if engine.family == "ink"
        else 48
    )
    output = joint_scores(engine, rows, paths, size)
    dest = OUT / "matched" / f"{name}.json.gz"
    dest.parent.mkdir(exist_ok=True)
    with gzip.open(dest.with_suffix(".tmp"), "wt") as f:
        json.dump(output, f, allow_nan=False)
    dest.with_suffix(".tmp").replace(dest)
    print("complete", name, len(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=DEPTHS)
    p.add_argument("weights", type=Path)
    a = p.parse_args()
    run(a.model, a.weights)
