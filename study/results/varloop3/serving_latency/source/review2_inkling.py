"""Paired fixed-depth Inkling 2 Mini checkpoints, before and after post-training."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import torch
from loop_roles import pass_b, pass_c, batches
from loop_roles_data import load_items, answer_tokens
from review2_beam import search
from review2_matched import paths_for, joint_scores
from review2_pass_c import load_engine, score
from score_review2 import math_questions
from review2_stability import OUT as STABILITY, run_cohort

OUT = STABILITY.parent / "inkling_base"
ARCH = "inkling-2-mini"
CHECKPOINTS = json.loads((OUT / "checkpoints.json").read_text())


def write_data(path, data):
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(data, f, allow_nan=False)
    tmp.replace(path)


def questions(engine):
    items = load_items()
    reference = math_questions()
    assert len(items) == len(reference) == 714
    rows = []
    for idx, q in enumerate(items):
        prompt = q["question"] + "\nGive only the final number.\nThe answer is "
        gold = q["values"][-1]
        assert gold == reference[q["key"]][1]
        prefix, ids = answer_tokens(engine.backend, prompt, gold)
        assert ids and engine.backend.decode(prefix + ids) == prompt + gold
        rows.append(
            dict(q, prompt=prompt, ids=prefix, seed=idx + 1301, cands={gold: ids})
        )
    return rows


def first_passes(engine, rows):
    first = {}
    for chunk in batches(rows, 8):
        seqs = [q["ids"] for q in chunk]
        read = [[len(x) - 1] for x in seqs]
        for z, _ in engine.run(seqs, engine.K, read):
            top5 = torch.cat(z).topk(5).indices.tolist()
            for q, top in zip(chunk, top5, strict=True):
                first.setdefault(q["key"], []).append(top)
    return first


def propose(engine, rows):
    engine.K = 1
    found = {}
    for chunk in batches(rows, 8):
        for r in search(engine, chunk, 16, include_pool=True):
            found[r["key"]] = r
        if len(found) % 160 == 0:
            print("proposed", len(found), flush=True)
    pools = {k: r["pool"] for k, r in found.items()}
    scored = score(engine, rows, pools, 32)
    for key, r in found.items():
        scores = scored[key]
        order = sorted(scores, key=lambda n: scores[n][0], reverse=True)
        r["search_top5"] = r["numbers"]
        r["numbers"] = order[:5]
        r["pool"] = scores
        r["tokens"] = [scores[n][1] for n in r["numbers"]]
        r["logp"] = [scores[n][0] for n in r["numbers"]]
        r["possible_miss"] = (
            r["upper_bound"] is not None and r["upper_bound"] >= r["logp"][-1]
        )
        r["tie"] = len(order) > 5 and scores[order[5]][0] == r["logp"][-1]
    return found


@torch.inference_mode()
def run_math(variant, path):
    info = CHECKPOINTS[variant]
    for name, digest in info["files_sha256"].items():
        with (path / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest, name
    config = json.loads((path / "config.json").read_text())["text_config"][
        "loop_config"
    ]
    assert (
        config["core_start"],
        config["core_end"],
        config["num_passes"],
        config["is_varloop"],
    ) == (6, 18, 3, False)
    engine = load_engine(ARCH, path)
    engine.K = engine.R
    rows = questions(engine)
    digest = hashlib.sha256(
        json.dumps([(q["key"], q["ids"], q["cands"]) for q in rows]).encode()
    ).hexdigest()
    check = [engine.verify_ink([q["ids"] for q in rows[:2]], k) for k in (1, 2, 3)]
    print("HF max abs error", check, flush=True)
    assert max(check) < 1e-4, check
    # Use an identical right padding token for both models.
    engine.pad = 199998
    scores = pass_c(engine, rows, 32)
    top = first_passes(engine, rows)
    greedy = pass_b(
        engine, rows, 8, {k: [t[0] for t in ranks] for k, ranks in top.items()}
    )
    assert scores.keys() == top.keys() == greedy.keys() and len(greedy) == 714
    metadata = dict(
        repo=info["repo"],
        revision=info["revision"],
        max_error=check,
        input_sha256=digest,
        pad=engine.pad,
    )
    write_data(
        OUT / f"{variant}_math.json.gz",
        dict(metadata=metadata, depth=scores, first=top, greedy=greedy),
    )
    print("depth and greedy complete", variant, flush=True)
    beam = propose(engine, rows)
    assert beam.keys() == greedy.keys()
    write_data(OUT / f"{variant}_beam.json.gz", beam)
    print("beam complete", variant, flush=True)
    paths = paths_for(engine, rows, beam, greedy=greedy)
    matched = joint_scores(engine, rows, paths, 32)
    write_data(OUT / f"{variant}_matched.json.gz", matched)
    print("complete", variant, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["stability", "math"])
    p.add_argument("variant", choices=CHECKPOINTS)
    p.add_argument("weights", type=Path)
    a = p.parse_args()
    info = CHECKPOINTS[a.variant]
    print(a.task, info["repo"], info["revision"], a.weights, flush=True)
    if a.task == "stability":
        run_cohort(ARCH, a.weights, info, OUT / f"{a.variant}_stability.csv", 768)
    else:
        run_math(a.variant, a.weights)
