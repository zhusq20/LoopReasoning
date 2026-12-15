"""Run the three-loop manuscript cohorts in an isolated directory."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from loop_roles import build, pass_b, pass_c
from paper_depths import VAR
from paper_depths import VAR_LOOPS as R
from restore_review_bridge import Capture, load
from review2_inkling import first_passes, propose, write_data
from review2_inkling_interventions import bridge, sites, write
from review2_matched import joint_scores, paths_for
from review2_pass_c import load_engine
from review2_stability import GRID, run_cohort

OUT = GRID.parent / "varloop3"
INFO = json.loads((GRID / "provenance.json").read_text())["models"][VAR]


def verify(path):
    config = json.loads((path / "config.json").read_text())["text_config"][
        "loop_config"
    ]
    assert config["is_varloop"] and config["num_passes"] == R == 3
    for name, digest in INFO["files_sha256"].items():
        with (path / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest, name


@torch.inference_mode()
def math_run(path):
    engine = load_engine(VAR, path)
    assert engine.R == R
    engine.K = R
    rows = build(engine)
    assert len(rows) == len({q["key"] for q in rows}) == 714
    for q in rows:
        gold = q["values"][-1]
        q["cands"] = {gold: q["cands"][gold]}
    error = [
        engine.verify_ink([q["ids"] for q in rows[:2]], k) for k in range(1, R + 1)
    ]
    print("HF max abs error", error)
    assert max(error) < 1e-4
    scores = pass_c(engine, rows, 32)
    top = first_passes(engine, rows)
    greedy = pass_b(engine, rows, 8, {k: [t[0] for t in v] for k, v in top.items()})
    assert greedy.keys() == scores.keys() == top.keys()
    digest = hashlib.sha256(json.dumps([(q["key"], q["ids"]) for q in rows]).encode())
    meta = dict(
        repo=VAR,
        revision=INFO["revision"],
        max_error=error,
        loops=R,
        input_sha256=digest.hexdigest(),
        pad=engine.pad,
    )
    write_data(
        OUT / "math.json.gz",
        dict(metadata=meta, depth=scores, first=top, greedy=greedy),
    )
    beam = propose(engine, rows)
    assert beam.keys() == greedy.keys()
    write_data(OUT / "beam.json.gz", beam)
    paths = paths_for(engine, rows, beam, greedy=greedy)
    write_data(OUT / "matched.json.gz", joint_scores(engine, rows, paths, 32))


@torch.inference_mode()
def interventions(path):
    tk, lm = load(path)
    model = Capture(path, lm)
    assert model.tm.config.loop_num_passes == R and model.config.is_varloop
    stats = {}
    for fn, n, k in [(bridge, 1056, 1056), (sites, 12000, 3000)]:
        task = fn.__name__
        normal = []
        digest = hashlib.sha256()
        write(OUT / f"{task}.csv", fn(tk, model, True, stats, normal, digest), n)
        write(OUT / f"{task}_clean.csv", normal, k)
        stats[task]["input_sha256"] = digest.hexdigest()
        print(task, stats[task])
        (OUT / "validation.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["math", "stability", "interventions"])
    p.add_argument("weights", type=Path)
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.task == "stability":
        run_cohort(VAR, a.weights, INFO, OUT / "stability.csv", 768)
    else:
        verify(a.weights)
        (math_run if a.task == "math" else interventions)(a.weights)
    print("complete", a.task)
