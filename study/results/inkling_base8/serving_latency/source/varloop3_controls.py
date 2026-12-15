"""Recompute endpoint-dependent controls on the original held-out splits."""

import argparse
import gzip
import json
import random
import re
from pathlib import Path
from types import SimpleNamespace

import loop_steer2 as steer
import numpy as np
import restore_review_bridge as restore
import torch
from edit_review_layers import batch
from review2_inkling_interventions import write
from review2_pass_c import load_engine
from review_layers import GROUPS, LAYERS, ROOT, sha
from review_layers import OUT as LAYERS_OUT
from run_varloop3 import OUT, VAR, R, verify
from score_review_layers import fit, read_states


@torch.inference_mode()
def subject(engine, source):
    assert (
        sha(source)
        == json.loads((OUT.parent / "provenance.json").read_text())["mquake_source"][
            "sha256"
        ]
    )
    rows = steer.twohop_items(engine, source)

    def stop(step, t, text, sofar):
        written = re.search(r"[A-Za-z0-9]", sofar) is not None
        return t == engine.pad or (
            written and ("\n" in text or (step >= 1 and text.strip() in (".", "")))
        )

    base = steer.greedy(
        engine,
        [dict(ids=r["ids"], seed=r["seed"], pushes=[]) for r in rows],
        8,
        10,
        stop,
    )
    records = [
        dict(
            key=r["key"],
            answer=a,
            dev=r["dev"],
            correct=steer.mentions(a, r["aliases"]),
            donor=r["donor"],
            direction="none",
        )
        for r, a in zip(rows, base, strict=True)
    ]
    test = [r for r in records if not r["dev"] and r["correct"]]
    random.Random(0).shuffle(test)
    test = test[:150]
    out = OUT / "subject"
    out.mkdir(exist_ok=True)
    for name, group in [("baseline", records), ("steer2_twohop", test)]:
        with gzip.open(out / (name + ".jsonl.gz"), "wt") as f:
            for r in group:
                print(json.dumps(r), file=f)
    print("three-loop eligible", len(test))
    steer.run_span(engine, SimpleNamespace(batch=8), out, source=source)


@torch.inference_mode()
def bridge(engine, path):
    old = restore.old
    lock = json.loads((old.OUT / "selection.json").read_text())
    assert sha(Path(old.__file__)) == lock["inference_sha256"]
    source = old.dataset()
    assert old.split_groups(source) == lock["split"]
    setting = tuple(lock["settings"][0])
    tk, model = engine.tk, engine.model
    restored, switched = [], []
    for part in range(4):
        keep = set(lock["split"]["heldout"][part::4])
        sample = sorted(
            [r for r in source if r["group"] in keep],
            key=lambda r: (r["group"], r["id"], r["task"]),
        )
        for i in range(0, len(sample), old.BATCH):
            rows = sample[i : i + old.BATCH]
            specs = old.batch_specs(tk, rows)
            n = max(len(s["ids"]) for arr in specs.values() for s in arr)
            spec = specs["implicit"]
            hist, meta = old.features(
                model, [s["ids"] for s in spec], n, tk.eos_token_id
            )
            ends = torch.tensor(
                [j * n + len(s["ids"]) - 1 for j, s in enumerate(spec)], device="cuda"
            )
            letters = torch.tensor([s["letters"] for s in spec], device="cuda")
            choice = old.read(model, hist[R], meta, ends, letters).argmax(-1).tolist()
            for r, y in zip(rows, choice, strict=True):
                switched.append(dict(id=r["id"], task=r["task"], cf=r["cf"], pred=y))
            restored.extend(restore.execute(model, tk, rows, setting, passes=R))
        print("restored", part)
    write(OUT / "restore.csv", restored, 176 * 10)
    write(OUT / "text_switch.csv", switched, 352)


@torch.inference_mode()
def edits(engine, cache):
    lock = json.loads((LAYERS_OUT / "selection.json").read_text())
    assert lock["fit_code"] == sha(ROOT / "score_review_layers.py")
    x, y, info = read_states(cache)
    assert lock["run"] == info
    enc = torch.tensor(
        np.eye(5, dtype=np.float32)[y[:4000]].reshape(4000, 15), device="cuda"
    )
    perm = np.random.default_rng(702).permutation(2000)
    both = torch.cat([enc, enc.reshape(2000, 2, 15)[perm].reshape(4000, 15)], 1)
    coefs = {}
    for j in [s["step"] for s in lock["sites"]] + [R * LAYERS - 1]:
        w, b = fit(x[:4000, j].float(), both)
        coefs[j] = w[:, :15].contiguous(), b[:15].contiguous()
    del x

    def generate():
        for start in range(2500 // GROUPS * GROUPS, 3000, GROUPS):
            yield from batch(
                engine.model.lm, engine.tk, start, cache, lock["sites"], coefs, passes=R
            )

    write(OUT / "edits.csv", generate(), 6000)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--bridge", action="store_true")
    args = p.parse_args()
    verify(args.weights)
    e = load_engine(VAR, args.weights)
    if args.bridge:
        bridge(e, args.weights)
    if args.cache:
        edits(e, args.cache)
    if args.source:
        subject(e, args.source)
    print("complete")
