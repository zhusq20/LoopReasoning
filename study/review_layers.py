"""Capture answer-position outputs on the exact Figure 2a lookup tables."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from data import DOMAINS, ROOT, lookup
from lookup_replay import encode, load

OUT = ROOT / "results/review_layers"
PASSES = 10
LAYERS = 12
GROUPS = 8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(tk, start):
    rows = [
        r
        for i in range(start, min(start + GROUPS, 3000))
        for r in lookup(3, 1000 + i, True)
    ]
    seq, letters = [], []
    for r in rows:
        content = (
            r["prompt"].removesuffix("\nAnswer:") + "\nReply with the letter only."
        )
        s, choices = encode(tk, {"messages": [dict(role="user", content=content)]})
        seq.append(s)
        letters.append(choices)
    assert len(set(map(tuple, letters))) == 1
    width = max(map(len, seq))
    ids = torch.tensor(
        [s + [tk.eos_token_id] * (width - len(s)) for s in seq], device="cuda"
    )
    ends = torch.tensor([len(s) - 1 for s in seq], device="cuda")
    y = np.array([[DOMAINS[j].index(r["chain"][j]) for j in (1, 2, 3)] for r in rows])
    gold = np.array([r["gold"] for r in rows])
    assert (y[::2] != y[1::2]).all() and (gold[::2] != gold[1::2]).all()
    return ids, ends, torch.tensor(letters[0], device="cuda"), y, gold


def run_layers(model, ids, ends, letters, passes, callback):
    tm = model.model.language_model
    tm.config.loop_num_passes = passes
    batch = torch.arange(len(ids), device=ids.device)
    count = 0

    def hook(module, args, out):
        nonlocal count
        assert module is tm.layers[6 + count % LAYERS]
        callback(count, out, batch, ends)
        count += 1

    handles = [m.register_forward_hook(hook) for m in tm.layers[6:18]]
    try:
        unique, inv = ends.unique(sorted=True, return_inverse=True)
        z = model(input_ids=ids, logits_to_keep=unique, use_cache=False).logits
    finally:
        for handle in handles:
            handle.remove()
    assert count == LAYERS * passes
    return z[batch, inv].index_select(1, letters)


@torch.inference_mode()
def extract(model, tk, start, dest):
    ids, ends, letters, y, gold = sample(tk, start)
    states = []

    def record(step, out, batch, ends):
        states.append(out[batch, ends])

    z = run_layers(model, ids, ends, letters, PASSES, record)
    x = torch.stack(states, 1).half().cpu().numpy()
    assert x.shape == (len(ids), PASSES * LAYERS, 2304) and np.isfinite(x).all()
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez(f, x=x, y=y, gold=gold, z=z.cpu().numpy())
    dest.with_suffix(".tmp").replace(dest)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    a = arguments()
    t = time.monotonic()
    tk, model = load(a.weights)
    a.cache.mkdir(exist_ok=True, parents=True)
    info = dict(
        extract=sha(Path(__file__)),
        data=sha(ROOT / "data.py"),
        replay=sha(ROOT / "lookup_replay.py"),
        protocol=sha(OUT / "protocol.md"),
        torch=torch.__version__,
        transformers=transformers.__version__,
        groups=GROUPS,
        passes=PASSES,
        gpu=torch.cuda.get_device_name(),
    )
    meta = a.cache / f"extract_{a.shard}.json"
    if meta.exists():
        assert json.loads(meta.read_text()) == info
    meta.write_text(json.dumps(info, indent=2) + "\n")
    for i, g in enumerate(range(a.shard * GROUPS, 3000, a.shards * GROUPS)):
        path = a.cache / f"states_{g:04d}.npz"
        if not path.exists():
            extract(model, tk, g, path)
        if i % 10 == 0:
            print(g, round(time.monotonic() - t, 1), flush=True)
