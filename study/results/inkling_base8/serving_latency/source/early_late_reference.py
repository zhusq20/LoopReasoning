"""Replay the fixed reference answer and measure round movement at each answer-predicting position."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from early_late_families import load_family
from early_late_ifm import (
    OUT,
    Runner,
    array,
    encode,
    first_read,
    json_dump,
    norm,
    records,
)
from early_late_inputs import prompt


def per_position(states, heads, gold, start):
    result = []
    for j, token in enumerate(gold):
        first = states[0][j].float()
        row = []
        for i, h in enumerate(states):
            obs = first_read(heads[i][j], token)
            prob = heads[i][j].float().softmax(-1)
            obs["top_probability"] = float(prob[obs["top"]])
            if i:
                obs["previous_top_probability"] = float(prob[row[-1]["top"]])
                p = states[i - 1][j].float()
                step = float(norm(h[j].float() - p))
                ref = float(norm(first))
                old = float(norm(p))
                obs.update(
                    step=step,
                    before=old,
                    fixed=step / ref if ref else None,
                    relative=step / old if old else None,
                )
            row.append(obs)
        result.append(dict(position=start + j, target=token, rounds=row))
    return result


@torch.inference_mode()
def main(a):
    torch.set_num_threads(1)
    basic = a.model in ("ouro", "d112", "d28")
    run = Runner(a.path) if basic else load_family(a.model, a.path)
    out = OUT / "eval" / a.model / "reference"
    out.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(records("eval")):
        if i % a.shards != a.shard:
            continue
        path = out / (r["id"] + ".json.gz")
        if path.exists():
            with gzip.open(path, "rt") as f:
                if json.load(f).get("schema", 1) >= 2:
                    continue
        if basic:
            ids, gold = encode(run.tk, r, "normal")
        else:
            p = prompt(r)
            ids = run.encode(p)
            full = run.encode(p + " " + r["answer"])
            assert full[: len(ids)] == ids
            gold = full[len(ids) :]
        pos = len(ids) - 1
        seq = ids + gold[:-1]
        states = []
        heads = []
        if basic:

            def obs(d, p, h):
                if d % run.span == 0:
                    states.append(h[0, pos:].clone())
                    heads.append(run.head(h[:, pos:])[0])

            run.forward(array(seq), observe=obs)
        else:
            h = run.begin(seq, r["id"])
            for k in range(1, run.R + 1):
                h = run.step(h, k)
                states.append(run.view(h)[pos:].clone())
                heads.append(run.read(h, list(range(pos, len(seq)))))
        json_dump(
            path,
            dict(
                schema=2,
                id=r["id"],
                dataset=r["dataset"],
                group=r["group"],
                gold_ids=gold,
                prompt_length=len(ids),
                positions=per_position(states, heads, gold, pos),
            ),
        )
        if i // a.shards % 256 == 0:
            print(a.model, i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("path", type=Path)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    main(p.parse_args())
