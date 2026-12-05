"""Measure the mutable state and five-choice predictions in the same MQuAKE forward."""

import argparse
import csv
from collections import deque
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from data import ROOT
from loop_roles_engine import Engine

OUT = ROOT / "results/paired_multihop"
MODELS = (
    "ouro-1.4b",
    "ouro-2.6b",
    "huginn-0125",
    "parcae-770m",
    "tml-d24-varloop-research",
    "inkling-2-mini",
)
FIELDS = [
    "id",
    "case_id",
    "group",
    "hop",
    "arm",
    "loop",
    "tokens",
    "gold",
    "pred",
    "gold_logp",
    "top2_gap",
    "prefix_step",
    "answer_step",
    "prefix_lag2",
    "prefix_lag3",
]


def prepare(engine, row):
    prompt = row["prompt"]
    if engine.family == "ink":
        content = prompt.removesuffix("\nAnswer:") + "\nReply with the letter only."
        prompt = (
            engine.tk.apply_chat_template(
                [dict(role="user", content=content)],
                tokenize=False,
                reasoning_effort="none",
            )
            + "<|message_model|><|content_text|>"
        )
        assert not row.get("answer_lead")
    ids = engine.backend.encode(prompt, add_special_tokens=False).ids
    suffix = "" if engine.family == "ink" else " "
    exts = [
        engine.backend.encode(prompt + suffix + c, add_special_tokens=False).ids
        for c in "ABCDE"
    ]
    assert all(z[:-1] == ids for z in exts)
    return dict(**row, ids=ids, choices=[z[-1] for z in exts])


def states(engine, batch, depth):
    seqs = [r["ids"] for r in batch]
    if engine.family == "ink":
        ids, n, h, offset = engine._ink_setup(seqs)
        ends = torch.tensor(
            [j * n + len(s) - 1 for j, s in enumerate(seqs)], device="cuda"
        )
        for loop in range(1, depth + 1):
            meta = SimpleNamespace(
                positions=range(ids.numel()),
                graph_variant="first" if loop == 1 else "later",
            )
            h, _ = engine.model.recurrent_prepared(h, meta, None)
            z = engine._ink_exit(h, meta, ends)
            core = h[:, offset:-1].reshape(len(batch), n, -1)
            yield [v[: len(s)] for v, s in zip(core, seqs)], z
    else:
        cache, meta, h, width, offsets, lens = engine._rlt_setup(
            seqs, [1301 + r["case_id"] for r in batch]
        )
        ends = torch.tensor([a + n - 1 for a, n in zip(offsets, lens)], device="cuda")
        for _ in range(depth):
            h, _ = engine.model.recurrent_prepared(h, meta, cache, compute_gate=False)
            yield h[:, :width].split(lens), engine._rlt_exit(h, meta, cache, ends)


@torch.inference_mode()
def run(args):
    e = Engine(args.model, args.weights)
    rows = [
        prepare(e, json.loads(line))
        for line in (ROOT / "data/natural_khop.jsonl").read_text().splitlines()
    ]
    OUT.mkdir(exist_ok=True)
    dest = OUT / (args.model + ".csv.gz")
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt", newline="", compresslevel=3) as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(FIELDS)
        for composed in (False, True):
            subset = sorted(
                (r for r in rows if (r["arm"] == "composed") == composed),
                key=lambda r: len(r["ids"]),
            )
            depth = 128 if composed else 2 * e.R
            for a in range(0, len(subset), args.batch):
                batch = subset[a : a + args.batch]
                cols = torch.tensor([r["choices"] for r in batch], device="cuda")
                gold = torch.tensor([r["gold"] for r in batch], device="cuda")
                previous = deque(maxlen=3)
                for loop, (chunks, z) in enumerate(states(e, batch, depth), 1):
                    h = [v.float() for v in chunks]
                    score = z.gather(1, cols)
                    gap = score.topk(2).values
                    fields = [
                        score.argmax(1),
                        score.log_softmax(1).gather(1, gold[:, None])[:, 0],
                        gap[:, 0] - gap[:, 1],
                    ]
                    for lag, answer_only in (
                        (1, False),
                        (1, True),
                        (2, False),
                        (3, False),
                    ):
                        if len(previous) < lag:
                            fields.append(
                                torch.full((len(h),), float("nan"), device="cuda")
                            )
                        else:
                            old = previous[-lag]
                            fields.append(
                                torch.stack(
                                    [
                                        (v[-1] - b[-1]).norm() / b[-1].norm()
                                        if answer_only
                                        else (v - b).norm() / b.norm()
                                        for v, b in zip(h, old)
                                    ]
                                )
                            )
                    obs = torch.stack(fields, dim=1).tolist()
                    for r, row, v in zip(batch, obs, h):
                        pred, lp, margin, *movement = row
                        w.writerow(
                            [
                                r["id"],
                                r["case_id"],
                                r["group"],
                                r["k"],
                                r["arm"],
                                loop,
                                len(v),
                                r["gold"],
                                int(pred),
                                lp,
                                margin,
                                *movement,
                            ]
                        )
                    previous.append(h)
                if a % (args.batch * 16) == 0:
                    print(composed, a, len(subset), flush=True)
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("weights", type=Path)
    p.add_argument("--batch", type=int, default=8)
    run(p.parse_args())
