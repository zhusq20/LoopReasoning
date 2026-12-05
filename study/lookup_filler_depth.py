"""Recheck the N-hop filler-length surface using literal repeated token IDs."""

import argparse
import csv
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer
from data import ROOT
from inkling_batch import PackedPrompt

OUT = ROOT / "results/paired_multihop"
LENGTHS = (0, 192, 256, 1024, 2048)


def lookup_sample():
    data = [
        json.loads(s)
        for s in (ROOT / "data/fictional1000.jsonl").read_text().splitlines()
    ]
    rng = random.Random(77143)
    return [
        r
        for k in range(1, 11)
        for r in rng.sample([r for r in data if r["k"] == k], 30)
    ]


def lookup_body(r):
    return r["prompt"].removesuffix("\nAnswer:") + "\nReply with the letter only."


def direct_ids(tk, row, count):
    chat = tk.apply_chat_template(
        [dict(role="user", content=lookup_body(row))],
        tokenize=False,
        reasoning_effort="none",
    )

    def enc(s):
        return tk.encode(s, add_special_tokens=False)

    end = tk.convert_tokens_to_ids("<|end_message|>")
    ids = enc(chat)
    assert ids[-1] == end
    (dot,) = enc(".")
    suffix = enc("<|message_model|><|content_text|>")
    return ids[:-1] + [dot] * count + [end] + suffix


@torch.inference_mode()
def run(args):
    tk = AutoTokenizer.from_pretrained(args.weights)
    model = PackedPrompt(args.weights)
    data = lookup_sample()[args.shard :: args.shards]
    letters = torch.tensor(
        [tk.encode(c, add_special_tokens=False)[0] for c in "ABCDE"], device="cuda"
    )
    assert all(len(tk.encode(c, add_special_tokens=False)) == 1 for c in "ABCDE")
    OUT.mkdir(exist_ok=True)
    dest = OUT / f"lookup_dots_{args.shard}_of_{args.shards}.csv"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "id",
                "hop",
                "dots",
                "loop",
                "gold",
                "option_pred",
                "free_id",
                "free_choice",
                "letter_logp",
            ]
        )
        for count in LENGTHS:
            indexed = sorted(
                [(direct_ids(tk, r, count), r) for r in data], key=lambda v: len(v[0])
            )
            for start in range(0, len(indexed), args.batch):
                pairs = indexed[start : start + args.batch]
                n = max(len(s) for s, r in pairs)
                ids = torch.tensor(
                    [s + [tk.pad_token_id] * (n - len(s)) for s, r in pairs],
                    device="cuda",
                )
                ends = torch.tensor(
                    [j * n + len(s) - 1 for j, (s, r) in enumerate(pairs)],
                    device="cuda",
                )
                h = model.prefill(ids)
                for d in range(1, 6):
                    meta = SimpleNamespace(
                        positions=range(ids.numel()),
                        graph_variant="first" if d == 1 else "later",
                    )
                    h, _ = model.recurrent_prepared(h, meta, None)
                    after = model.coda_hidden_prepared(h, meta, None)[ends]
                    z = model.lm.logit_softcap(model.lm.lm_head(after).float())
                    five = z[:, letters]
                    gold = torch.tensor([r["gold"] for s, r in pairs], device="cuda")
                    lp = five.log_softmax(-1).gather(1, gold[:, None])[:, 0]
                    for (_, r), p, f, v in zip(
                        pairs,
                        five.argmax(-1).tolist(),
                        z.argmax(-1).tolist(),
                        lp.tolist(),
                    ):
                        token = tk.decode([f]).strip()
                        free = "ABCDE".index(token) if token in list("ABCDE") else -1
                        writer.writerow(
                            [r["id"], r["k"], count, d, r["gold"], p, f, free, v]
                        )
                if start % (args.batch * 12) == 0:
                    stream.flush()
                    print(count, start, len(data), flush=True)
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--batch", type=int, default=4)
    args = p.parse_args()
    assert 0 <= args.shard < args.shards
    run(args)
