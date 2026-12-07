"""Let each depth's GSM8K draft end naturally under the same caps as the long-dot test."""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer

from convergence_infra_engine import InklingRunner
from inkling_finish_early import correct
from inkling_reasoning_length import render_question
from loop_cot_budget import complete, GSM_SHA
from lookup_filler_depth import OUT, ROOT


@torch.inference_mode()
def run(args):
    tk = AutoTokenizer.from_pretrained(args.weights, padding_side="left")
    model = InklingRunner("tml-d24-varloop-research", args.weights).model
    model.model.language_model.config.loop_num_passes = args.depth

    def enc(s):
        return tk.encode(s, add_special_tokens=False)

    stops = {tk.eos_token_id, tk.convert_tokens_to_ids("<|end_message|>")}
    switch = enc("<|end_message|><|message_model|><|content_text|>ANSWER: ")
    (dot,) = enc(".")
    source = (ROOT / "data/gsm8k_test.jsonl").read_bytes()
    assert hashlib.sha256(source).hexdigest() == GSM_SHA
    data = [json.loads(line) for line in source.splitlines()]
    ids = random.Random(50419).sample(range(len(data)), 128)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"long_gsm_d{args.depth}_{args.shard}_of_{args.shards}.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            [
                "task",
                "id",
                "condition",
                "budget",
                "actual",
                "depth",
                "gold",
                "answer",
                "ended",
                "correct",
                "draft_ended",
            ]
        )
        for batch in range(args.shard, 8, args.shards):
            indices = ids[16 * batch : 16 * batch + 16]
            prefix = [
                enc(
                    render_question(tk, data[i]["question"])
                    + "<|message_model|><|content_thinking|>"
                )
                for i in indices
            ]
            drafts, finished = complete(model, tk, prefix, 2048, stops)
            for mode in ["generated", "matched_dots"]:
                previous = None
                for cap in [192, 256, 1024, 2048]:
                    lens = [min(cap, len(d)) for d in drafts]
                    if lens != previous:
                        prompts = [
                            p + (d[:cap] if mode == "generated" else [dot] * n) + switch
                            for p, d, n in zip(prefix, drafts, lens)
                        ]
                        answers, ended = complete(model, tk, prompts, 16, stops)
                    previous = lens
                    for i, d, n, a, end, dend in zip(
                        indices, drafts, lens, answers, ended, finished
                    ):
                        g = data[i]["answer"].split("#### ")[-1]
                        ans = tk.decode(a)
                        w.writerow(
                            [
                                "GSM8K",
                                i,
                                mode,
                                cap,
                                n,
                                args.depth,
                                g,
                                ans,
                                end,
                                end and correct(ans, g),
                                dend and len(d) < cap,
                            ]
                        )
            stream.flush()
            print(batch, args.depth, max(map(len, drafts)), flush=True)
    temp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("depth", type=int, choices=[1, 3, 5])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    assert 0 <= args.shard < args.shards
    run(args)
