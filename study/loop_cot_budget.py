"""Greedy GSM8K answers after capping each depth's own generated thinking message."""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import torch
from coda_trajectory import GSM_SHA
from convergence_infra_engine import InklingRunner
from inkling_finish_early import correct
from inkling_moe_eval import pack
from inkling_reasoning_length import render_question
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/loop_evidence"
BUDGETS = (0, 32, 96, 192)


def complete(model, tokenizer, seqs, limit, stops):
    ids, mask, pos = pack(seqs, tokenizer.pad_token_id)
    replies = [[] for _ in seqs]
    ended = [False] * len(seqs)
    cache = None
    for _ in range(limit):
        output = model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=pos,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = output.cache
        tokens = output.logits[:, -1].argmax(-1)
        for i, token in enumerate(tokens.tolist()):
            if not ended[i]:
                if token in stops:
                    ended[i] = True
                else:
                    replies[i].append(token)
        if all(ended):
            break
        ids = tokens[:, None]
        pos = pos[:, -1:] + 1
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
    return replies, ended


@torch.inference_mode()
def run(args):
    source = (ROOT / "data/gsm8k_test.jsonl").read_bytes()
    assert hashlib.sha256(source).hexdigest() == GSM_SHA
    data = [json.loads(line) for line in source.splitlines()]
    sample = random.Random(50419).sample(range(len(data)), 128)
    tk = AutoTokenizer.from_pretrained(args.weights, padding_side="left")
    model = InklingRunner("tml-d24-varloop-research", args.weights).model
    model.model.language_model.config.loop_num_passes = args.depth

    def encode(s):
        return tk.encode(s, add_special_tokens=False)

    stops = {tk.eos_token_id, tk.convert_tokens_to_ids("<|end_message|>")}
    switch = encode("<|end_message|><|message_model|><|content_text|>ANSWER: ")
    OUT.mkdir(exist_ok=True)
    dest = OUT / f"{args.mode}_depth_{args.depth}.csv"
    lengths = {}
    if args.mode == "filler":
        with (OUT / f"cot_depth_{args.depth}.csv").open() as source_file:
            lengths = {
                (int(r["id"]), int(r["budget"])): int(r["draft_tokens"])
                for r in csv.DictReader(source_file)
            }
        (dot,) = encode(".")
    with dest.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            lineterminator="\n",
            fieldnames=[
                "id",
                "depth",
                "budget",
                "draft_tokens",
                "draft_ended",
                "prompt_tokens",
                "switch_tokens",
                "answer_tokens",
                "answer_ended",
                "answer",
                "gold",
                "correct",
            ],
        )
        writer.writeheader()
        for start in range(0, len(sample), args.batch):
            indices = sample[start : start + args.batch]
            prompts = [
                encode(
                    render_question(tk, data[i]["question"])
                    + "<|message_model|><|content_thinking|>"
                )
                for i in indices
            ]
            if args.mode == "cot":
                drafts, finished = complete(model, tk, prompts, max(BUDGETS), stops)
            for budget in BUDGETS:
                if args.mode == "filler":
                    drafts = [[dot] * lengths[i, budget] for i in indices]
                    finished = [False] * len(indices)
                prefixes = [p + d[:budget] + switch for p, d in zip(prompts, drafts)]
                answers, ended = complete(model, tk, prefixes, 16, stops)
                for i, prompt, d, done, ids, stop in zip(
                    indices, prompts, drafts, finished, answers, ended
                ):
                    gold = data[i]["answer"].split("#### ")[-1]
                    answer = tk.decode(ids, skip_special_tokens=False)
                    writer.writerow(
                        dict(
                            id=i,
                            depth=args.depth,
                            budget=budget,
                            draft_tokens=min(budget, len(d)),
                            draft_ended=done and len(d) < budget,
                            prompt_tokens=len(prompt),
                            switch_tokens=len(switch),
                            answer_tokens=len(ids),
                            answer_ended=stop,
                            answer=answer,
                            gold=gold,
                            correct=stop and correct(answer, gold),
                        )
                    )
            stream.flush()
            print(start + len(indices), flush=True)
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("depth", type=int, choices=[1, 3, 5])
    parser.add_argument("--mode", choices=["cot", "filler"], default="cot")
    parser.add_argument("--batch", type=int, default=16)
    run(parser.parse_args())
