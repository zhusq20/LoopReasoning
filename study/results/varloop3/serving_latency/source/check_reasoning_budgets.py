"""Hold length and question fixed to compare filler placement and generated drafts."""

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
from loop_cot_budget import BUDGETS, GSM_SHA, complete
from lookup_filler_depth import LENGTHS, OUT, ROOT, lookup_sample

FIELDS = [
    "task",
    "id",
    "hop",
    "condition",
    "budget",
    "actual",
    "depth",
    "answer",
    "gold",
    "ended",
    "correct",
]


@torch.inference_mode()
def run(args):
    tk = AutoTokenizer.from_pretrained(args.weights, padding_side="left")
    model = InklingRunner("tml-d24-varloop-research", args.weights).model
    model.model.language_model.config.loop_num_passes = args.depth

    def enc(s):
        return tk.encode(s, add_special_tokens=False)

    stop = tk.convert_tokens_to_ids("<|end_message|>")
    stops = {tk.eos_token_id, stop}
    thought = enc("<|message_model|><|content_thinking|>")
    switch = enc("<|end_message|><|message_model|><|content_text|>ANSWER: ")
    (dot,) = enc(".")
    raw = (ROOT / "data/gsm8k_test.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == GSM_SHA
    gsm = [json.loads(line) for line in raw.splitlines()]
    indices = random.Random(50419).sample(range(len(gsm)), 128)
    math_cases = [
        (
            i,
            enc(render_question(tk, gsm[i]["question"])),
            gsm[i]["answer"].split("#### ")[-1],
        )
        for i in indices
    ]
    OUT.mkdir(exist_ok=True)
    dest = OUT / f"controlled_budgets_d{args.depth}.csv"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(FIELDS)
        for b in LENGTHS:
            # Use the original matrix shape on the archived zero-budget setting.
            batch_size = 16 if b <= 256 else 4
            for start in range(0, len(math_cases), batch_size):
                part = math_cases[start : start + batch_size]
                assert all(p[-1] == stop for i, p, g in part)
                for site in ("user_dots", "thought_dots"):
                    if b == 0 and site == "thought_dots":
                        continue
                    prompts = [
                        (
                            p[:-1] + [dot] * b + [stop] + thought
                            if site == "user_dots"
                            else p + thought + [dot] * b
                        )
                        + switch
                        for i, p, g in part
                    ]
                    answers, ended = complete(model, tk, prompts, 16, stops)
                    for (i, p, g), ans, done in zip(part, answers, ended):
                        text = tk.decode(ans)
                        for tag in ("user_dots", "thought_dots") if b == 0 else (site,):
                            w.writerow(
                                [
                                    "GSM8K",
                                    i,
                                    "",
                                    tag,
                                    b,
                                    b,
                                    args.depth,
                                    text,
                                    g,
                                    done,
                                    done and correct(text, g),
                                ]
                            )
            print("gsm", b, flush=True)
        tasks = lookup_sample()
        for start in range(0, len(tasks), 16):
            part = tasks[start : start + 16]
            prefix = []
            for r in part:
                content = (
                    r["prompt"].removesuffix("\nAnswer:")
                    + "\nGive the final letter on its own last line as ANSWER: <letter>."
                )
                prompt = tk.apply_chat_template(
                    [dict(role="user", content=content)],
                    tokenize=False,
                    reasoning_effort=0.1,
                )
                prefix.append(enc(prompt) + thought)
            drafts, finished = complete(model, tk, prefix, max(BUDGETS), stops)
            for b in BUDGETS:
                for mode in ("generated", "matched_dots"):
                    if b == 0 and mode == "matched_dots":
                        continue
                    seqs = [
                        p
                        + (d[:b] if mode == "generated" else [dot] * min(b, len(d)))
                        + switch
                        for p, d in zip(prefix, drafts)
                    ]
                    answers, ended = complete(model, tk, seqs, 16, stops)
                    for r, d, ans, done in zip(part, drafts, answers, ended):
                        g = "ABCDE"[r["gold"]]
                        text = tk.decode(ans)
                        for tag in ("generated", "matched_dots") if b == 0 else (mode,):
                            w.writerow(
                                [
                                    "N-hop",
                                    r["id"],
                                    r["k"],
                                    tag,
                                    b,
                                    min(b, len(d)),
                                    args.depth,
                                    text,
                                    g,
                                    done,
                                    done and text.strip() == g,
                                ]
                            )
            stream.flush()
            if start % 64 == 0:
                print("lookup", start, len(tasks), flush=True)
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("depth", type=int, choices=[1, 3, 5])
    run(p.parse_args())
