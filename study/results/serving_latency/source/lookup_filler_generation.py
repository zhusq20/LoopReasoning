"""Greedily complete direct N-hop answers after an exact number of dot tokens."""

import argparse
import csv
from pathlib import Path

import torch
from transformers import AutoTokenizer
from convergence_infra_engine import InklingRunner
from loop_cot_budget import complete
from lookup_filler_depth import OUT, LENGTHS, lookup_sample, direct_ids


@torch.inference_mode()
def run(weights, depth):
    tk = AutoTokenizer.from_pretrained(weights, padding_side="left")
    model = InklingRunner("tml-d24-varloop-research", weights).model
    model.model.language_model.config.loop_num_passes = depth
    rows = lookup_sample()
    stops = {tk.eos_token_id, tk.convert_tokens_to_ids("<|end_message|>")}
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"lookup_completions_d{depth}.csv"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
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
        )
        for b in LENGTHS:
            ordered = sorted(
                [(direct_ids(tk, r, b), r) for r in rows], key=lambda a: len(a[0])
            )
            batch = 16 if b <= 256 else 8
            for i in range(0, len(rows), batch):
                part = ordered[i : i + batch]
                answers, ended = complete(model, tk, [s for s, r in part], 16, stops)
                for (_, r), ans, done in zip(part, answers, ended):
                    decoded = tk.decode(ans)
                    gold = "ABCDE"[r["gold"]]
                    writer.writerow(
                        [
                            "N-hop",
                            r["id"],
                            r["k"],
                            "direct_complete",
                            b,
                            b,
                            depth,
                            decoded,
                            gold,
                            done,
                            done and decoded.strip() == gold,
                        ]
                    )
            stream.flush()
            print(depth, b, flush=True)
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("depth", type=int, choices=[1, 3, 5])
    args = p.parse_args()
    run(args.weights, args.depth)
