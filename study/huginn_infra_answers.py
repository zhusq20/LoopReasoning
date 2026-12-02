"""Complete the missing Huginn row of the common 128-question generated-KV experiment."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from kv_rounds import Decoder, EXAMPLES, LIMIT, dataset, run_batch
from run import AutoModelForCausalLM


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    tk = Tokenizer.from_file(str(a.weights / "tokenizer.json"))
    rows = dataset()
    m = AutoModelForCausalLM.from_pretrained(
        a.weights, dtype=torch.bfloat16, device="cuda"
    ).eval()
    length = max(
        len(
            tk.encode(
                EXAMPLES + "Q: " + r["question"] + "\nA:", add_special_tokens=False
            ).ids
        )
        for r in rows
    )
    d = Decoder(
        m,
        a.batch,
        length + 1 + LIMIT,
        "huginn-0125",
        shared_sources=(1, 16, 32),
        target_depth=32,
    )
    seen = (
        {json.loads(line)["id"] for line in a.out.read_text().splitlines()}
        if a.out.exists()
        else set()
    )
    with a.out.open("a") as f:
        validate = True
        for start in range(0, len(rows), a.batch):
            if start // a.batch % a.shards != a.shard:
                continue
            group = rows[start : start + a.batch]
            if all(r["id"] in seen for r in group):
                continue
            items, checks = run_batch(d, tk, group, validate)
            validate = False
            for x in items:
                pos = x["common_prefix"]
                row = dict(
                    id=x["id"],
                    gold=x["gold"],
                    arms=x["arms"],
                    positions=len(pos) + 1,
                    agreement=[
                        1 + sum(t["full"] == t["shared"][j] for t in pos)
                        for j in range(3)
                    ],
                )
                if checks:
                    row["validation"] = checks
                f.write(json.dumps(row) + "\n")
            f.flush()
            print(start, flush=True)


if __name__ == "__main__":
    main()
