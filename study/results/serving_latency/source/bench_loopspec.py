"""Compare greedy AR and the frozen project implementation of LoopSpec on matching requests."""

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from loop_batch_bench import arm_config, enforce_precision
from loop_latency_worker import drive
from llm_memory_editability.loop_loopspec_decode import loopspec_decode_steps
from llm_memory_editability.loop_optimized_decode import (
    PackedLoopExecutor,
    SharedKVPool,
)
from llm_memory_editability.loop_tree_decode import OuroLoop, tree_decode_steps

ROOT = Path(__file__).resolve().parent
LIMIT = 24


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            a.model, trust_remote_code=True, torch_dtype=torch.bfloat16
        )
        .cuda()
        .eval()
    )
    model = enforce_precision(model, "bfloat16")
    model.model.total_ut_steps = 4
    model.early_exit_step = model.early_exit_threshold = None
    rows = [
        json.loads(s) for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    order = list(range(len(rows)))
    random.Random(1202).shuffle(order)

    def gold(i):
        return rows[i]["answer"].rsplit("####", 1)[1].strip().replace(",", "")

    demo = "".join(
        "Q: " + rows[i]["question"] + "\nAnswer: " + gold(i) + "\n\n" for i in order[:3]
    )

    def prompt(i):
        return tok.encode(
            demo + "Q: " + rows[i]["question"] + "\nAnswer:", add_special_tokens=False
        )

    stop = {tok.eos_token_id, *[tok.convert_tokens_to_ids("<|im_end|>")]}
    # Each comparator ends on the same single-token newline or native terminator.
    newline = tok.encode("\n", add_special_tokens=False)
    assert len(newline) == 1
    stop.add(newline[0])
    test_ids = order[3 + a.offset : 3 + a.offset + a.count]
    assert len(test_ids) == a.count
    seq = max(len(prompt(i)) for i in test_ids) + LIMIT + 8
    methods = ("ar", "loopspec-dual")
    engines = {}
    for mode in methods:
        config = arm_config(mode, 4, 1, 2, 0)
        nodes = 1 if mode == "ar" else config.physical_nodes
        b = OuroLoop(
            model, 4, seq, nodes, kv_factory=SharedKVPool(1, pad_decode_rows=False)
        )
        b.position_limit = seq
        engines[mode] = (b, PackedLoopExecutor([b], cuda_graph=False), config, nodes)

    def run(mode, ids):
        b, engine, config, nodes = engines[mode]
        fn = tree_decode_steps if mode == "ar" else loopspec_decode_steps
        with torch.inference_mode():
            return drive(
                b,
                engine,
                fn(b, ids, config, LIMIT, stop, cache=None, req_id=0, max_nodes=nodes),
            )

    for mode in methods:
        run(mode, prompt(order[0]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        writer = None
        for n, i in enumerate(test_ids):
            if n % a.shards != a.shard:
                continue
            ids = prompt(i)
            for mode in methods if n // a.shards % 2 == 0 else methods[::-1]:
                tokens, stats = run(mode, ids)
                text = tok.decode(tokens, skip_special_tokens=True)
                match = re.fullmatch(r"\s*\$?(-?[\d,]+(?:\.\d+)?)\.?\s*", text)
                value = match.group(1).replace(",", "") if match else ""
                row = dict(
                    item=i,
                    mode=mode,
                    prompt_tokens=len(ids),
                    gold=gold(i),
                    answer=value,
                    correct=int(bool(value) and float(value) == float(gold(i))),
                    tokens=" ".join(map(str, tokens)),
                    prompt_sha256=hashlib.sha256(str(ids).encode()).hexdigest(),
                    capped=int(len(tokens) == LIMIT and tokens[-1] not in stop),
                    prefill_s=stats["prefill_s"],
                    decode_s=stats["decode_s"],
                    first_accepted=stats.get("accepted_first", 0),
                    second_accepted=stats.get("accepted_second", 0),
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    main()
