"""Measure official FlashLoop versus four-pass HF SDPA on the same GPU and inputs."""

import argparse
import csv
import hashlib
import random
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from flashloop import FlashLoopEngine
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
LABELS = "ABCD"


def format_question(row):
    lines = [row["question"]] + [
        f"{letter}. {choice}" for letter, choice in zip(LABELS, row["choices"]["text"])
    ]
    return "\n".join(lines) + "\nAnswer:"


def tensors_bytes(tensors):
    storage = {
        x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in tensors
    }
    return sum(storage.values())


@torch.inference_mode()
def measure(model, engine, ids, label_ids, mode, steps):
    if mode == "flashloop":
        engine.reset()
    torch.cuda.synchronize()
    initial = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if mode == "flashloop":
        logits = engine.prefill(ids).logits
    else:
        out = model(ids, use_cache=True, logits_to_keep=1, exit_at_step=3)
        cache, logits = out.past_key_values, out.logits[:, -1]
        del out
    token = logits.argmax(-1, keepdim=True)
    answer = logits[0, label_ids].argmax()
    torch.cuda.synchronize()
    pref = time.perf_counter()
    for _ in range(steps - 1):
        if mode == "flashloop":
            logits = engine.decode(token).logits
        else:
            out = model(
                token,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
                exit_at_step=3,
            )
            cache, logits = out.past_key_values, out.logits[:, -1]
            del out
        token = logits.argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    end = time.perf_counter()
    peak = torch.cuda.max_memory_allocated() - initial
    if mode == "flashloop":
        size = engine.state.cache.storage_bytes
        engine.reset()
    else:
        size = tensors_bytes(cache.key_cache + cache.value_cache)
    return dict(
        pred=LABELS[answer.item()],
        prefill_s=pref - start,
        total_s=end - start,
        kv_bytes=size,
        peak_extra_bytes=peak,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)

    def load():
        return (
            AutoModelForCausalLM.from_pretrained(
                a.model,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .cuda()
            .eval()
        )

    model, engine = load(), FlashLoopEngine(load())
    rows = [
        r
        for r in pq.read_table(ROOT / "data/arc_test.parquet").to_pylist()
        if len(r["choices"]["label"]) == 4 and r["answerKey"] in r["choices"]["label"]
    ]
    random.Random(1202).shuffle(rows)

    def gold(r):
        return LABELS[r["choices"]["label"].index(r["answerKey"])]

    def example(r):
        return format_question(r) + " " + gold(r) + "\n\n"

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    prefix = "".join(map(example, rows[:4]))
    label_enc = [encode(" " + c) for c in LABELS]
    assert all(len(x) == 1 for x in label_enc)
    label_ids = torch.tensor([x[0] for x in label_enc], device="cuda")
    tasks = []
    if a.profile:
        filler = encode("".join(map(example, rows[a.count + 4 :])))
        for i, length in enumerate((256, 1024, 4096)):
            for rep in range(4):
                suffix = encode(format_question(rows[4 + rep]))
                ids = filler[: length - len(suffix)] + suffix
                assert len(ids) == length
                tasks.append((i * 4 + rep, f"profile-{length}", rep, ids, "", 16))
    else:
        for i, r in enumerate(rows[4 : a.count + 4]):
            if i % a.shards == a.shard:
                tasks.append(
                    (i, r["id"], 0, encode(prefix + format_question(r)), gold(r), 1)
                )
    modes = ("hf_dense", "flashloop")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        writer = None
        warmed = set()
        for i, key, rep, tokens, target, steps in tasks:
            ids = torch.tensor([tokens], device="cuda")
            warm_key = (len(tokens) if a.profile else 0, steps)
            if warm_key not in warmed:
                for mode in modes:
                    measure(model, engine, ids, label_ids, mode, steps)
                warmed.add(warm_key)
            for mode in (
                modes
                if (i // a.shards if not a.profile else i) % 2 == 0
                else modes[::-1]
            ):
                metrics = measure(model, engine, ids, label_ids, mode, steps)
                row = dict(
                    item=key,
                    repeat=rep,
                    prompt_tokens=len(tokens),
                    generated_tokens=steps,
                    prompt_sha256=hashlib.sha256(
                        ids.cpu().numpy().tobytes()
                    ).hexdigest(),
                    mode=mode,
                    gold=target,
                    gpu=torch.cuda.get_device_name(),
                    **metrics,
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    main()
