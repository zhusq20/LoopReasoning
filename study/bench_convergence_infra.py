"""Pair real greedy speculation and KV-sharing interventions across seven checkpoints."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from convergence_infra_engine import InklingRunner, NativeRunner

ROOT = Path(__file__).resolve().parent
LIMIT = 24


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def run_arm(runner, ids, depth, draft_depth, speculative, limit):
    cap = len(ids) + limit + 2
    start = now()
    target = runner.stream(depth, len(ids), cap)
    outputs = target.step(ids, last=True)
    if speculative:
        draft = runner.stream(draft_depth, len(ids), cap)
        draft.step(ids, last=True)
        if hasattr(target, "enable_rollback"):
            target.enable_rollback()
    ready = now()
    pending = outputs[:]
    hits = proposed = target_calls = 0
    while len(outputs) < limit:
        target_calls += 1
        if not speculative or len(outputs) + 1 == limit:
            outputs.extend(target.step(outputs[-1:]))
            continue
        candidate = draft.step(pending, last=True)[0]
        verdict, bonus = target.step([outputs[-1], candidate])
        hit = candidate == verdict
        target.finish_verify(not hit)
        pending = [verdict, bonus] if hit else [verdict]
        outputs.extend(pending)
        hits += hit
        proposed += 1
    end = now()
    assert len(outputs) == limit
    return dict(
        tokens=outputs,
        prefill_s=ready - start,
        decode_s=end - ready,
        seconds=end - start,
        accepted=hits,
        proposed=proposed,
        decode_loop_steps=target_calls * depth + proposed * draft_depth,
    )


def replay(runner, ids, tokens, depth, source):
    cache = runner.stream(depth, len(ids), len(ids) + len(tokens) + 2, source)
    assert cache.step(ids, last=True) == tokens[:1]
    out = [cache.step([x])[0] for x in tokens[:-1]]
    equal = [int(a == b) for a, b in zip(out, tokens[1:])]
    sizes = {}
    if hasattr(cache, "storage"):
        sizes["allocated_attention_bytes"] = sum(
            t.nbytes for t in cache.storage.values()
        )
    return dict(
        positions=len(equal), matches=sum(equal), match_by_position=equal, **sizes
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--matched-depth", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    old = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    proto = json.loads((ROOT / "results/convergence_infra/protocol.json").read_text())
    data = [
        json.loads(line)
        for line in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    available = [i for i in range(len(data)) if i not in old["ids"]]
    test = random.Random(12032026).sample(available, 32)
    warm = next(i for i in available if i not in test)
    tk = Tokenizer.from_file(str(args.weights / "tokenizer.json"))
    depth = 2 if args.matched_depth else proto["target_depth"][args.model]
    d = max(1, depth // 2)
    ink = args.model.startswith(("inkling", "tml-"))
    runner = (InklingRunner if ink else NativeRunner)(args.model, args.weights)

    def encode(i):
        prompt = old["examples"] + old["template"].format(question=data[i]["question"])
        ids = tk.encode(prompt, add_special_tokens=False).ids
        return [runner.bos] + ids if runner.bos is not None else ids

    eos = set()
    for filename in ("config.json", "generation_config.json"):
        f = args.weights / filename
        if f.exists():
            v = json.loads(f.read_text()).get("eos_token_id")
            if v is not None:
                eos.update(v if isinstance(v, list) else [v])
    if args.model == "parcae-770m":
        eos.add(1)
    ids = encode(warm)
    runner.seed(warm, len(ids) + LIMIT + 2)
    for arm in (False, True):
        run_arm(runner, ids, depth, d, arm, 6)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    completed = (
        {json.loads(line)["id"] for line in args.out.read_text().splitlines()}
        if args.out.exists()
        else set()
    )
    with args.out.open("a") as f:
        for j, i in enumerate(test[: args.count]):
            if j % args.shards != args.shard or i in completed:
                continue
            ids = encode(i)
            runner.seed(i, len(ids) + LIMIT + 2)
            row = dict(
                model=args.model,
                id=i,
                depth=depth,
                draft_depth=d,
                prompt_n=len(ids),
                prompt_sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                gpu=torch.cuda.get_device_name(),
            )
            for spec in (False, True) if (j // args.shards) % 2 == 0 else (True, False):
                result = run_arm(runner, ids, depth, d, spec, LIMIT)
                result["eos_seen"] = any(t in eos for t in result["tokens"])
                row["spec" if spec else "ar"] = result
            tokens = row["ar"]["tokens"]
            row["shared"] = {
                str(k): replay(runner, ids, tokens, depth, k)
                for k in sorted({1, d, depth})
            }
            if j // args.shards == 0:
                full = replay(runner, ids, tokens, depth, None)
                assert full["matches"] == LIMIT - 1
                row["full_replay"] = full
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(i, row["spec"]["accepted"], row["spec"]["proposed"], flush=True)


if __name__ == "__main__":
    main()
