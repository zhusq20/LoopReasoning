"""Run the same one-proposal policy through a natural GSM8K answer boundary."""

import argparse
import json
import random
from decimal import Decimal
from pathlib import Path

import torch
from tokenizers import Tokenizer
from bench_convergence_infra import ROOT, now
from convergence_infra_engine import InklingRunner, NativeRunner
from kv_rounds import LIMIT, score, stop_reason


def solve(runner, ids, R, d, spec, stop, limit):
    p = len(ids)
    cap = p + limit + 2
    start = now()
    target = runner.stream(R, p, cap)
    out = target.step(ids, last=True)
    if spec:
        draft = runner.stream(d, p, cap)
        draft.step(ids, last=True)
        if hasattr(target, "enable_rollback"):
            target.enable_rollback()
    ready = now()
    pending = out[:]
    reason = stop(out)
    accepted = proposed = target_calls = 0
    while not reason and len(out) < limit:
        target_calls += 1
        if spec and len(out) + 1 < limit:
            y = draft.step(pending, last=True)[0]
            verdict, bonus = target.step([out[-1], y])
            hit = verdict == y
            accepted += hit
            proposed += 1
            target.finish_verify(not hit)
            pending = [verdict, bonus] if hit else [verdict]
        else:
            pending = target.step(out[-1:])
        for token in pending:
            out.append(token)
            reason = stop(out)
            if reason:
                break
    end = now()
    return dict(
        tokens=out,
        reason=reason or "limit",
        seconds=end - start,
        prefill_s=ready - start,
        decode_s=end - ready,
        accepted=accepted,
        proposed=proposed,
        decode_loop_steps=target_calls * R + proposed * d,
    )


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(1)
    old = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    proto = json.loads((ROOT / "results/convergence_infra/protocol.json").read_text())
    data = [
        json.loads(x) for x in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    available = [i for i in range(len(data)) if i not in old["ids"]]
    previous = set(random.Random(12032026).sample(available, 32))
    sample = random.Random(12042026).sample(
        [i for i in available if i not in previous], 16
    )
    warm = next(i for i in available if i not in previous and i not in sample)
    tk = Tokenizer.from_file(str(args.weights / "tokenizer.json"))
    eos = set()
    for filename in ["config.json", "generation_config.json"]:
        f = args.weights / filename
        if f.exists():
            v = json.loads(f.read_text()).get("eos_token_id")
            if v is not None:
                eos.update(v if isinstance(v, list) else [v])
    if args.model == "parcae-770m":
        eos.add(1)
    runner = (
        InklingRunner if args.model.startswith(("tml-", "inkling")) else NativeRunner
    )(args.model, args.weights)
    R = proto["target_depth"][args.model]
    d = max(1, R // 2)
    done = (
        {json.loads(line)["id"] for line in args.out.read_text().splitlines()}
        if args.out.exists()
        else set()
    )
    with args.out.open("a") as f:
        for j, i in enumerate([warm, *sample], start=-1):
            if j >= 0 and (j % args.shards != args.shard or i in done):
                continue
            prompt = old["examples"] + old["template"].format(
                question=data[i]["question"]
            )
            ids = tk.encode(prompt, add_special_tokens=False).ids
            if runner.bos is not None:
                ids = [runner.bos] + ids
            gold = data[i]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            limit = 6 if j < 0 else LIMIT
            runner.seed(i, len(ids) + limit + 2)
            row = dict(
                model=args.model,
                id=i,
                depth=R,
                draft_depth=d,
                prompt_n=len(ids),
                gold=gold,
            )
            for s in (False, True) if (j // args.shards) % 2 == 0 else (True, False):
                res = solve(
                    runner, ids, R, d, s, lambda out: stop_reason(tk, out, eos), limit
                )
                res["text"] = tk.decode(res["tokens"], skip_special_tokens=False)
                res["answer"] = score(res["text"], res["reason"])
                res["correct"] = res["answer"] is not None and Decimal(
                    res["answer"]
                ) == Decimal(gold)
                row["spec" if s else "ar"] = res
            if j >= 0:
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(i, flush=True)


if __name__ == "__main__":
    main()
