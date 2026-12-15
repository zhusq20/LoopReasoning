"""Tune greedy draft depth on separate questions with full-depth verification."""

import argparse
import hashlib
import json
import os
import random
from decimal import Decimal
from pathlib import Path

import torch
from tokenizers import Tokenizer
from bench_convergence_infra import LIMIT, ROOT, run_arm
from bench_convergence_solutions import solve
from convergence_infra_engine import InklingRunner, NativeRunner
from kv_rounds import LIMIT as SOLUTION_LIMIT, score, stop_reason

OUT = ROOT / "results/draft_depth"


def choose(rows, candidates, calibration):
    times = {}
    for d in candidates:
        times[d] = sum(r["arms"][str(d)]["decode_s"] for r in rows)
    assert len(rows) == len(calibration) and {r["id"] for r in rows} == set(calibration)
    return min(times, key=lambda d: (times[d], d))


def read_rows(path):
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )


def freeze(out, engine, model, candidates, protocol):
    cal = read_rows(out / f"{engine}-{model}-calibration.jsonl")
    selected = choose(cal, candidates, protocol["calibration"])
    path = out / f"{engine}-{model}-decode-selection.json"
    record = dict(
        model=model,
        engine=engine,
        selected=selected,
        criterion="post-prefill decode_s",
        target=protocol["target"][model],
        cal_sha256=hashlib.sha256(
            (out / f"{engine}-{model}-calibration.jsonl").read_bytes()
        ).hexdigest(),
    )
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError(f"Calibration changed for {path}")
    else:
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(record) + "\n")
        tmp.replace(path)
    return selected


def order_for(arms, index, seed):
    order = list(arms)
    rng = random.Random(seed + index // len(order))
    rng.shuffle(order)
    offset = index % len(order)
    return order[offset:] + order[:offset]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("weights", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument(
        "--phase",
        choices=["calibration", "test", "solutions", "short", "math"],
        default="short",
    )
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    m = a.model
    proto = json.loads((OUT / "protocol.json").read_text())
    math_out = ROOT / "results/math_draft_transfer"
    if a.phase == "math":
        math_proto = json.loads((math_out / "protocol.json").read_text())
        math_items = {row["id"]: row for row in math_proto["items"]}
    old = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    data = [
        json.loads(line)
        for line in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    runner = (InklingRunner if m.startswith(("inkling", "tml-")) else NativeRunner)(
        m, a.weights
    )
    tk = Tokenizer.from_file(str(a.weights / "tokenizer.json"))
    eos = set()
    for fname in ["config.json", "generation_config.json"]:
        path = a.weights / fname
        if path.exists():
            v = json.loads(path.read_text()).get("eos_token_id")
            if v is not None:
                eos.update(v if isinstance(v, list) else [v])
    if m == "parcae-770m":
        eos.add(1)
    R = proto["target"][m]
    candidates = proto["candidates"][m]
    for phase in ["calibration", "test"] if a.phase == "short" else [a.phase]:
        if phase not in ("solutions", "math") and a.shards != 1:
            raise ValueError("Only the solution confirmation and MATH transfer use shards")
        if phase == "calibration":
            arms = [0, *candidates]
        else:
            selected = freeze(OUT if phase == "math" else a.out, "single", m, candidates, proto)
            arms = (
                sorted({0, selected, R // 2, proto["anchors"].get(m, selected)})
                if phase == "test"
                else [0, selected]
            )
        if phase == "math":
            *items, warmup = math_items
        else:
            items = proto["solution_test" if phase == "solutions" else phase]
            warmup = proto["warmup"]
        suffix = f"-{a.shard}" if phase in ("solutions", "math") else ""
        output_dir = math_out if phase == "math" and a.out == OUT else a.out
        path = output_dir / f"single-{m}-{phase}{suffix}.jsonl"
        done = {r["id"] for r in read_rows(path)}
        for j, i in enumerate([warmup, *items], -1):
            if j >= 0 and (j % a.shards != a.shard or i in done):
                continue
            if phase == "math":
                item = math_items[i]
                text = math_proto["prompt_prefix"] + item["question_and_answer_cue"]
                assert hashlib.sha256(text.encode()).hexdigest() == item["prompt_sha256"]
            else:
                text = old["examples"] + old["template"].format(question=data[i]["question"])
            ids = tk.encode(text, add_special_tokens=False).ids
            if runner.bos is not None:
                ids = [runner.bos] + ids
            limit = 6 if j < 0 else SOLUTION_LIMIT if phase == "solutions" else LIMIT
            runner.seed(i, len(ids) + limit + 2)
            gold = None if phase == "math" else data[i]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            row = dict(
                id=i,
                model=m,
                target=R,
                phase=phase,
                prompt_n=len(ids),
                prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                gpu=str(torch.cuda.get_device_properties(0).uuid),
                gold=gold,
                arms={},
            )
            for d in order_for(arms, max(j, 0) // a.shards, 715):
                if phase == "solutions":
                    result = solve(
                        runner,
                        ids,
                        R,
                        max(1, d),
                        bool(d),
                        lambda out: stop_reason(tk, out, eos),
                        limit,
                    )
                    result["text"] = tk.decode(
                        result["tokens"], skip_special_tokens=False
                    )
                    result["answer"] = score(result["text"], result["reason"])
                    result["correct"] = result["answer"] is not None and Decimal(
                        result["answer"]
                    ) == Decimal(gold)
                else:
                    result = run_arm(runner, ids, R, max(1, d), bool(d), limit)
                row["arms"][str(d)] = result
            if j >= 0:
                with path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(phase, i, flush=True)


if __name__ == "__main__":
    main()
