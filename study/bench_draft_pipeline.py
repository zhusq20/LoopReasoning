"""Choose one- or two-proposal depths in the project's frozen pipelined engine."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer
from loop_batch_bench import arm_config, enforce_precision
from loop_latency_worker import drive
from llm_memory_editability.loop_loopspec_decode import loopspec_decode_steps
from llm_memory_editability.loop_optimized_decode import (
    PackedLoopExecutor,
    SharedKVPool,
)
from llm_memory_editability.loop_tree_decode import (
    HuginnLoop,
    OuroLoop,
    tree_decode_steps,
)
from bench_draft_depth import OUT, ROOT, LIMIT, order_for, read_rows, choose, freeze


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("weights", type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--count-proposals", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    proto = json.loads((OUT / "protocol.json").read_text())
    old = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    data = [
        json.loads(line)
        for line in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    R = proto["target"][a.model]
    drafts = proto["pipeline_candidates"][a.model]
    model = (
        AutoModelForCausalLM.from_pretrained(
            a.weights,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        )
        .cuda()
        .eval()
    )
    model = enforce_precision(model, "bfloat16")
    tk = Tokenizer.from_file(str(a.weights / "tokenizer.json"))
    hug = a.model == "huginn-0125"
    if not hug:
        model.model.total_ut_steps = R
        model.early_exit_step = model.early_exit_threshold = None

    def encode(i):
        prompt = old["examples"] + old["template"].format(question=data[i]["question"])
        ids = tk.encode(prompt, add_special_tokens=False).ids
        return [model.config.bos_token_id] + ids if hug else ids

    seq = (
        max(
            len(encode(i))
            for i in [proto["warmup"], *proto["calibration"], *proto["test"]]
        )
        + LIMIT
        + R
        + 4
    )
    configs = {}
    bounds = {}
    for key in ["0:0", *drafts]:
        first, second = map(int, key.split(":"))
        mode = "loopspec-dual" if second else "wavefront" if first else "ar"
        configs[key] = arm_config(mode, R, max(1, first), second, 0)
        bounds[key] = (
            configs[key].physical_nodes if second else LIMIT + R + 2 if first else 1
        )
    nodes = max(bounds.values())
    pool = SharedKVPool(1, pad_decode_rows=False)
    if hug:
        # Reserve one independent coda KV bank for the active second depth.
        b = HuginnLoop(model, R, seq, nodes, 0, seq, extra_depths=(8,), kv_factory=pool)
        extra_bank = b.coda_extra[8]
    else:
        b = OuroLoop(model, R, seq, nodes, kv_factory=pool)
    b.position_limit = seq
    engine = PackedLoopExecutor([b], cuda_graph=False)
    for phase in ["counts"] if a.count_proposals else ["calibration", "test"]:
        if phase == "calibration":
            arms = ["0:0", *drafts]
        else:
            best = freeze(a.out, "pipeline", a.model, drafts, proto)
            singles = [k for k in drafts if k.endswith(":0")]
            cal = read_rows(a.out / f"pipeline-{a.model}-calibration.jsonl")
            single = choose(cal, singles, proto["calibration"])
            anchor = proto["anchors"][a.model]
            arms = sorted(
                {
                    "0:0",
                    best,
                    single,
                    f"{anchor}:0",
                    f"{R // 2}:0",
                    "4:8" if hug else "1:2",
                }
            )
        if phase == "counts":
            arms = [best]
            checked = {
                r["id"]: r["arms"][best]
                for r in read_rows(a.out / f"pipeline-{a.model}-test.jsonl")
            }
        path = a.out / f"pipeline-{a.model}-{phase}.jsonl"
        done = {r["id"] for r in read_rows(path)}
        for j, i in enumerate(
            [proto["warmup"], *proto["test" if phase == "counts" else phase]], -1
        ):
            if i in done:
                continue
            ids = encode(i)
            row = dict(
                id=i,
                model=a.model,
                target=R,
                phase=phase,
                prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                prompt_n=len(ids),
                arms={},
                gpu=str(torch.cuda.get_device_properties(0).uuid),
            )
            for k in order_for(arms, max(0, j), 789):
                first, second = map(int, k.split(":"))
                if hug:
                    b.coda_extra = {second: extra_bank} if second else {}
                fn = loopspec_decode_steps if second else tree_decode_steps
                limit = 8 if j < 0 else LIMIT
                steps = fn(
                    b, ids, configs[k], limit, set(), req_id=0, max_nodes=bounds[k]
                )
                torch.cuda.synchronize()
                start = time.perf_counter()
                tokens, stats = drive(b, engine, steps)
                elapsed = time.perf_counter() - start
                assert len(tokens) == limit
                assert stats.get("cap_skips", 0) == 0
                row["arms"][k] = dict(
                    tokens=tokens,
                    seconds=elapsed,
                    prefill_s=stats["prefill_s"],
                    decode_s=stats["decode_s"],
                    calls=stats["calls"],
                    committed_first=stats.get(
                        "accepted_first", stats.get("from_fill", 0)
                    ),
                    committed_second=stats.get("accepted_second", 0),
                    first_proposals=stats.get("first_proposals"),
                    second_proposals=stats.get("second_proposals"),
                )
            if phase == "counts" and j >= 0:
                for field in ["tokens", "calls", "committed_first", "committed_second"]:
                    assert row["arms"][best][field] == checked[i][field]
            if j >= 0:
                with path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(phase, i, flush=True)


if __name__ == "__main__":
    main()
