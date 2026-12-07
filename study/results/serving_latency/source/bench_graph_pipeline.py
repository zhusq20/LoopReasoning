"""Ouro-1.4B native RLT at fixed request concurrency, with recurrent graph replay counts."""

import argparse
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from vllm_rlt import (
    CacheConfig,
    ExecutionConfig,
    SamplingParams,
    SchedulerConfig,
    SpeculativeConfig,
)
from vllm_rlt.engine.stage_engine import StageEngine
from vllm_rlt.models import AutoModelForCausalLM
from kv_rounds import ROOT


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--batch", type=int, choices=(1, 4, 16), required=True)
    ap.add_argument("--draft", type=int, choices=(0, 1, 2), required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    gold = [
        json.loads(s) for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    proto = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    tk = Tokenizer.from_file(str(a.weights / "tokenizer.json"))

    def ids(i):
        text = proto["examples"] + proto["template"].format(
            question=gold[i]["question"]
        )
        return tk.encode(text, add_special_tokens=False).ids

    batch = a.batch
    model = AutoModelForCausalLM.from_pretrained(
        a.weights, device="cuda", dtype=torch.bfloat16
    ).eval()
    stage = StageEngine(
        model,
        cache_config=CacheConfig(num_blocks=4096),
        scheduler_config=SchedulerConfig(
            max_num_seqs=batch, max_num_batched_tokens=8192
        ),
        execution_config=ExecutionConfig(
            cuda_graphs=True,
            cuda_graph_max_batch_size=batch * 4,
            cuda_graph_max_graphs=64,
            packed_prefill=False,
        ),
        speculative_config=SpeculativeConfig(
            num_speculative_tokens=4 // a.draft - 1,
            draft_loops=a.draft,
            target_loops=4,
            mode="pipeline",
        )
        if a.draft
        else None,
        attention_backend="triton",
    )
    params = SamplingParams(
        max_tokens=24, min_loops=4, max_loops=4, temperature=0, ignore_eos=True
    )
    runner = stage.speculative_runner if a.draft else stage.model_runner
    graph = runner.graphs

    def measure(items):
        prompts = [ids(i) for i in items]
        captures = graph.captures
        replays = graph.replays
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i, prompt in zip(items, prompts):
            stage.add_request(str(i), prompt, params)
        ready = None
        outputs = {}
        while stage.has_unfinished_requests():
            for out in stage.step():
                if out.finished:
                    outputs[int(out.request_id)] = out.token_ids
            if ready is None:
                counts = [
                    len(outputs[i])
                    if i in outputs
                    else len(stage.scheduler.requests[str(i)].generated_token_ids)
                    for i in items
                ]
                if min(counts) >= 1:
                    torch.cuda.synchronize()
                    ready = time.perf_counter()
                    at_ready = counts
        torch.cuda.synchronize()
        end = time.perf_counter()
        assert set(outputs) == set(items) and all(
            len(v) == 24 for v in outputs.values()
        )
        assert at_ready == [1] * batch, f"mixed prefill and decode: {at_ready}"
        assert graph.replays > replays
        return dict(
            ids=items,
            tokens=[outputs[i] for i in items],
            tokens_at_ready=at_ready,
            decode_s=end - ready,
            seconds=end - start,
            graph_replays=graph.replays - replays,
            captures=graph.captures - captures,
        )

    try:
        warm = [i for i in range(len(gold)) if i not in proto["ids"]][:batch]
        measure(warm)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        done = (
            {tuple(json.loads(s)["ids"]) for s in a.out.read_text().splitlines()}
            if a.out.exists()
            else set()
        )
        with a.out.open("a") as f:
            for start in range(0, 128, batch):
                items = proto["ids"][start : start + batch]
                if tuple(items) not in done:
                    row = measure(items)
                    # New decode row counts can first occur after a rejection. Exclude
                    # the one-time graph capture cost from warmed serving measurements.
                    if row["captures"]:
                        row = measure(items)
                        if row["captures"]:
                            raise RuntimeError("CUDA graph sizes did not stabilize")
                    print(
                        json.dumps(dict(draft=a.draft, batch=batch, **row)),
                        file=f,
                        flush=True,
                    )
    finally:
        stage.close()


if __name__ == "__main__":
    main()
