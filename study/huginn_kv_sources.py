"""Complete the 32-pass Huginn donor sweep on the original 128-question manifest."""

import argparse
import gc
import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from continuous_kv_decode import ContinuousBatch
from convergence_infra_engine import NativeRunner
from kv_rounds import DATA, LIMIT, OUT, STOPS, save, score, stop_reason

DEPTH = BATCH = 32


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument(
        "--sources", type=int, nargs="+", required=True, help="0 = per-loop KV"
    )
    p.add_argument("--out", type=Path, default=OUT / "huginn-0125")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    assert all(0 <= s <= DEPTH for s in a.sources)
    proto = json.loads((OUT / "protocol.json").read_text())
    ids = proto["ids"]
    assert len(set(ids)) == len(ids) == 128
    runner = NativeRunner("huginn-0125", a.weights)
    tk = Tokenizer.from_file(str(a.weights / "tokenizer.json"))
    data = [json.loads(s) for s in DATA.read_text().splitlines()]
    prompts = {
        i: [
            runner.bos,
            *tk.encode(
                proto["examples"]
                + proto["template"].format(question=data[i]["question"]),
                add_special_tokens=False,
            ).ids,
        ]
        for i in ids
    }
    eos = {runner.model.config.eos_token_id}
    width = math.ceil(max(map(len, prompts.values())) / 16) * 16
    for source in a.sources:
        dest = a.out / f"source-{source:02}.json"
        if dest.exists():
            continue
        shared = source or None
        # Keep the same GEMM shapes, question groups and per-question initial
        # states in every arm. Every token runs all 32 recurrent passes.
        batch = ContinuousBatch(
            runner,
            [prompts[i] for i in ids[:BATCH]],
            ids[:BATCH],
            DEPTH,
            shared,
            width,
            LIMIT,
        )
        tokens = batch.first.clone()
        graph = torch.cuda.CUDAGraph()
        for _ in range(2):
            batch.step(tokens, 0)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            logits = batch.step(tokens, 0)
            tops = logits.argmax(-1)
        first = ids[0]
        runner.seed(first, len(prompts[first]) + LIMIT)
        ref = runner.stream(
            DEPTH, len(prompts[first]), len(prompts[first]) + LIMIT, shared
        )
        word = ref.step(prompts[first], last=True)[0]
        assert word == batch.replace(0, prompts[first], first)
        gate = []
        for _ in range(8):
            tokens[0] = word
            graph.replay()
            expected = ref.step([word], return_logits=True)[0].float()
            actual = logits[0].float()
            valid = torch.isfinite(expected)
            assert not torch.isnan(actual).any() and torch.equal(
                valid, torch.isfinite(actual)
            )
            err = (actual[valid] - expected[valid]).norm() / expected[valid].norm()
            word = int(expected.argmax())
            gate.append(dict(match=int(tops[0]) == word, rel_l2=float(err)))
        assert (
            sum(v["match"] for v in gate) >= 6 and max(v["rel_l2"] for v in gate) < 0.12
        ), gate
        del ref
        answers = []
        for start in range(0, len(ids), BATCH):
            items = ids[start : start + BATCH]
            words = [
                [batch.replace(row, prompts[item], item)]
                for row, item in enumerate(items)
            ]
            tokens.copy_(torch.tensor([w[0] for w in words], device="cuda"))
            reasons = [stop_reason(tk, w, eos) for w in words]
            for _ in range(1, LIMIT):
                if all(reasons):
                    break
                graph.replay()
                picked = tops.tolist()
                tokens.copy_(tops)
                for row, token in enumerate(picked):
                    if not reasons[row]:
                        words[row].append(token)
                        reasons[row] = stop_reason(tk, words[row], eos)
            for item, w, reason in zip(items, words, reasons, strict=True):
                reason = reason or "limit"
                text = tk.decode(w, skip_special_tokens=True)
                for marker in STOPS:
                    text = text.split(marker)[0]
                answer = score(text, reason)
                gold = (
                    data[item]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
                )
                answers.append(
                    dict(
                        item=item,
                        tokens=w,
                        reason=reason,
                        answer=answer,
                        correct=answer == gold,
                    )
                )
        save(
            dest,
            dict(
                model="huginn-0125",
                depth=DEPTH,
                source=source,
                batch=BATCH,
                width=width,
                cap=LIMIT,
                eos=list(eos),
                seed=proto["seed"],
                gpu=str(torch.cuda.get_device_properties(0).uuid),
                check=gate,
                finished=answers,
            ),
        )
        print(source, sum(x["correct"] for x in answers), len(answers), flush=True)
        del graph, tokens, logits, tops, batch
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
