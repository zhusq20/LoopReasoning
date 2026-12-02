"""Measure finite-depth state and attention-KV distances on the actual greedy continuations."""

import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from bench_convergence_infra import ROOT
from convergence_infra_engine import InklingRunner, NativeRunner


def seq_norm(x):
    return x.float().reshape(len(x), -1).norm(dim=-1)


def observe(runner, stream, ids, p, depth, draft, ink):
    states = {}
    with ExitStack() as hooks:
        if ink:
            tm = runner.model.model.language_model
            start, end = (
                runner.cfg.loop_layer_index_start,
                runner.cfg.loop_layer_index_end,
            )
            captures = []

            def boundary(module, args):
                captures.append(args[0][0, p:].detach())

            def end_pass(module, args, out):
                states[len(states) + 1] = torch.cat((captures[-1], out[0, p:]), dim=-1)

            width = runner.cfg.n_layers_per_attn_res_block
            assert end - start == 2 * width
            hooks.callback(
                tm.layers[start + width].register_forward_pre_hook(boundary).remove
            )
            hooks.callback(tm.layers[end - 1].register_forward_hook(end_pass).remove)
        else:
            original = runner.model.recurrent_prepared

            def trace(h, meta, cache, **kwargs):
                out = original(h, meta, cache, **kwargs)
                state = out[0][p:]
                if runner.boundary:
                    state = state.chunk(2, dim=-1)[0]
                states[cache.loop + 1] = state
                return out

            hooks.enter_context(patch.object(runner.model, "recurrent_prepared", trace))
        deep_top = stream.step(ids)
    assert len(states) == depth
    keys, values, basek, basev = (
        torch.zeros(len(ids) - p, device="cuda") for _ in range(4)
    )

    def add(a, b, acc, norm):
        acc.add_(seq_norm(a.float() - b.float()).square())
        norm.add_(seq_norm(b).square())

    if ink:
        for group in stream.groups:
            for attr, acc, norm in (("keys", keys, basek), ("values", values, basev)):
                pair = [
                    getattr(stream.cache.layers[group[z - 1]], attr)[
                        0, :, p:
                    ].transpose(0, 1)
                    for z in (draft, depth)
                ]
                add(*pair, acc, norm)
    else:
        for layer in runner.core:
            a, b = [
                stream.storage[layer, z - 1][:, p : len(ids)] for z in (draft, depth)
            ]
            add(a[0], b[0], keys, basek)
            add(a[1], b[1], values, basev)

    if ink:
        per_layer = {
            j: sum(getattr(layer, a)[:, :, 0].nbytes for a in ("keys", "values"))
            for j, layer in enumerate(stream.cache.layers)
            if getattr(layer, "keys", None) is not None
        }
        redundant = sum(per_layer[j] for group in stream.groups for j in group[1:])
        full_bytes = sum(per_layer.values())
    else:
        per_bank = {key: val[:, 0].nbytes for key, val in stream.storage.items()}
        full_bytes = sum(per_bank.values())
        redundant = sum(
            v
            for (layer, slot), v in per_bank.items()
            if layer in runner.core and slot > 0
        )

    def rel(num, den):
        return (num / den.clamp_min(1e-20)).sqrt().tolist()

    def step(a, b):
        return (
            seq_norm(states[b].float() - states[a].float())
            / seq_norm(states[a]).clamp_min(1e-20)
        ).tolist()

    return (
        deep_top[p:],
        dict(
            full_kv_bytes=[full_bytes] * len(deep_top[p:]),
            shared_kv_bytes=[full_bytes - redundant] * len(deep_top[p:]),
            state_d_to_R=step(draft, depth),
            state_last=step(depth - 1, depth),
            key_rel=rel(keys, basek),
            value_rel=rel(values, basev),
            kv_rel=rel(keys + values, basek + basev),
        ),
    )


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("weights", type=Path)
    ap.add_argument("rows", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    rows = [json.loads(s) for s in a.rows.read_text().splitlines()]
    assert len(rows) == 32
    old = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    questions = [
        json.loads(s) for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    tk = Tokenizer.from_file(str(a.weights / "tokenizer.json"))
    ink = a.model.startswith(("tml-", "inkling"))
    runner = (InklingRunner if ink else NativeRunner)(a.model, a.weights)
    with a.out.open("w", newline="") as f:
        writer = None
        for row in rows:
            i = row["id"]
            R = row["depth"]
            d = row["draft_depth"]
            prefix = old["examples"] + old["template"].format(
                question=questions[i]["question"]
            )
            ids = tk.encode(prefix, add_special_tokens=False).ids
            if runner.bos is not None:
                ids = [runner.bos] + ids
            p = len(ids)
            assert p == row["prompt_n"]
            path = ids + row["ar"]["tokens"][:-1]
            runner.seed(i, len(path) + 3)
            deep, measures = observe(
                runner, runner.stream(R, len(path), len(path) + 2), path, p, R, d, ink
            )
            shallow = runner.stream(d, len(path), len(path) + 2).step(path)[p:]
            for j, (u, v) in enumerate(zip(shallow, deep, strict=True)):
                r = dict(
                    model=a.model,
                    id=i,
                    position=j + 1,
                    shallow_top=u,
                    deep_top=v,
                    incremental_top=row["ar"]["tokens"][j + 1],
                    **{k: xs[j] for k, xs in measures.items()}
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=r)
                    writer.writeheader()
                writer.writerow(r)
            f.flush()


if __name__ == "__main__":
    main()
