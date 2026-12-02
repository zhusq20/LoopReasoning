"""Physically compact generated attention KV on the same 23-token paths; time both layouts."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from bench_convergence_infra import ROOT, now
from convergence_infra_engine import InklingRunner, NativeRunner


def compact_inkling(stream, length):
    """Keep each prompt KV, then one generated bank per recurrent physical layer."""
    banks = []
    cursor = [0]
    for group in stream.groups:
        base = stream.cache.layers[group[stream.source - 1]]
        tails = [
            t.new_empty(t.shape[0], t.shape[1], length, t.shape[-1])
            for t in (base.keys, base.values)
        ]
        banks.extend(tails)
        for r, idx in enumerate(group, 1):
            layer = stream.cache.layers[idx]
            pk, pv = layer.keys, layer.values
            assert pk.shape[-2] + length < getattr(
                layer, "sliding_window", float("inf")
            )

            def update(
                k,
                v,
                *args,
                pk=pk,
                pv=pv,
                t=tails,
                copy=(r == stream.source),
                layer=layer,
                **kwargs
            ):
                assert k.shape[-2] == 1
                j = cursor[0]
                if copy:
                    t[0][:, :, j : j + 1].copy_(k)
                    t[1][:, :, j : j + 1].copy_(v)
                if hasattr(layer, "cumulative_length"):
                    layer.cumulative_length += 1
                return (
                    torch.cat((pk, t[0][:, :, :j], k), dim=-2),
                    torch.cat((pv, t[1][:, :, :j], v), dim=-2),
                )

            layer.update = update
            layer.get_seq_length = lambda p=pk.shape[-2]: p + cursor[0]
    stream.source = None  # the compact reader takes the place of mirroring
    return banks, cursor


def resident(stream, extra):
    if hasattr(stream, "storage"):
        blocks = list(stream.storage.values())
    else:
        blocks = [
            getattr(layer, k)
            for layer in stream.cache.layers
            for k in ("keys", "values")
            if getattr(layer, k, None) is not None
        ] + extra
    unique = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in blocks
    }
    return sum(unique.values())


def timed(r, ids, tokens, R, source, ink, compact=True):
    n = len(tokens) - 1
    p = len(ids)
    start = now()
    stream = r.stream(R, p, p + n, source)
    first = stream.step(ids, last=True)
    extra = []
    cursor = [0]
    if ink and source is not None and compact:
        extra, cursor = compact_inkling(stream, n)
    ready = now()
    agrees = []
    picks = []
    for token, target in zip(tokens[:-1], tokens[1:], strict=True):
        pick = stream.step([token])[0]
        picks.append(pick)
        agrees.append(int(pick == target))
        cursor[0] += 1
    end = now()
    assert first == tokens[:1]
    return dict(
        prefill_s=ready - start,
        decode_s=end - ready,
        time=end - start,
        kv_bytes=resident(stream, extra),
        agreement=agrees,
        picks=picks,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for key in ("model", "weights", "rows", "out"):
        p.add_argument(key, type=str if key == "model" else Path)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    rows = [json.loads(s) for s in a.rows.read_text().splitlines()]
    assert len(rows) == 32
    q = [
        json.loads(s) for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    old = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    tk = Tokenizer.from_file(str(a.weights / "tokenizer.json"))
    ink = a.model.startswith(("inkling", "tml-"))
    r = (InklingRunner if ink else NativeRunner)(a.model, a.weights)
    completed = (
        {json.loads(line)["id"] for line in a.out.read_text().splitlines()}
        if a.out.exists()
        else set()
    )
    warm = True
    with a.out.open("a") as f:
        for j, x in enumerate(rows):
            if j % a.shards != a.shard or x["id"] in completed:
                continue
            i = x["id"]
            R = x["depth"]
            d = x["draft_depth"]
            t = x["ar"]["tokens"]
            ids = tk.encode(
                old["examples"] + old["template"].format(question=q[i]["question"]),
                add_special_tokens=False,
            ).ids
            if r.bos is not None:
                ids = [r.bos] + ids
            r.seed(i, len(ids) + len(t) + 2)
            row = dict(model=a.model, id=i, prompt_n=len(ids))
            modes = (("full", None), ("compact", d))
            if warm:
                for mode, source in modes:
                    timed(r, ids, t[:4], R, source, ink)
                warm = False
            for mode, source in modes if (j // a.shards) % 2 == 0 else modes[::-1]:
                row[mode] = timed(r, ids, t, R, source, ink)
            if ink and j // a.shards < 2:
                mirrored = timed(r, ids, t, R, d, ink, compact=False)
                row["compact_vs_mirrored_ids"] = sum(
                    u == v
                    for u, v in zip(
                        row["compact"]["picks"], mirrored["picks"], strict=True
                    )
                )
                assert row["compact_vs_mirrored_ids"] == len(t) - 1
            row["reference_matches"] = sum(
                a == b
                for a, b in zip(
                    row["compact"]["agreement"],
                    x["shared"][str(d)]["match_by_position"],
                    strict=True,
                )
            )
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(i, row["reference_matches"], flush=True)


if __name__ == "__main__":
    main()
