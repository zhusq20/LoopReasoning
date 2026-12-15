"""Separate prompt and generated attention history at each model's decoding depth."""

import argparse
import gc
import hashlib
import json
from decimal import Decimal
from pathlib import Path

import torch
from tokenizers import Tokenizer

from bench_convergence_infra import ROOT
from bench_draft_depth import read_rows
from bench_terminal_kv import OUT
from check_terminal_kv_zeros import records
from convergence_infra_engine import InklingRunner, NativeRunner
from kv_rounds import score, stop_reason

DEST = OUT / "partitioned"
LAYOUTS = ("full", "generated", "prompt", "both")
PAGE = 16


def storage_bytes(tensors):
    blocks = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors
    }
    return sum(blocks.values())


class Banks:
    """Store [batch, heads, positions, width] views; own one storage per distinct bank."""

    def __init__(self, pairs, donors, layout, prompt_length):
        # A physical attention layer's different visits have the same tensor shape.
        self.prefix = {}
        self.tail = {}
        self.route = {}
        self.capacity = 0
        for key in pairs:
            pk = donors[key] if layout in ("prompt", "both") else key
            tk = donors[key] if layout in ("generated", "both") else key
            self.route[key] = pk, tk
            if pk not in self.prefix:
                self.prefix[pk] = tuple(
                    t.clone(memory_format=torch.contiguous_format) for t in pairs[pk]
                )
            if tk not in self.tail:
                self.tail[tk] = tuple(
                    t.new_empty((*t.shape[:-2], 0, t.shape[-1])) for t in pairs[tk]
                )
            assert all(t.size(-2) == prompt_length for t in pairs[key])

    def resize(self, n, keep=0):
        if n == self.capacity:
            return
        assert keep <= min(n, self.capacity)
        for key, old in self.tail.items():
            pair = tuple(t.new_empty((*t.shape[:-2], n, t.size(-1))) for t in old)
            if keep:
                for dest, src in zip(pair, old):
                    dest[..., :keep, :].copy_(src[..., :keep, :])
            self.tail[key] = pair
        self.capacity = n

    def bytes(self):
        return storage_bytes(
            t
            for bank in (self.prefix, self.tail)
            for pair in bank.values()
            for t in pair
        )

    def read(self, key, k, v, j):
        pk, tk = self.route[key]
        out = []
        for src, prefix, tail in zip((k, v), self.prefix[pk], self.tail[tk]):
            # Each visit attends its own current KV. Final visit overwrites shared slot last.
            tail[..., j : j + 1, :].copy_(src)
            out.append(torch.cat((prefix, tail[..., : j + 1, :]), dim=-2))
        return out


def descriptors(stream, p):
    if hasattr(stream, "storage"):

        def bhpd(t):
            return t[:p].transpose(0, 1).unsqueeze(0)

        pairs = {key: (bhpd(t[0]), bhpd(t[1])) for key, t in stream.storage.items()}
        donors = {
            key: (key[0], stream.depth - 1) if key[0] in stream.runner.core else key
            for key in pairs
        }
    else:
        pairs = {
            i: (layer.keys, layer.values)
            for i, layer in enumerate(stream.cache.layers)
            if getattr(layer, "keys", None) is not None
        }
        donors = {i: i for i in pairs}
        donors.update({i: group[-1] for group in stream.groups for i in group})
        for i in pairs:
            window = getattr(stream.cache.layers[i], "sliding_window", None)
            assert not window or p < window
    return pairs, donors


def install(stream, banks, p):
    if hasattr(stream, "storage"):
        stream.storage.clear()
        stream.keys = stream.values = None

        def write(layer, meta, k, v):
            slot = stream.loop if layer in stream.runner.core else 0
            assert len(k) == 1
            keys, values = banks.read(
                (layer, slot),
                k.transpose(0, 1)[None],
                v.transpose(0, 1)[None],
                meta.start - p,
            )
            stream.keys, stream.values = (
                keys[0].transpose(0, 1),
                values[0].transpose(0, 1),
            )

        stream._write_prepared = write
    else:
        for i, layer in enumerate(stream.cache.layers):
            if i not in banks.route:
                continue
            layer.keys, layer.values = banks.prefix[banks.route[i][0]]
            counter = [p]

            def update(k, v, *args, i=i, counter=counter, layer=layer, **kwargs):
                assert k.size(-2) == 1
                j = counter[0] - p
                k, v = banks.read(i, k, v, j)
                counter[0] += 1
                if hasattr(layer, "cumulative_length"):
                    layer.cumulative_length += 1
                window = getattr(layer, "sliding_window", None)
                return (k[..., -window:, :], v[..., -window:, :]) if window else (k, v)

            layer.update = update
            layer.get_seq_length = lambda counter=counter: counter[0]


def generate(runner, ids, row, layout, tk, eos, baseline_n, check):
    p = len(ids)
    stream = runner.stream(row["R"], p, p)
    tokens = stream.step(ids, last=True)
    assert tokens == row["arms"]["full"]["tokens"][:1]
    pairs, donors = descriptors(stream, p)
    banks = Banks(pairs, donors, layout, p)
    del pairs
    install(stream, banks, p)
    reason = stop_reason(tk, tokens, eos)
    while not reason and len(tokens) < 256:
        used = len(tokens) - 1
        if used == banks.capacity:
            banks.resize(used + PAGE, keep=used)
        tokens.extend(stream.step(tokens[-1:]))
        reason = stop_reason(tk, tokens, eos)
    resident = banks.bytes()
    used = len(tokens) - 1
    if check is not None:
        assert tokens == check, (
            runner.__class__.__name__,
            layout,
            row["id"],
            len(tokens),
            len(check),
        )
    # Repack the same live history at its exact realized length. Probe sizes at the
    # baseline's length and the fixed budget separately with the same GPU allocator.
    banks.resize(used, keep=used)
    exact = banks.bytes()
    banks.resize(baseline_n)
    matched = banks.bytes()
    banks.resize(256)
    reserve = banks.bytes()
    ans = score(tk.decode(tokens, skip_special_tokens=False), reason or "limit")
    return dict(
        tokens=tokens,
        reason=reason or "limit",
        answer=ans,
        correct=ans is not None and Decimal(ans) == Decimal(row["gold"]),
        live_bytes=resident,
        exact_bytes=exact,
        matched_bytes=matched,
        reserve_bytes=reserve,
    )


def archived_arm(pairs, donors, row, layout, baseline_n):
    old = row["arms"]["full" if layout == "full" else "terminal"]
    banks = Banks(pairs, donors, layout, row["prompt_tokens"])
    used = len(old["tokens"]) - 1
    out = {k: old[k] for k in ("tokens", "reason", "answer", "correct")}
    for key, n in [
        ("live", (used + PAGE - 1) // PAGE * PAGE),
        ("exact", used),
        ("matched", baseline_n),
        ("reserve", 256),
    ]:
        banks.resize(n)
        out[key + "_bytes"] = banks.bytes()
    assert old["kv_bytes"] == out["reserve_bytes"]
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("weights", type=Path)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--out", type=Path, default=DEST)
    a = ap.parse_args()
    if not 0 <= a.shard < a.shards:
        ap.error("shard must be a zero-based index below the shard count")
    torch.set_num_threads(1)
    runner = (
        InklingRunner if a.model.startswith(("inkling", "tml-")) else NativeRunner
    )(a.model, a.weights)
    tk = Tokenizer.from_file(str(a.weights / "tokenizer.json"))
    eos = {1} if a.model == "parcae-770m" else set()
    for file in ("config.json", "generation_config.json"):
        path = a.weights / file
        if path.exists():
            v = json.loads(path.read_text()).get("eos_token_id")
            if v is not None:
                eos.update(v if isinstance(v, list) else [v])
    prompt = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    data = read_rows(ROOT / "data/gsm8k_test.jsonl")
    a.out.mkdir(parents=True, exist_ok=True)
    file = a.out / f"{a.model}-{a.shard}.jsonl"
    prior = a.out.glob(f"{a.model}-*.jsonl") if a.shards == 1 else (file,)
    done = {r["id"] for part in prior for r in read_rows(part)}
    for j, row in enumerate(records(a.model)):
        if j % a.shards != a.shard or row["id"] in done:
            continue
        i = row["id"]
        q = data[i]
        ids = tk.encode(
            prompt["examples"] + prompt["template"].format(question=q["question"]),
            add_special_tokens=False,
        ).ids
        if runner.bos is not None:
            ids.insert(0, runner.bos)
        p = len(ids)
        assert (
            p == row["prompt_tokens"]
            and hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            == row["prompt_sha"]
        )
        assert Decimal(q["answer"].rsplit("####", 1)[1].replace(",", "")) == Decimal(
            row["gold"]
        )
        runner.seed(i, p + 256)
        stream = runner.stream(row["R"], p, p)
        assert stream.step(ids, last=True) == row["arms"]["full"]["tokens"][:1]
        pairs, donors = descriptors(stream, p)
        n = len(row["arms"]["full"]["tokens"]) - 1
        arms = {k: archived_arm(pairs, donors, row, k, n) for k in ("full", "both")}
        del stream, pairs, donors
        for k in ("generated", "prompt"):
            arms[k] = generate(runner, ids, row, k, tk, eos, n, None)
            gc.collect()
        if j == 0:
            for k in ("full", "both"):
                control = generate(runner, ids, row, k, tk, eos, n, arms[k]["tokens"])
                assert control == arms[k]
                gc.collect()
        result = {
            k: row[k]
            for k in ("model", "id", "R", "gold", "prompt_tokens", "prompt_sha")
        }
        result.update(arms=arms, endpoints_replayed=j == 0)
        with file.open("a") as out:
            out.write(json.dumps(result) + "\n")
        print(j, i, flush=True)


if __name__ == "__main__":
    main()
