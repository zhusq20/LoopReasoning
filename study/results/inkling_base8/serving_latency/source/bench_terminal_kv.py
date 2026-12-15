"""Time full vs genuinely terminal KV, including all prompt and generated positions."""

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path

import torch
from tokenizers import Tokenizer

from bench_convergence_infra import ROOT, now
from bench_convergence_kv import resident
from convergence_infra_engine import InklingRunner, NativeRunner
from kv_rounds import score, stop_reason
from bench_draft_depth import OUT as DRAFT, read_rows

OUT = ROOT / "results/terminal_kv"


def finalize(stream, terminal, p, cap):
    if hasattr(stream, "storage"):
        if terminal:
            for layer, i in tuple(stream.storage):
                if layer in stream.runner.core:
                    stream.storage[layer, i] = stream.storage[layer, stream.depth - 1]
        return
    # Both layouts use the same static writes. Each pass writes its own current
    # position; the final write survives when all passes alias the same bank.
    layers = stream.cache.layers
    donors = {i: g[-1] for g in stream.groups for i in g} if terminal else {}
    banks = {}
    for i, layer in enumerate(layers):
        if getattr(layer, "keys", None) is None:
            continue
        idx = donors.get(i, i)
        if idx not in banks:
            donor = layers[idx]
            pair = []
            for source in (donor.keys, donor.values):
                stored = source.shape[-2]
                window = getattr(donor, "sliding_window", None)
                assert stored == p or (window and stored == min(p, window - 1))
                dest = source.new_empty((*source.shape[:-2], cap, source.shape[-1]))
                dest[:, :, p - stored:p].copy_(source)
                pair.append(dest)
            banks[idx] = pair
    for i, layer in enumerate(layers):
        if getattr(layer, "keys", None) is None:
            continue
        layer.keys, layer.values = banks[donors.get(i, i)]
        counter = [p]

        def update(k, v, *args, layer=layer, counter=counter, **kw):
            j = counter[0]
            assert k.shape[-2] == 1
            layer.keys[:, :, j : j + 1].copy_(k)
            layer.values[:, :, j : j + 1].copy_(v)
            counter[0] = j + 1
            if hasattr(layer, "cumulative_length"):
                layer.cumulative_length += 1
            window = getattr(layer, "sliding_window", None)
            left = max(0, j + 1 - window) if window else 0
            return layer.keys[:, :, left:j + 1], layer.values[:, :, left:j + 1]

        layer.update = update
        layer.get_seq_length = lambda counter=counter: counter[0]


def check_terminal(runner, ids, depth):
    """Compare bank aliasing to physically independent copies of the terminal KV."""
    p = len(ids)
    runner.seed(1729, p + 4)
    compact, mirror = [runner.stream(depth, p, p + 4, None) for _ in range(2)]
    assert compact.step(ids, last=True) == mirror.step(ids, last=True)
    finalize(compact, True, p, p + 4)

    def copy_terminal(start, stop):
        if hasattr(mirror, "storage"):
            for (layer, visit), bank in mirror.storage.items():
                if layer in runner.core and visit != depth - 1:
                    bank[:, start:stop].copy_(
                        mirror.storage[layer, depth - 1][:, start:stop]
                    )
        else:
            for group in mirror.groups:
                for visit in group[:-1]:
                    for name in ("keys", "values"):
                        a = getattr(mirror.cache.layers[visit], name)
                        b = getattr(mirror.cache.layers[group[-1]], name)
                        if start == 0:
                            a.copy_(b)
                        else:
                            a[:, :, -1:].copy_(b[:, :, -1:])

    copy_terminal(0, p)
    differences = []
    for j, token in enumerate(ids[-4:]):
        a = compact.step([token], last=True, return_logits=True)
        b = mirror.step([token], last=True, return_logits=True)
        differences.append(float((a.float() - b.float()).abs().max()))
        assert torch.equal(a, b), differences
        copy_terminal(p + j, p + j + 1)
    return differences


def arm(r, ids, R, terminal, budget, tk, eos, gold, ref=None):
    p = len(ids)
    cap = p + budget
    start = now()
    cache = r.stream(R, p, cap, None)
    first = cache.step(ids, last=True)[0]
    prefilled = now()
    finalize(cache, terminal, p, cap)
    memory = resident(cache, [])
    ready = now()
    if ref is None:
        tokens = [first]
        reason = stop_reason(tk, tokens, eos)
        while not reason and len(tokens) < budget:
            tokens.extend(cache.step(tokens[-1:]))
            reason = stop_reason(tk, tokens, eos)
        end = now()
        text = tk.decode(tokens, skip_special_tokens=False)
        value = score(text, reason or "limit")
        result = dict(
            tokens=tokens,
            reason=reason or "limit",
            answer=value,
            correct=value is not None and Decimal(value) == Decimal(gold),
        )
    else:
        # Score reference targets 2..512. The first prediction was made at prefill.
        logits = [
            cache.step([token], last=True, return_logits=True) for token in ref[:-1]
        ]
        end = now()
        scores = torch.cat(logits).float()
        targets = torch.tensor(ref[1:], device=scores.device).unsqueeze(1)
        nll = scores.logsumexp(-1) - scores.gather(1, targets).squeeze(1)
        result = dict(nll=nll.tolist(), picks=scores.argmax(-1).tolist())
    return dict(
        **result,
        first=first,
        prefill_s=prefilled - start,
        layout_s=ready - prefilled,
        decode_s=end - ready,
        kv_bytes=memory,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("weights", type=Path)
    parser.add_argument("mode", choices=["gsm", "wiki"])
    parser.add_argument("--wiki", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--expand-gsm",
        action="store_true",
        help="Run the additional held-out questions in gsm128/protocol.json",
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    a = parser.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((DRAFT / "protocol.json").read_text())
    kv_protocol = json.loads((OUT / "protocol.json").read_text())
    old = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    r = (InklingRunner if a.model.startswith(("inkling", "tml-")) else NativeRunner)(
        a.model, a.weights
    )
    tk = Tokenizer.from_file(str(a.weights / "tokenizer.json"))
    R = cfg["target"][a.model]
    eos = set()
    for file in ["config.json", "generation_config.json"]:
        path = a.weights / file
        if path.exists():
            v = json.loads(path.read_text()).get("eos_token_id")
            if v is not None:
                eos.update(v if isinstance(v, list) else [v])
    if a.model == "parcae-770m":
        eos.add(1)
    q = [
        json.loads(line)
        for line in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    starts = {}
    if a.mode == "wiki":
        import pyarrow.parquet as pq

        assert (
            hashlib.sha256(a.wiki.read_bytes()).hexdigest()
            == kv_protocol["wiki_sha256"]
        )
        wiki = "\n".join(
            x
            for x in pq.read_table(a.wiki, columns=["text"]).column(0).to_pylist()
            if x.strip()
        )
        paragraphs = wiki.split("\n")
        for key, indx in enumerate(kv_protocol["wiki_starts"]):
            ids = tk.encode(
                "\n".join(paragraphs[indx : indx + 120]), add_special_tokens=False
            ).ids
            assert len(ids) >= 1536
            starts[key] = ids[:1536]
        sample = list(starts)
    else:
        sample = cfg["solution_test"]
    if a.expand_gsm:
        extension = json.loads((OUT / "gsm128/protocol.json").read_text())
        assert a.mode == "gsm" and a.out.resolve() != OUT.resolve()
        assert extension["target"] == cfg["target"] and extension["inherited"] == sample
        checksum = hashlib.sha256((ROOT / "data/gsm8k_test.jsonl").read_bytes()).hexdigest()
        assert checksum == extension["dataset_sha256"]
        sample = extension["additional"]
    file = a.out / f"{a.mode}-{a.model}-{a.shard}.jsonl"
    done = {z["id"] for z in read_rows(file)}
    if a.expand_gsm and a.shards == 1:
        # Permit a completed or interrupted run to resume without reproducing the original shard count.
        for other in a.out.glob(f"gsm-{a.model}-*.jsonl"):
            if other != file:
                done.update(z["id"] for z in read_rows(other))
    for j, i in enumerate([cfg["warmup"], *sample], -1):
        if j >= 0 and (j % a.shards != a.shard or i in done):
            continue
        ref = None
        if a.mode == "wiki" and j >= 0:
            ids = starts[i][:1024]
            ref = starts[i][1024:]
            gold = None
            limit = 511
            if j == 0:
                diff = check_terminal(r, ids, R)
                (a.out / f"check-window-{a.model}.json").write_text(
                    json.dumps(dict(model=a.model, prompt_tokens=len(ids), max_logit_difference=diff)) + "\n"
                )
        else:
            text = old["examples"] + old["template"].format(question=q[i]["question"])
            ids = tk.encode(text, add_special_tokens=False).ids
            if r.bos is not None:
                ids = [r.bos] + ids
            gold = q[i]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            limit = 6 if j < 0 else 256
        audit = a.out / f"check-{a.model}.json"
        if j < 0 and not audit.exists():
            diff = check_terminal(r, ids, R)
            audit.write_text(
                json.dumps(
                    dict(
                        model=a.model, prompt_tokens=len(ids), max_logit_difference=diff
                    )
                )
                + "\n"
            )
        r.seed(i, len(ids) + limit)
        row = dict(
            model=a.model,
            id=i,
            R=R,
            mode=a.mode,
            prompt_tokens=len(ids),
            gold=gold,
            prompt_sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            ref=ref,
            arms={},
        )
        for k in ["full", "terminal"] if max(j, 0) % 2 == 0 else ["terminal", "full"]:
            row["arms"][k] = arm(r, ids, R, k == "terminal", limit, tk, eos, gold, ref)
        x, y = row["arms"]["full"], row["arms"]["terminal"]
        assert x["first"] == y["first"] and x["kv_bytes"] > y["kv_bytes"]
        if j >= 0:
            with file.open("a") as fp:
                fp.write(json.dumps(row) + "\n")
            print(a.mode, i, flush=True)


if __name__ == "__main__":
    main()
