"""Measure fixed-work batch throughput and naturally stopped paired GSM8K accuracy."""

import argparse
import gc
import json
import math
import os
from decimal import Decimal
from pathlib import Path

import torch
from tokenizers import Tokenizer
from batch_kv_decode import BatchDecode
from bench_convergence_infra import ROOT, now
from convergence_infra_engine import InklingRunner, NativeRunner
from kv_rounds import score, stop_reason

OUT = ROOT / "results/batch_kv"
GIB = 2**30
TOTAL_LIMIT = 120 * GIB
LENGTHS = (32, 128)


def write(path, row):
    with path.open("a") as file:
        print(json.dumps(row), file=file, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("weights", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--confirm-only", action="store_true")
    parser.add_argument(
        "--capacity-check-gib",
        type=int,
        help="Repeat the long-output batch endpoints under another KV budget",
    )
    args = parser.parse_args()
    kv_limit = (args.capacity_check_gib or 4) * GIB
    if not 0 < kv_limit < TOTAL_LIMIT:
        parser.error("KV budget must fit the process allocator limit")
    if args.capacity_check_gib and (args.confirm_only or args.check_only):
        parser.error(
            "The capacity check has its own output directory and timing protocol"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / (args.model + ".jsonl")
    rows = (
        [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    )
    if any(r["kv_limit"] != kv_limit or r["model"] != args.model for r in rows):
        parser.error("Existing raw records use a different budget or checkpoint")
    done = {r["key"] for r in rows}
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        TOTAL_LIMIT / torch.cuda.get_device_properties(0).total_memory
    )
    ink = args.model.startswith(("inkling", "tml-"))
    r = (InklingRunner if ink else NativeRunner)(args.model, args.weights)
    manifest = json.loads(
        (ROOT / "results/terminal_kv/gsm128/protocol.json").read_text()
    )
    ids = manifest["inherited"] + manifest["additional"]
    depth = manifest["target"][args.model]
    donor = 2 if args.model.startswith("ouro") else depth
    data = [
        json.loads(s) for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    proto = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    tk = Tokenizer.from_file(str(args.weights / "tokenizer.json"))

    def encode(i):
        p = proto["examples"] + proto["template"].format(question=data[i]["question"])
        return ([] if r.bos is None else [r.bos]) + tk.encode(
            p, add_special_tokens=False
        ).ids

    prompts = {i: encode(i) for i in ids}
    width = math.ceil(max(map(len, prompts.values())) / 16) * 16
    eos = {1} if args.model == "parcae-770m" else set()
    for name in ("config.json", "generation_config.json"):
        file = args.weights / name
        if file.exists():
            value = json.loads(file.read_text()).get("eos_token_id")
            if value is not None:
                eos.update(value if isinstance(value, list) else [value])

    def make(items, cap, src):
        return BatchDecode(
            r, [prompts[i] for i in items], items, depth, src, width, cap
        )

    def save(key, **kw):
        write(
            path,
            dict(
                key=key,
                model=args.model,
                gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
                depth=depth,
                donor=donor,
                width=width,
                kv_limit=kv_limit,
                total_limit=TOTAL_LIMIT,
                **kw,
            ),
        )
        done.add(key)
        print(key, flush=True)

    costs = {}
    mirror_key = "mirror"
    if mirror_key not in done:
        items = ids[:2]
        kwargs = (r, [prompts[i] for i in items], items, depth, donor, width, 8)
        compact = BatchDecode(*kwargs)
        mirror = BatchDecode(*kwargs, mirrored=True)
        assert torch.equal(compact.first, mirror.first) and mirror.bytes > compact.bytes
        token = compact.first
        with compact.decode_context():
            for _ in range(6):
                actual = compact.step(token)
                copied = mirror.step(token)
                torch.testing.assert_close(actual, copied, atol=0, rtol=0)
                token = actual.argmax(-1)
        save(
            mirror_key,
            items=items,
            logit_vectors=12,
            max_error=0,
            mirror_bytes=mirror.bytes,
            compact_bytes=compact.bytes,
        )
        del compact, mirror, actual, copied
        gc.collect()
    if args.check_only:
        return
    for src in (None, donor):
        if args.confirm_only:
            record = next(row for row in rows if row["key"] == f"gate-{src}")
            costs[src] = record["prompt_bytes"], record["generated_bytes_per_position"]
            continue
        items = [ids[0], ids[1]]
        stream = make(items, 8, src)
        snapshots = []
        tokens = stream.first
        with stream.decode_context():
            for _ in range(5):
                logits = stream.step(tokens)
                snapshots.append((tokens.tolist(), logits.float().cpu()))
                tokens = logits.argmax(-1)
        first = stream.first.tolist()
        pk = (stream.bytes - stream.tail_bytes) // 2
        gk = stream.tail_bytes // 16
        costs[src] = (pk, gk)
        del stream, logits
        gc.collect()
        matches = []
        relative = []
        for lane, i in enumerate(items):
            n = len(prompts[i])
            r.seed(i, n + 8)
            ref = r.stream(depth, n, n + 8, src)
            assert ref.step(prompts[i], last=True) == [first[lane]]
            for inputs, batch_logits in snapshots:
                expected = ref.step([inputs[lane]], return_logits=True)[0].float().cpu()
                actual = batch_logits[lane]
                nz = torch.isfinite(actual) & torch.isfinite(expected)
                assert torch.equal(torch.isfinite(actual), torch.isfinite(expected))
                relative.append(
                    float((actual[nz] - expected[nz]).norm() / expected[nz].norm())
                )
                matches.append(bool(actual.argmax() == expected.argmax()))
            del ref
        print("gate", src, sum(matches), max(relative), flush=True)
        # Batch-size changes affect BF16 reductions and MoE routing. Retain
        # their errors explicitly; test cache semantics at equal shape above.
        assert all(math.isfinite(x) for x in relative) and sum(matches) >= 8, (
            matches,
            relative,
        )
        key = f"gate-{src}"
        if key not in done:
            save(
                key,
                source=src,
                items=items,
                top1=matches,
                relative=relative,
                prompt_bytes=pk,
                generated_bytes_per_position=gk,
                first=first,
            )
    assert costs[None][0] == costs[donor][0] and costs[None][1] > costs[donor][1]

    def capacity(src, cap):
        pk, gk = costs[src]
        return kv_limit // (pk + cap * gk)

    def run(items, cap, src, natural=False, steps=None):
        gc.collect()
        torch.cuda.reset_peak_memory_stats()
        start = now()
        s = make(items, cap, src)
        assert s.bytes <= kv_limit and s.bytes == len(items) * (
            costs[src][0] + cap * costs[src][1]
        )
        first = s.first
        ready = now()
        seq = [first]
        outs = [[t] for t in first.tolist()] if natural else []
        reasons = [stop_reason(tk, words, eos) for words in outs]
        token = first
        with s.decode_context():
            for _ in range((steps or cap) - 1):
                token = s.step(token).argmax(-1)
                if natural:
                    for k, t in enumerate(token.tolist()):
                        if reasons[k] is None:
                            outs[k].append(t)
                            reasons[k] = stop_reason(tk, outs[k], eos)
                    if all(reasons):
                        break
                else:
                    seq.append(token)
        end = now()
        result = dict(
            source=src,
            batch=len(items),
            cap=cap,
            items=items,
            kv_bytes=s.bytes,
            generated_kv_bytes=s.tail_bytes,
            first=first.tolist(),
            decode_s=end - ready,
            seconds=end - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        assert result["peak_bytes"] <= TOTAL_LIMIT
        if natural:
            for i, words, reason in zip(items, outs, reasons):
                reason = reason or "limit"
                answer = score(tk.decode(words, skip_special_tokens=False), reason)
                gold = data[i]["answer"].rsplit("####", 1)[-1].strip().replace(",", "")
                result.setdefault("answers", []).append(
                    dict(
                        item=i,
                        tokens=words,
                        reason=reason,
                        answer=answer,
                        gold=gold,
                        correct=answer is not None and Decimal(answer) == Decimal(gold),
                    )
                )
        else:
            result["output"] = torch.stack(seq, 1).tolist()
            result["timed_tokens"] = len(items) * (len(seq) - 1)
        return result

    if args.confirm_only:
        confirm = json.loads((args.out / "confirmation_ids.json").read_text())
        assert len(confirm) == len(set(confirm)) == 64 and not set(
            confirm
        ).intersection(ids)
        prompts.update({i: encode(i) for i in confirm})
        assert all(len(prompts[i]) <= width for i in confirm)
        cap = max(LENGTHS)
        chunks = {}
        best = {}
        for src in (None, donor):
            times = [
                row
                for row in rows
                if row["key"].startswith(f"time-{cap}-") and row["source"] == src
            ]
            points = {}
            for b in sorted({row["batch"] for row in times}):
                runs = [row for row in times if row["batch"] == b]
                assert len(runs) == 2
                points[b] = sum(row["timed_tokens"] for row in runs) / sum(
                    row["decode_s"] for row in runs
                )
            assert capacity(src, cap) in points
            best[src] = b = max(points, key=points.get)
            chunks[src] = [confirm[j : j + b] for j in range(0, len(confirm), b)]
            for size in sorted({len(items) for items in chunks[src]}):
                run(ids[:size], cap, src, steps=20)
        for j in range(max(map(len, chunks.values()))):
            for src in (None, donor) if j % 2 == 0 else (donor, None):
                key = f"confirm-{j}-{src}"
                if key not in done and j < len(chunks[src]):
                    save(key, selected_batch=best[src], **run(chunks[src][j], cap, src))
        return
    for cap in (max(LENGTHS),) if args.capacity_check_gib else LENGTHS:
        hi = {src: capacity(src, cap) for src in (None, donor)}
        grid = sorted(
            {1, 2, 4, 8, 16, 32, 64, *hi.values()} & set(range(1, max(hi.values()) + 1))
        )
        if args.capacity_check_gib:
            matrix = {min(64, min(hi.values())), *hi.values()}
            grid = sorted(matrix)
            if max(grid) > len(ids):
                parser.error(
                    "Batch exceeds the number of distinct questions in the timing pool"
                )
        for b in grid:
            for rep in range(2):
                items = [ids[(j + rep * 61) % len(ids)] for j in range(b)]
                arms = (
                    [None, donor] if (rep + grid.index(b)) % 2 == 0 else [donor, None]
                )
                for src in arms:
                    key = f"time-{cap}-{b}-{rep}-{src}"
                    if key in done or b > hi[src]:
                        continue
                    # Warm the shape and all Triton specializations of the dynamic index.
                    if rep == 0:
                        warm = run(items, cap, src, steps=min(20, cap))
                        del warm
                    save(key, rep=rep, **run(items, cap, src))
    if args.capacity_check_gib:
        return
    b = min(8, capacity(None, 256))
    assert b >= 1
    # Same fixed batch in both arms, stop and grade each question independently.
    for j in range(0, 32, b):
        items = ids[j : min(32, j + b)]
        for src in (None, donor) if (j // b) % 2 == 0 else (donor, None):
            key = f"quality-{j}-{src}"
            if key not in done:
                save(key, **run(items, 256, src, natural=True))


if __name__ == "__main__":
    main()
