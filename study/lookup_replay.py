"""Direct N-hop answers with the released Inkling-V layers. Run one independent shard per GPU."""

import argparse
import copy
import gzip
import hashlib
import json
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.models.inkling2_loop import modeling_inkling2_loop as hf

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/lookup_replay"
LETTERS = "ABCDE"


def load(path):
    tk = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model, info = AutoModelForImageTextToText.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        experts_implementation="grouped_mm",
        device_map="cuda",
        output_loading_info=True,
    )
    if any(info.values()):
        raise RuntimeError(str(info)[:500])
    return tk, model.eval()


def encode(tk, row):
    s = tk.apply_chat_template(row["messages"], tokenize=False, reasoning_effort="none")
    s += "<|message_model|><|content_text|>" + row.get("lead", "")
    ids = tk.encode(s, add_special_tokens=False)
    letters = [
        tk.encode(s + (" " if row.get("lead") else "") + c, add_special_tokens=False) for c in LETTERS
    ]
    assert all(t[:-1] == ids for t in letters)
    return ids, [t[-1] for t in letters]


def inputs(tk, rows):
    width = max(len(x["ids"]) for x in rows)
    ids = torch.tensor(
        [[tk.pad_token_id] * (width - len(x["ids"])) + x["ids"] for x in rows], device="cuda"
    )
    mask = torch.tensor(
        [[0] * (width - len(x["ids"])) + [1] * len(x["ids"]) for x in rows], device="cuda"
    )
    return dict(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0))


def shared_forward(model, batch, depths):
    """Run the official forward. At earlier exits run only the six post-loop layers on a fresh cache."""
    tm = model.model.language_model
    cfg = tm.config
    start, end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    assert (start, end, len(tm.layers)) == (6, 18, 24)
    cfg.loop_num_passes = max(depths)
    output, masks = {}, {}
    visit = 0

    def collect(layer, args, kwargs):
        masks[layer.attention_type] = {
            k: kwargs[k] for k in ("attention_mask", "relative_distance", "conv_mask", "position_ids")
        }

    def exit_at(layer, args, kwargs, h):
        nonlocal visit
        visit += 1
        if visit not in depths or visit == max(depths):
            return
        assert not layer.is_block_boundary
        blocks = args[1]
        cache = hf.DynamicCache(config=cfg)
        for post in tm.layers[end:]:
            new = post(h, blocks, cache=cache, **masks[post.attention_type])
            if post.is_block_boundary:
                blocks = torch.cat([blocks, h.unsqueeze(-2)], dim=-2)
            h = new
        final = tm.norm(tm.final_input(blocks, h)[0]).to(h.dtype)
        z = model.logit_softcap(model.lm_head(final[:, -1:]).float())
        output[visit] = (z[:, 0], cache.layers[end:])

    handles = [tm.layers[i].register_forward_pre_hook(collect, with_kwargs=True) for i in (0, 5)]
    handles.append(tm.layers[end - 1].register_forward_hook(exit_at, with_kwargs=True))
    try:
        last = model(**batch, logits_to_keep=1, use_cache=True)
    finally:
        for handle in handles:
            handle.remove()
    assert visit == max(depths)
    output[visit] = (last.logits[:, 0], last.cache.layers[end:24])
    return output, last.cache


def branch(base, depth, tail):
    # Decoding updates the convolution buffers in-place, so copy each branch's state.
    cache = copy.copy(base)
    cache.layers = copy.deepcopy(base.layers[:18] + tail + base.layers[24 : 24 + 12 * (depth - 1)])
    return cache


def decode(model, tk, batch, cache, depth, first, limit):
    model.model.language_model.config.loop_num_passes = depth
    stops = {tk.eos_token_id, tk.convert_tokens_to_ids("<|end_message|>")}
    seq = [[int(t)] for t in first.tolist()]
    mask = batch["attention_mask"]
    pos = batch["position_ids"][:, -1:]
    for _ in range(limit - 1):
        if all(s[-1] in stops for s in seq):
            break
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        pos = pos + 1
        logits = model(
            input_ids=first[:, None],
            attention_mask=mask,
            position_ids=pos,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        ).logits[:, 0]
        first = logits.argmax(-1)
        for s, t in zip(seq, first.tolist(), strict=True):
            if s[-1] not in stops:
                s.append(t)
    results = []
    for s in seq:
        stopped = s[-1] in stops
        text = tk.decode(s[:-1] if stopped else s, skip_special_tokens=False).strip()
        results.append(dict(generated=s, text=text, stopped=stopped))
    return results


@torch.inference_mode()
def infer(tk, model, rows, depths, limit, check=False):
    batch = inputs(tk, rows)
    scores, base = shared_forward(model, batch, depths)
    letter_ids = torch.tensor([r["letters"] for r in rows], device="cuda")
    records = [
        dict(id=r["id"], arm=r["arm"], hop=r["hop"], gold=r["gold"], length=len(r["ids"]), scores={})
        for r in rows
    ]
    for d in depths:
        z, tail = scores[d]
        top = z.argmax(-1)
        gen = decode(model, tk, batch, branch(base, d, tail), d, top, limit)
        if check:
            reference = model(**batch, use_cache=True, logits_to_keep=1)
            torch.testing.assert_close(z, reference.logits[:, 0], rtol=0, atol=0)
            direct = decode(
                model, tk, batch, reference.cache, d, reference.logits[:, 0].argmax(-1), limit
            )
            assert direct == gen
            del reference
        opts = z.gather(1, letter_ids)
        normalizer = z.logsumexp(-1)
        for rec, a, l, n in zip(records, gen, opts.tolist(), normalizer.tolist(), strict=True):
            rec["scores"][d] = dict(
                **a, option_logits=l, log_z=n, first=tk.decode(a["generated"][:1]).strip()
            )
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("suite")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--tokens", type=int, default=7300)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--limit", type=int, default=6)
    p.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 5, 10])
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    start = time.monotonic()
    path = OUT / (args.suite + ".jsonl.gz")
    dest = OUT / args.suite
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / f"part_{args.shard:02d}_of_{args.shards:02d}.jsonl"
    info = dict(
        input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        depths=args.depths,
        limit=args.limit,
        shards=args.shards,
        batch=args.batch,
        tokens=args.tokens,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    run = dest / f"run_{args.shard:02d}.json"
    if run.exists():
        assert json.loads(run.read_text()) == info
    else:
        run.write_text(json.dumps(info, indent=2) + "\n")
    with gzip.open(path, "rt") as f:
        rows = [json.loads(s) for s in f]
    assert len(set(r["id"] for r in rows)) == len(rows)
    done = {json.loads(s)["id"] for s in file.read_text().splitlines()} if file.exists() else set()
    rows = sorted(rows, key=lambda r: (r["hop"], r["arm"], r["id"]))[args.shard :: args.shards]
    rows = [r for r in rows if r["id"] not in done]
    if not rows:
        return
    tk, model = load(args.weights)
    for row in rows:
        row["ids"], row["letters"] = encode(tk, row)
    rows.sort(key=lambda r: len(r["ids"]))
    print(
        "loaded",
        len(rows),
        "rows",
        sum(len(x["ids"]) for x in rows),
        "tokens",
        round(time.monotonic() - start, 2),
        flush=True,
    )
    i = 0
    while i < len(rows):
        n = 1
        while n < args.batch and i + n < len(rows) and len(rows[i + n]["ids"]) * (n + 1) <= args.tokens:
            n += 1
        sample = rows[i : i + n]
        t = time.monotonic()
        verify = args.check and i == 0
        records = infer(tk, model, sample, args.depths, args.limit, verify)
        if verify:
            print("verified logits and decoded strings", args.depths, len(sample), flush=True)
        with file.open("a") as f:
            f.writelines(json.dumps(r, allow_nan=False) + "\n" for r in records)
        i += n
        print(
            i,
            len(rows),
            n,
            len(sample[-1]["ids"]),
            round(time.monotonic() - t, 2),
            round(time.monotonic() - start, 1),
            round(torch.cuda.max_memory_allocated() / 1e9, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
