"""Change only finalized attention K/V in Inkling's released incremental forward."""

import json
import time
from decimal import Decimal

import torch
import transformers
from kv_rounds import (
    DEPTH,
    EXAMPLES,
    LIMIT,
    STOPS,
    model_path,
    output_dir,
    save,
    score,
    stop_reason,
)
from tokenizers import Tokenizer
from transformers import AutoModelForImageTextToText


def load(name):
    model, info = AutoModelForImageTextToText.from_pretrained(
        model_path(name),
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        experts_implementation="grouped_mm",
        device_map="cuda",
        output_loading_info=True,
    )
    if any(info.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(str(info)[:1000])
    return model.eval()


def core_groups(cfg, depth):
    start, end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    return [
        (
            i,
            *(
                cfg.num_hidden_layers + (d - 1) * (end - start) + i - start
                for d in range(1, depth)
            ),
        )
        for i in range(start, end)
    ]


def share(cache, groups, lanes, source, verify=False):
    for group in groups:
        for attr in ("keys", "values"):
            banks = [getattr(cache.layers[i], attr) for i in group]
            # Read all donors before changing any copy. Only the last position is finalized now.
            newest = torch.stack([bank[:, :, -1] for bank in banks], dim=1)
            target = newest[lanes, source]
            for bank in banks:
                bank[lanes, :, -1] = target
                if verify:
                    assert torch.equal(bank[lanes, :, -1], target)


def prompt(tk, r):
    return tk.encode(
        EXAMPLES + "Q: " + r["question"] + "\nA:", add_special_tokens=False
    ).ids


def run_batch(model, tk, rows, depth, verify):
    b = len(rows)
    num = depth + 1
    width = 1 + 2 * depth
    groups = core_groups(model.model.language_model.config, depth)
    prompts = [prompt(tk, r) for r in rows]
    length = max(map(len, prompts))
    mask = torch.tensor(
        [[0] * (length - len(p)) + [1] * len(p) for p in prompts], device="cuda"
    )
    ids = torch.tensor(
        [
            [model.generation_config.pad_token_id] * (length - len(p)) + p
            for p in prompts
        ],
        device="cuda",
    )
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    out = model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=positions,
        use_cache=True,
        logits_to_keep=1,
    )
    cache = out.cache
    assert len(cache.layers) == model.model.language_model.config.num_hidden_layers + (
        depth - 1
    ) * len(groups)
    first = out.logits[:, -1].argmax(-1).tolist()
    expand = torch.arange(b, device="cuda").repeat_interleave(width)
    cache.reorder_cache(expand)  # includes all per-round convolution states
    mask = mask.index_select(0, expand)
    pos = positions[:, -1:].index_select(0, expand)
    current = torch.tensor(first, device="cuda").index_select(0, expand)[:, None]
    eos = {int(model.generation_config.eos_token_id)}
    free = [[[t] for _ in range(num)] for t in first]
    stops = [[stop_reason(tk, [t], eos)] * num for t in first]
    history = [[] for _ in rows]
    lanes = torch.arange(b * width, device="cuda")
    lanes = lanes[lanes % width != 0]
    source = (lanes % width - 1) % depth
    for step in range(1, LIMIT):
        if all(all(s is not None for s in ss) for ss in stops):
            break
        pos = pos + 1
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        out = model(
            input_ids=current,
            attention_mask=mask,
            position_ids=pos,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        z = out.logits[:, -1].view(b, width, -1)
        top = z.argmax(-1)
        baseline = z[:, :1].float().softmax(-1)
        replay = z[:, num:].float().softmax(-1)
        tv = 0.5 * (replay - baseline).abs().sum(-1)
        packed = torch.cat([top.float(), tv], -1).tolist()
        if step == 1 and verify:
            assert all(len(set(map(int, x[:width]))) == 1 for x in packed)
        share(cache, groups, lanes, source, verify=(step == 1 and verify))
        for q, x in enumerate(packed):
            if stops[q][0] is None:
                history[q].append(
                    {
                        "position": step,
                        "full": int(x[0]),
                        "shared": list(map(int, x[num:width])),
                        "tv": x[width:],
                    }
                )
            for k in range(num):
                if stops[q][k] is None:
                    free[q][k].append(int(x[k]))
                    stops[q][k] = stop_reason(tk, free[q][k], eos)
        current = torch.cat([top[:, :num], top[:, :1].expand(-1, depth)], 1).reshape(
            -1, 1
        )
    records = []
    for q, r in enumerate(rows):
        arms = []
        for k, seq in enumerate(free[q]):
            reason = stops[q][k] or "limit"
            answer = tk.decode(seq, skip_special_tokens=True)
            for marker in STOPS:
                answer = answer.split(marker, 1)[0]
            number = score(answer, reason)
            arms.append(
                {
                    "source": k,
                    "ids": seq,
                    "text": answer,
                    "stop": reason,
                    "prediction": number,
                    "correct": number is not None
                    and Decimal(number) == Decimal(r["gold"].replace(",", "")),
                }
            )
        records.append(
            {**r, "prompt_ids": prompts[q], "arms": arms, "common_prefix": history[q]}
        )
    return records


@torch.inference_mode()
def check(name, model, rows):
    """Replay unpadded prompts and the baseline's text, one reader per round and no free-running copies."""
    depth = DEPTH[name]
    cfg = model.model.language_model.config
    checks = []
    no_cache = []
    for r in rows:
        ids = r["arms"][0]["ids"]
        prompt_ids = r["prompt_ids"]
        steps = min(25, len(ids))
        prompt_t = (
            torch.tensor(prompt_ids, device="cuda")[None]
            .expand(depth + 1, -1)
            .contiguous()
        )
        out = model(input_ids=prompt_t, use_cache=True, logits_to_keep=1)
        cache = out.cache
        steps_expected = [[ids[0]] * (depth + 1)] + [
            [x["full"], *x["shared"]] for x in r["common_prefix"][: steps - 1]
        ]
        for step, expected in enumerate(steps_expected):
            if step:
                out = model(
                    input_ids=torch.full((depth + 1, 1), ids[step - 1], device="cuda"),
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                # Each reader takes a single donor row; physical layer and round addressed separately.
                for physical in range(
                    cfg.loop_layer_index_start, cfg.loop_layer_index_end
                ):
                    width = cfg.loop_layer_index_end - cfg.loop_layer_index_start
                    layer_ids = [physical] + [
                        cfg.num_hidden_layers
                        + (d - 1) * width
                        + physical
                        - cfg.loop_layer_index_start
                        for d in range(1, depth)
                    ]
                    for attr in ("keys", "values"):
                        banks = [getattr(cache.layers[j], attr) for j in layer_ids]
                        snapshot = [
                            bank[d + 1, :, -1].clone() for d, bank in enumerate(banks)
                        ]
                        for d, x in enumerate(snapshot, 1):
                            for bank in banks:
                                bank[d, :, -1].copy_(x)
            predicted = out.logits[:, -1].argmax(-1).tolist()
            checks.append(
                {"qid": r["id"], "pos": step, "reference": predicted, "saved": expected}
            )
        for step in sorted({0, steps - 1}):
            text = torch.tensor(prompt_ids + ids[:step], device="cuda")[None]
            direct = (
                model(input_ids=text, use_cache=False, logits_to_keep=1)
                .logits[0, -1]
                .argmax()
                .item()
            )
            no_cache.append(
                {"id": r["id"], "pos": step, "direct": direct, "saved": ids[step]}
            )
    matches = [
        sum(r["reference"][i] == r["saved"][i] for r in checks)
        for i in range(depth + 1)
    ]
    save(
        output_dir(name) / "hf_validation.json",
        {
            "model": name,
            "depth": depth,
            "positions_per_arm": len(checks),
            "matches": matches,
            "reference": "Unpadded released incremental forward, independent per-reader KV copies",
            "checks": checks,
            "uncached_baseline": no_cache,
        },
    )
    print("independent replay", matches, "uncached", no_cache, flush=True)


@torch.inference_mode()
def generate(name, rows, batch, shards, shard, model=None):
    dest = output_dir(name)
    model = load(name) if model is None else model.eval()
    depth = DEPTH[name]
    model.model.language_model.config.loop_num_passes = depth
    tk = Tokenizer.from_file(str(model_path(name) / "tokenizer.json"))
    checked = False
    for batch_no, start in enumerate(range(0, len(rows), batch)):
        if batch_no % shards != shard:
            continue
        batch_rows = rows[start : start + batch]
        if all((dest / f"item_{r['id']}.json").exists() for r in batch_rows):
            continue
        now = time.monotonic()
        records = run_batch(model, tk, batch_rows, depth, not checked)
        for r in records:
            save(dest / f"item_{r['id']}.json", r)
        print(
            f"batch {batch_no}: {len(records)} questions, {time.monotonic() - now:.1f}s",
            flush=True,
        )
        if not checked:
            save(
                dest / f"validation_{shard}.json",
                {
                    "model": name,
                    "torch": torch.__version__,
                    "transformers": transformers.__version__,
                    "depth": depth,
                    "batch": batch,
                    "core_layers_checked": len(
                        core_groups(model.model.language_model.config, depth)
                    ),
                    "every_core_KV_checked_at_first_generated_position": True,
                    "prompt_and_conv_histories": "depth specific",
                    "weights_dtype": str(
                        model.model.language_model.embed_tokens.weight.dtype
                    ),
                },
            )
            checked = True
        if shard == 0 and not (dest / "hf_validation.json").exists():
            ids = json.loads((dest / "protocol.json").read_text())["ids"][:2]
            if all((dest / f"item_{i}.json").exists() for i in ids):
                check(
                    name,
                    model,
                    [json.loads((dest / f"item_{i}.json").read_text()) for i in ids],
                )


@torch.inference_mode()
def unchanged_cache_control(name, model=None):
    """Duplicate full-cache readers, force the same text, and measure batch-position variation."""
    dest = output_dir(name)
    ids = json.loads((dest / "protocol.json").read_text())["ids"][:8]
    records = [json.loads((dest / f"item_{qid}.json").read_text()) for qid in ids]
    model = load(name) if model is None else model
    depth = DEPTH[name]
    model.model.language_model.config.loop_num_passes = depth
    lanes = 1 + 2 * depth
    starts = [r["prompt_ids"] for r in records]
    texts = [r["arms"][0]["ids"] for r in records]
    limit = min(64, max(map(len, texts)))
    longest = max(map(len, starts))
    tokens = torch.tensor(
        [
            [model.generation_config.pad_token_id] * (longest - len(p)) + p
            for p in starts
        ],
        device="cuda",
    )
    mask = torch.tensor(
        [[0] * (longest - len(p)) + [1] * len(p) for p in starts], device="cuda"
    )
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    out = model(
        input_ids=tokens,
        position_ids=pos,
        attention_mask=mask,
        use_cache=True,
        logits_to_keep=1,
    )
    cache = out.cache
    expand = torch.arange(len(ids), device="cuda").repeat_interleave(lanes)
    cache.reorder_cache(expand)
    mask = mask.index_select(0, expand)
    pos = pos[:, -1:].index_select(0, expand)
    changed = [0] * len(ids)
    count = [0] * len(ids)
    for j in range(1, limit):
        fed = torch.tensor(
            [s[min(j - 1, len(s) - 1)] for s in texts], device="cuda"
        ).index_select(0, expand)[:, None]
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        pos = pos + 1
        out = model(
            input_ids=fed,
            attention_mask=mask,
            position_ids=pos,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        tops = out.logits[:, -1].argmax(-1).view(len(ids), lanes)
        different = (tops[:, 1:] != tops[:, :1]).sum(-1).tolist()
        for i, s in enumerate(texts):
            if j < len(s):
                changed[i] += different[i]
                count[i] += lanes - 1
    values = [d / n for d, n in zip(changed, count) if n]
    save(
        dest / "identical_cache_control.json",
        {
            "ids": ids,
            "readers_per_question": lanes,
            "comparison": "All readers retain full per-depth KV and consume identical text",
            "max_prediction_position": limit,
            "first_shared_prompt_prediction_excluded": True,
            "total_duplicate_predictions": sum(count),
            "top_disagreements": sum(changed),
            "mean_question_disagreement": sum(values) / len(values),
            "items": [
                {"id": i, "compared": n, "different": d}
                for i, n, d in zip(ids, count, changed)
            ],
        },
    )
    print(name, "identical full-cache control", sum(changed), sum(count), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Measure identical-cache batch-position variation on eight fixed questions"
    )
    parser.add_argument(
        "model",
        choices=(
            "inkling-2-mini",
            "tml-d24-varloop-research",
            "tml-d24-varloop-research-r3",
        ),
    )
    unchanged_cache_control(parser.parse_args().model)
