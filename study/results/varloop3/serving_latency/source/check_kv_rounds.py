"""Compare saved fixed-prefix predictions against the publishers' full-model forwards."""

import argparse
import json
from unittest.mock import patch

import torch
from kv_rounds import DEPTH, NAMES, SEED, model_path, output_dir, save
from transformers import AutoModelForCausalLM, DynamicCache


def share_newest(banks):
    """banks[round] has dimensions [baseline and shared readers, head, position, feature]."""
    selected = torch.stack([bank[d + 1, :, -1] for d, bank in enumerate(banks)])
    for bank in banks:
        bank[1:, :, -1] = selected


def cached_transformers(name, model, row, count):
    dory = name.startswith("dory")
    depth = DEPTH[name]
    cfg = model.config
    if dory:
        cache = DynamicCache(config=cfg)
        start, width = cfg.n_input_layers, cfg.n_recurrent_layers
        # HF appends the second copy of the whole core after its physical layers.
        core_layers = [
            (layer, cfg.num_hidden_layers + layer - start)
            for layer in range(start, start + width)
            if cfg.layer_types[layer].endswith("attention")
        ]
        kwargs = {"cache": cache}
    else:
        cache = DynamicCache()
        width = cfg.num_hidden_layers
        cache.append_new_layers(width * depth - 1)
        core_layers = [
            tuple(d * width + layer for d in range(depth)) for layer in range(width)
        ]
        kwargs = {"past_key_values": cache, "exit_at_step": depth - 1}
    prompt = (
        torch.tensor(row["prompt_ids"], device="cuda")[None]
        .expand(depth + 1, -1)
        .contiguous()
    )
    ids = row["arms"][0]["ids"]
    groups = [prompt] + [
        torch.full((depth + 1, 1), token, device="cuda") for token in ids[: count - 1]
    ]
    for pos, tokens in enumerate(groups):
        out = model(tokens, use_cache=True, logits_to_keep=1, **kwargs)
        yield out.logits[:, -1].argmax(-1).tolist()
        if pos:
            for indices in core_layers:
                for attr in ("keys", "values"):
                    share_newest([getattr(cache.layers[i], attr) for i in indices])


def dense_parcae(model, row, capacity, count):
    """Reference uses the released full forward and dense causal attention with a cache per call."""
    from parcae_lm.modules import mixer
    from torch.nn.functional import scaled_dot_product_attention

    cfg = model.config
    depth = cfg.mean_recurrence
    prelude, width = cfg.n_layers_in_prelude, cfg.n_layers_in_recurrent_block
    calls = prelude + depth * width + cfg.n_layers_in_coda
    generator = torch.Generator().manual_seed(SEED + row["id"])
    init = torch.empty(capacity, cfg.n_embd)
    std = cfg.init.get_std("embedding")
    torch.nn.init.trunc_normal_(
        init, std=std, a=-3 * std, b=3 * std, generator=generator
    )
    init = (init * model.emb_scale).to("cuda", torch.bfloat16)
    past = {}
    prompt = (
        torch.tensor(row["prompt_ids"], device="cuda")[None]
        .expand(depth + 1, -1)
        .contiguous()
    )
    tokens = row["arms"][0]["ids"]
    groups = [prompt] + [
        torch.full((depth + 1, 1), t, device="cuda") for t in tokens[: count - 1]
    ]
    start = 0
    for step, inputs in enumerate(groups):
        end = start + inputs.shape[1]
        seen = 0

        def attend(q, k, v, *, causal, window_size, is_prompt=(step == 0)):
            nonlocal seen
            assert causal and window_size == (-1, -1)
            idx = seen
            seen += 1
            q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, v))
            if not is_prompt:
                k = torch.cat([past[idx][0], k], dim=2)
                v = torch.cat([past[idx][1], v], dim=2)
            past[idx] = (k, v)
            return (
                scaled_dot_product_attention(q, k, v, is_causal=is_prompt)
                .transpose(1, 2)
                .contiguous()
            )

        def state(e, initial=init[start:end]):
            return initial[None].expand(e.shape[0], -1, -1).contiguous()

        with (
            patch.object(model, "initialize_state", state),
            patch.object(mixer.flash_attn, "flash_attn_func", attend),
        ):
            out = model(
                inputs,
                position_ids=torch.arange(start, end, device="cuda"),
                num_steps_pair=torch.tensor([depth, 0]),
                return_logits=True,
            )
        assert seen == calls, (seen, calls)
        yield out["logits"][:, -1].argmax(-1).tolist()
        if step:
            for layer in range(width):
                for which in (0, 1):
                    share_newest(
                        [past[prelude + d * width + layer][which] for d in range(depth)]
                    )
        start = end


@torch.inference_mode()
def main(name):
    dest, path = output_dir(name), model_path(name)
    depth = DEPTH[name]
    if name.startswith(("inkling-2-mini", "tml-d24-varloop-research")):
        from inkling_kv_rounds import check, load

        model = load(name)
        model.model.language_model.config.loop_num_passes = depth
        ids = json.loads((dest / "protocol.json").read_text())["ids"][:2]
        check(
            name,
            model,
            [json.loads((dest / f"item_{qid}.json").read_text()) for qid in ids],
        )
        return
    parcae = name == "parcae-770m"
    if parcae:
        from parcae_prefill import ParcaePrefill

        model = ParcaePrefill(path).m
    else:
        model = (
            AutoModelForCausalLM.from_pretrained(
                path,
                trust_remote_code=True,
                local_files_only=True,
                attn_implementation="sdpa",
                torch_dtype=torch.bfloat16,
            )
            .eval()
            .to("cuda")
        )
    capacity = json.loads((dest / "validation_0.json").read_text())["capacity"]
    ids = json.loads((dest / "protocol.json").read_text())["ids"][:2]
    checks = []
    for qid in ids:
        row = json.loads((dest / f"item_{qid}.json").read_text())
        count = min(25, len(row["arms"][0]["ids"]))
        expected = [[row["arms"][0]["ids"][0]] * (depth + 1)]
        expected.extend(
            [p["full"], *p["shared"]] for p in row["common_prefix"][: count - 1]
        )
        ref = (
            dense_parcae(model, row, capacity, count)
            if parcae
            else cached_transformers(name, model, row, count)
        )
        for pos, (reference, saved) in enumerate(zip(ref, expected, strict=True)):
            checks.append(
                {"qid": qid, "pos": pos, "reference": reference, "saved": saved}
            )
    counts = [
        sum(r["reference"][k] == r["saved"][k] for r in checks)
        for k in range(depth + 1)
    ]
    save(
        dest / "hf_validation.json",
        {
            "model": name,
            "depth": depth,
            "reference": "published model forward with BF16 PyTorch SDPA and separate historical KV per depth",
            "positions_per_arm": len(checks),
            "matches": counts,
            "checks": checks,
        },
    )
    print(name, len(checks), counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=NAMES, default="ouro-2.6b")
    main(p.parse_args().model)
