"""Measure late returns and sensitivity to the built-in initial state in the IFM Part II pair."""

import argparse
import json
from collections import deque
from pathlib import Path

import torch
from real_loop_paths import encode_row, questions
from xllm.config import TokenizerConf
from xllm.data.dataset_streamer.tokenizer import build_tokenizer
from xllm.modules.causal_attention import CausalSoftmaxAttention
from xllm.paper_part2.artifacts import build_model, open_artifact
from xllm.paper_part2.eval_protocol import STATE_SEED


@torch.inference_mode()
def measure(artifact, destination, bf16=False):
    manifest, config, weights = open_artifact(artifact)
    tokenizer = build_tokenizer(TokenizerConf(type="huggingface", path=str(artifact / "tokenizer")))
    fields = dict(config["model"], init_mode="none", fused_output_layer=False)
    model = build_model(fields, weights, tokenizer)
    if not bf16:
        model.float()
    del weights
    torch.backends.cuda.matmul.allow_tf32 = False
    for module in model.modules():
        if isinstance(module, CausalSoftmaxAttention):
            module.backend = None
    encode = lambda value: tokenizer.encode(value, bos=True, eos=False)
    items = questions(32)
    seeds = (STATE_SEED, STATE_SEED + 1)
    out = {"artifact_sha256": manifest["manifest_sha256"], "seeds": seeds,
           "precision": "BF16" if bf16 else "FP32 from released BF16 weights, TF32 off",
           "rows": []}
    for offset in range(0, len(items), 4):
        group = items[offset:offset + 4]
        count = len(group)
        ids, letters = zip(*(encode_row(encode, prompt) for _, prompt, _ in group))
        assert all(len(v) == 4 for v in letters)
        lengths = torch.tensor(list(map(len, ids)), device="cuda")
        tokens = torch.full((count, max(map(len, ids))), tokenizer.eos_id, device="cuda")
        for j, sequence in enumerate(ids):
            tokens[j, :len(sequence)] = torch.tensor(sequence, device="cuda")
        identities = torch.arange(offset, offset + count, device="cuda")
        repeated = tokens.repeat(2, 1)
        emb, _, _, ctx = model._begin_forward(repeated, False, None, None, None, False, True, None)
        fixed = model._recurrence_input(model._run_layers(range(model.loop_start_layer), emb, ctx))
        state = torch.cat([model.identity_recurrent_state(fixed[:count], 0, identities, seed)
                           for seed in seeds])
        mask = (torch.arange(tokens.shape[1], device="cuda")[None, :] < lengths[:, None])[:, :, None]
        def norms(states):
            return (states * mask).flatten(1).norm(dim=1)

        initial_gap = norms(state[:count].float() - state[count:].float())
        history = deque(maxlen=7)
        batch = torch.arange(2 * count, device="cuda")
        ends = lengths.repeat(2) - 1
        choice_ids = torch.tensor(letters, device="cuda").repeat(2, 1)
        rows = [{"id": key, "gold": gold, "depths": {}} for key, _, gold in group]
        for depth in range(1, 65):
            state = model._recur(state, fixed, model.loop_start_layer, model.loop_end_layers, ctx)
            primary, alternate = state.float().split(count)
            if depth in (1, 5, 10, 20, 32) or depth >= 49:
                coda = model._run_layers(range(model.loop_end_layers, model.num_layers), state, ctx)
                logits = model._finish_forward(coda, None, None)[batch, ends]
                if offset == 0 and depth == 5:
                    ref, _ = model.terminal_kv_forward(repeated, identities.repeat(2), seeds[0], full_logits=True)
                    error = (ref[batch[:count], ends[:count]] - logits[:count]).abs().max().item()
                    assert error < 0.001, error
                    out["max_abs_logit_error_vs_native_first_batch_depth5"] = error
                picks = logits.gather(1, choice_ids).argmax(-1).reshape(2, count).T.tolist()
                current_norm = norms(primary)
                gap = norms(primary - alternate)
                lag_distances = [norms(primary - previous) / current_norm for previous in reversed(history)]
                lags = torch.stack(lag_distances, dim=1).tolist() if history else [[] for _ in group]
                gaps = torch.stack([gap / current_norm, gap / initial_gap], dim=1).tolist()
                for row, choices, distances, separation in zip(rows, picks, lags, gaps, strict=True):
                    row["depths"][depth] = {"choices": choices, "lag_over_norm": distances,
                                            "gap_over_norm": separation[0], "gap_over_initial": separation[1]}
            history.append(primary)
        out["rows"].extend(rows)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--bf16", action="store_true", help="use the released weight precision")
    args = parser.parse_args()
    measure(args.artifact, args.destination, args.bf16)
