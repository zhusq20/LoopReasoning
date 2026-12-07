"""Compare five matched 336B-token public pretraining runs using the xLLM release."""

import argparse
import json
from pathlib import Path

import torch
from real_loop_paths import OUT, encode_row, output_scores, questions, statistics
from xllm.modules.causal_attention import CausalSoftmaxAttention
from xllm.paper_part1.native_inference import load_native_model

MODELS = ("ouro", "ouro-raw-injection", "middle", "middle-prelude-injection", "huginn")


@torch.inference_mode()
def measure(artifact_dir, long=False, fp32=False):
    name = artifact_dir.name
    model, tokenizer, cfg = load_native_model(artifact_dir)
    if fp32:
        model.float()
        torch.backends.cuda.matmul.allow_tf32 = False
    for module in model.modules():
        if isinstance(module, CausalSoftmaxAttention):
            module.backend = None  # release's dense PyTorch causal softmax
    middle = cfg.arch == "huginn"
    injection = model.input_injection if middle else model.loop_input_injection_module
    recurrent = range(model.loop_start_layer, model.loop_end_layers)
    coda = range(model.loop_end_layers, model.num_layers)
    arms = ["native"]
    if injection is not None and not (long or fp32):
        arms.extend(["no_decay", "no_input"])
    meta = {
        "model": name,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "manifest": json.loads((artifact_dir / "artifact_manifest.json").read_text())[
            "manifest_sha256"
        ],
        "native_depth": model.loop_times,
        "attention": "xllm eager",
        "dtype": str(next(model.parameters()).dtype),
    }
    if injection is not None:
        dt = torch.nn.functional.softplus(injection.dt_bias).to(next(model.parameters()).dtype)
        decay = torch.exp(-dt * torch.exp(injection.A_log).to(dt.dtype)).flatten().float()
        meta["retention_q10_median_q90"] = decay.quantile(
            torch.tensor([0.1, 0.5, 0.9], device=decay.device)
        ).tolist()

    items = questions(8 if fp32 else 32)
    results = []
    for offset in range(0, len(items), 8):
        group = items[offset : offset + 8]
        ids, letters = zip(
            *(
                encode_row(lambda p: tokenizer.encode(p, bos=True, eos=False), prompt)
                for _, prompt, _ in group
            ),
            strict=True,
        )
        tokens = torch.full(
            (len(group), max(map(len, ids))), tokenizer.eos_id, device="cuda", dtype=torch.long
        )
        for j, seq in enumerate(ids):
            tokens[j, : len(seq)] = torch.tensor(seq, device="cuda")
        batch = torch.arange(len(group), device="cuda")
        ends = torch.tensor([len(s) - 1 for s in ids], device="cuda")
        embeds, _, _, ctx = model._begin_forward(tokens, False, None, None, None, False, True, None)
        fixed = model._run_layers(range(model.loop_start_layer), embeds, ctx)
        if middle:
            fixed = model._recurrence_input(fixed)
        start = model.initialize_recurrent_state(fixed) if middle else fixed
        first = model._run_layers(
            recurrent, injection(start, fixed) if injection is not None else start, ctx
        )
        for arm in arms:
            rows = [
                {
                    "id": key,
                    "arm": arm,
                    "gold": gold,
                    "ids": seq,
                    "letter_ids": chars,
                    "movement": {},
                    "readout": {},
                }
                for (key, _, gold), seq, chars in zip(group, ids, letters, strict=True)
            ]
            state, anchor = first, None
            history = [first]
            for depth in range(2, (96 if long else 32) + 1):
                mixed = state
                if injection is not None:
                    if arm == "native":
                        mixed = injection(state, fixed)
                    else:
                        retained, fresh = injection._decayed_state_and_update(state, fixed)
                        mixed = state + fresh if arm == "no_decay" else retained
                new = model._run_layers(recurrent, mixed, ctx)
                if long:
                    if depth in (29, 30, 31, 32, 61, 62, 63, 64, 93, 94, 95, 96):
                        for j, seq in enumerate(ids):
                            sl = (j, slice(len(seq)))
                            now, initial = new[sl].float(), first[sl].float()
                            recent = [v[sl].float() for v in history]
                            lag = [(now - recent[-k]).norm() / recent[-k].norm() for k in (1, 2, 4, 8)]
                            step, before = now - recent[-1], recent[-1] - recent[-2]
                            alignment = (step * before).sum() / (step.norm() * before.norm()).clamp_min(
                                1e-20
                            )
                            lag.extend(
                                [now.norm() / initial.norm(), step.norm() / initial.norm(), alignment]
                            )
                            rows[j]["movement"][depth] = torch.stack(lag).tolist()
                    history.append(new)
                    history = history[-8:]
                else:
                    for j, seq in enumerate(ids):
                        sl = (j, slice(len(seq)))
                        rows[j]["movement"][depth] = statistics(
                            new[sl], state[sl], first[sl], anchor[sl] if depth == 32 else None
                        )
                    if depth == 24:
                        anchor = new
                if (not long and depth in (3, 4, 5, 8, 28, 29, 30, 31, 32)) or (
                    offset == 0 and depth == model.loop_times
                ):
                    head = model._run_layers(coda, new, ctx)
                    if offset == 0 and arm == "native" and depth == model.loop_times:
                        logits = model._finish_forward(head, None, None)
                        ref = model(tokens, multi_segments=False)[0]
                        error = (
                            (logits[batch, ends].float() - ref[batch, ends].float()).abs().max().item()
                        )
                        assert error == 0, (name, error)
                        meta["native_max_logit_error"] = error
                        z = logits[batch, ends]
                    else:
                        z = model._finish_forward(head[batch, ends][:, None], None, None)[:, 0]
                    for row, score in zip(rows, output_scores(z, letters), strict=True):
                        row["readout"][depth] = score
                state = new
            results.extend(rows)
        print(name, offset + len(group), flush=True)
    folder = OUT / "fp32" if fp32 else (OUT / "long" if long else OUT)
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / f"ifm-{name}.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"metadata": meta, "rows": results}, allow_nan=False, separators=(",", ":"))
    )
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument(
        "--long", action="store_true", help="native trajectories and lagged distances to round 96"
    )
    parser.add_argument(
        "--fp32", action="store_true", help="re-evaluate 16 native prompts in full FP32"
    )
    args = parser.parse_args()
    measure(args.artifacts / args.model, args.long, args.fp32)
