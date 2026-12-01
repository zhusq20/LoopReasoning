"""Apply matched local reward-gradient steps on Ouro's shared block; export BF16 policies for fresh sampling."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.distributed.checkpoint import FileSystemReader, load
from torch.nn import functional as F
from safetensors.torch import save_file

from ouro_depth_update import OUT, ROOT, STEP_NORMS, checkpoint, cosine, dot, load_model, write_json

sys.path.insert(0, str(ROOT.parent.parent / "LoopRL/third_party/slime"))
from slime.backends.megatron_utils.megatron_to_hf.ouro import convert_ouro_to_hf


def master_params(arm, model):
    location = checkpoint(arm)
    source = Path(json.loads((location / "export.json").read_text())["source"])
    reader = FileSystemReader(source)
    prefix = "optimizer.state.param.decoder."
    state = {name: torch.empty(v.size, dtype=v.properties.dtype) for name, v in reader.read_metadata().state_dict_metadata.items()
             if name.startswith(prefix)}
    load(state, storage_reader=reader)
    cfg = model.config
    args = SimpleNamespace(hidden_size=cfg.hidden_size, num_attention_heads=cfg.num_attention_heads,
                           num_query_groups=cfg.num_key_value_heads, kv_channels=cfg.head_dim)
    result = {}
    for key, values in state.items():
        name = key.removeprefix("optimizer.state.param.")
        layers = [(name, values)]
        if name.startswith("decoder.layers."):
            layers = [(name.replace("layers.", f"layers.{i}.", 1), v) for i, v in enumerate(values)]
        for key_layer, val in layers:
            for key_hf, param in convert_ouro_to_hf(args, key_layer, val):
                result[key_hf] = param.cuda()
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    assert result.keys() == expected
    for key in expected:
        assert torch.equal(result[key].bfloat16(), model.get_parameter(key)), key
    return result


def reward_gradient(model, params, arm, depth, half=None):
    folder = OUT / f"train-{arm}-{depth}"
    groups = defaultdict(list)
    for row in map(json.loads, (folder / "samples.jsonl").open()):
        assert row["depth"] == depth and row["score"]["reward"] in (0, 1)
        groups[row["id"]].append(row)
    assert len(groups) == 16 and all(len(v) == 8 for v in groups.values())
    if half is not None:
        groups = {qid: [r for r in group if r["repeat"] // 4 == half] for qid, group in groups.items()}
        assert all(len(group) == 4 for group in groups.values())
    model.model.total_ut_steps = depth
    accumulated = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    informative = 0
    replay_gap, train_lp = [], []
    for qid, group in groups.items():
        rewards = np.array([r["score"]["reward"] for r in group])
        if rewards.std() == 0:
            continue
        informative += 1
        advantages = (rewards - rewards.mean()) / (rewards.std(ddof=1) + 1e-6)
        for row, a in zip(group, advantages, strict=True):
            generated = row["output_ids"]
            full = torch.tensor([row["input_ids"] + generated], device="cuda")
            start = len(row["input_ids"]) - 1
            model.zero_grad(set_to_none=True)
            terminal = model.model(full[:, :-1], use_cache=False)[0].last_hidden_state
            logits = model.lm_head(terminal[:, start:])
            logp = -F.cross_entropy(logits[0].float(), full[0, start+1:], reduction="none")
            behavior = torch.tensor([t[0] for t in row["meta_info"]["output_token_logprobs"]], device="cuda")
            assert len(behavior) == len(generated) == len(logp)
            replay_gap.append((logp.detach() - behavior).abs().mean().item())
            # Token-level importance correction (clipped as in the original runs).
            correction = (logp.detach() - behavior).exp().clamp(max=2.0)
            loss = -float(a) * (correction * logp).mean() / (len(group) * len(groups))
            loss.backward()
            torch._foreach_add_(accumulated, [p.grad for p in params])
            train_lp.append(logp.detach().mean().item())
            del terminal, logits, loss, logp
        print(arm, depth, "informative prompt", informative, qid, flush=True)
    model.zero_grad(set_to_none=True)
    assert informative and all(np.isfinite(train_lp))
    audit = dict(questions=len(groups), draws_per_question=len(next(iter(groups.values()))), informative_questions=informative,
                 reward_correct=sum(r["score"]["reward"] for gr in groups.values() for r in gr),
                 mean_abs_replay_logprob_gap=float(np.mean(replay_gap)), grad_norm=dot(accumulated, accumulated) ** .5)
    return accumulated, audit


@torch.no_grad()
def export(arm, depth, model, masters, grad, norm, output):
    # The source master is inside the BF16 rounding bin. Recovering it is essential for a small finite step.
    destination = output / f"{arm}-step-d{depth}"
    destination.mkdir(parents=True, exist_ok=True)
    for path in checkpoint(arm).iterdir():
        if path.is_file() and path.suffix not in (".safetensors", ".bin", ".pt") and path.name != "export.json":
            shutil.copyfile(path, destination / path.name)
    values = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    changed = 0
    count = 0
    displacement_squared = 0.
    trainable = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
    for (k, p), g in zip(trainable, grad, strict=True):
        updated = (masters[k] - g * (STEP_NORMS[-1] / norm)).bfloat16()
        changed += (p != updated).sum().item()
        count += p.numel()
        difference = updated.float() - p.float()
        displacement_squared += difference.square().sum().item()
        values[k] = updated.cpu().contiguous()
    assert changed > 0 and len(values) == len(list(model.state_dict()))
    save_file(values, str(destination / "model.safetensors"))
    return dict(output=str(destination), changed_weights=changed, shared_weights=count,
                bf16_step_norm=displacement_squared ** 0.5, master_step_norm=STEP_NORMS[-1])


def main(arm, output):
    torch.set_num_threads(3)
    model, params = load_model(arm)
    model.bfloat16()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    assert model.config.attention_dropout == 0
    masters = master_params(arm, model)
    report = dict(checkpoint=str(checkpoint(arm)), gradients={}, exports={})
    g3, report["gradients"][3] = reward_gradient(model, params, arm, 3)
    report["exports"][3] = export(arm, 3, model, masters, g3, report["gradients"][3]["grad_norm"], output)
    write_json(OUT / f"rl-{arm}.json", report)
    g4, report["gradients"][4] = reward_gradient(model, params, arm, 4)
    report["cosine_same_questions_own_rollouts"] = cosine(g3, g4)
    report["exports"][4] = export(arm, 4, model, masters, g4, report["gradients"][4]["grad_norm"], output)
    write_json(OUT / f"rl-{arm}.json", report)


def split_half(arm):
    """Same prompts at all depths, but independent sets of samples for each half."""
    model, params = load_model(arm)
    model.bfloat16()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    grads, counts = {}, {}
    for d in (3, 4):
        for half in (0, 1):
            key = f"{d}_{half}"
            grads[key], counts[key] = reward_gradient(model, params, arm, d, half)
    pairs = [(x, y) for i, x in enumerate(grads) for y in list(grads)[i+1:]]
    write_json(OUT / f"rl-split-{arm}.json", dict(gradients=counts,
               cosines={f"{x}_vs_{y}": cosine(grads[x], grads[y]) for x, y in pairs}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["fixed", "mixed"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split-half", action="store_true")
    args = parser.parse_args()
    if args.split_half:
        split_half(args.arm)
    elif args.output:
        main(args.arm, args.output)
    else:
        parser.error("Specify --output or --split-half")
