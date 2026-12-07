"""Finite one-step interventions on the shared block of fixed- and mixed-depth Ouro."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "ouro_depth_update"
RUNS = Path("/mnt/disk1_from_server2/siqizhu4/looprl-native/runs")
RUN = {"fixed": "ouro14b-base-grpo4-p8-20261127", "mixed": "ouro14b-base-grpo-uniform2222-p8-20261129-c1"}
SEED = 11302026
WIKI = ROOT.parent.parent / "LoopKnowledge/data/wikitext/wikitext-103-raw-v1/train-00000-of-00002.parquet"
REPEATS = 16
TEXT_BATCH = 8
LENGTH = 96
STEP_NORMS = (0.01, 0.02)


def checkpoint(arm):
    return RUNS / RUN[arm] / "hf/iter_0000149"


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    temp.replace(path)


def prepare():
    import pyarrow.parquet as pq

    tok = AutoTokenizer.from_pretrained(checkpoint("fixed"), local_files_only=True)
    articles = {}
    title = None
    for batch in pq.ParquetFile(WIKI).iter_batches(batch_size=8192, columns=["text"]):
        for paragraph in batch.column(0).to_pylist():
            paragraph = paragraph.strip()
            if re.fullmatch(r"= [^=].*?[^=] =", paragraph):
                title = paragraph
            elif title and len(paragraph) >= 550:
                articles.setdefault(title, paragraph)
        if len(articles) >= 5000:
            break
    order = sorted(articles)
    random.Random(SEED).shuffle(order)
    examples = []
    seen = set()
    for title in order:
        ids = tok.encode(articles[title], add_special_tokens=False)[: LENGTH + 1]
        if len(ids) == LENGTH + 1 and tuple(ids) not in seen:
            examples.append(dict(title=title, ids=ids))
            seen.add(tuple(ids))
        if len(examples) == REPEATS * TEXT_BATCH * 2:
            break
    assert len(examples) == REPEATS * TEXT_BATCH * 2
    write_json(OUT / "wiki_windows.json", examples)
    pool = [r["metadata"]["id"] for r in map(json.loads, (RUNS / RUN["fixed"] / "math-train.jsonl").open())]
    source = {r["id"]: r for r in map(json.loads, (ROOT.parent.parent / "LoopRL/data/math_train.jsonl").open())}
    ids = random.Random(SEED).sample(pool, 16)
    (OUT / "rl_update_prompts.jsonl").write_text("".join(json.dumps(source[k])+"\n" for k in ids))


def load_model(arm):
    model = AutoModelForCausalLM.from_pretrained(checkpoint(arm), local_files_only=True, trust_remote_code=True,
                                                 torch_dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
    model.requires_grad_(False)
    model.model.layers.requires_grad_(True)
    model.model.norm.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    return model, params


def wiki_losses(model, tokens, depths):
    model.model.total_ut_steps = max(depths)
    _, states, _ = model.model(tokens[:, :-1].contiguous(), use_cache=False)
    targets = tokens[:, 1:].flatten()
    losses = []
    for depth in depths:
        logits = model.lm_head(states[depth - 1])
        flat = F.cross_entropy(logits.flatten(0, 1), targets, reduction="none")
        losses.append(flat.view(tokens.size(0), -1).mean(1))
    return torch.stack(losses)


def gradient(model, params, batch, depth):
    model.zero_grad(set_to_none=True)
    for chunk in batch.split(2):
        loss = wiki_losses(model, chunk, [depth]).sum() / len(batch)
        loss.backward()
    return take_grads(params)


def take_grads(params):
    grad = [p.grad.detach() for p in params]
    for p in params:
        p.grad = None
    return grad


def dot(a, b):
    return torch.stack([torch.dot(x.flatten(), y.flatten()) for x, y in zip(a, b, strict=True)]).sum().item()


def cosine(a, b):
    return dot(a, b) / (dot(a, a) * dot(b, b)) ** 0.5


@torch.no_grad()
def set_params(params, initial, direction=None, scale=0.0):
    torch._foreach_copy_(params, initial)
    if direction is not None:
        torch._foreach_add_(params, direction, alpha=-scale)


@torch.no_grad()
def evaluate_text(model, batch):
    return torch.cat([wiki_losses(model, chunk, [3, 4]) for chunk in batch.split(2)], dim=1).cpu().numpy()


def run_text(arm, small_steps=False):
    lengths = (0.001, 0.003) if small_steps else STEP_NORMS
    filename = f"text-{'small-' if small_steps else ''}{arm}.json"
    model, params = load_model(arm)
    original = [p.detach().clone() for p in params]
    examples = json.loads((OUT / "wiki_windows.json").read_text())
    tokens = torch.tensor([row["ids"] for row in examples], device="cuda").reshape(REPEATS, 2, TEXT_BATCH, -1)
    rows = []
    for repeat, (train, held) in enumerate(tokens):
        set_params(params, original)
        baseline = evaluate_text(model, held)
        if repeat == 0:
            with torch.no_grad():
                for d in (3, 4):
                    ref = wiki_losses(model, held[:2], [d]).cpu().numpy()[0]
                    np.testing.assert_allclose(ref, baseline[d - 3, :2], rtol=0, atol=1e-6)
        g3 = gradient(model, params, train, 3)
        g4 = gradient(model, params, train, 4)
        other4 = gradient(model, params, held, 4)
        row = dict(repeat=repeat, baseline=baseline.tolist(), cosine_same_questions=cosine(g3, g4),
                   cosine_3_to_held4=cosine(g3, other4), cosine_4_to_held4=cosine(g4, other4), updates=[])
        del other4
        for d, grad in ((3, g3), (4, g4)):
            norm = dot(grad, grad) ** 0.5
            for length in lengths:
                set_params(params, original, grad, length / norm)
                after = evaluate_text(model, held)
                row["updates"].append(dict(depth=d, step_norm=length, grad_norm=norm, delta=(after-baseline).tolist()))
        rows.append(row)
        del grad, g3, g4
        print(arm, "text", repeat+1, "/", REPEATS, flush=True)
        write_json(OUT / filename, dict(checkpoint=str(checkpoint(arm)), rows=rows,
                   parameters=sum(p.numel() for p in params), seed=SEED, step_norms=lengths,
                   inputs_sha256=hashlib.sha256((OUT / "wiki_windows.json").read_bytes()).hexdigest()))
    set_params(params, original)
    np.testing.assert_array_equal(evaluate_text(model, held), baseline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["prepare", "text"])
    parser.add_argument("--arm", choices=RUN, default="fixed")
    parser.add_argument("--small-steps", action="store_true", help="Smaller displacements for sensitivity to step length")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.task == "prepare":
        prepare()
    else:
        torch.set_float32_matmul_precision("high")
        run_text(args.arm, args.small_steps)
