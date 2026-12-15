"""Compare shared-layer gradients and short continuations at different IFM exit rounds."""

import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ifm_loop_vs_depth import XLLM_COMMIT, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/section5_training_gradients"
TRAIN = ROOT.parent / "varloop-fixed-training/study/data/gsm8k_train.jsonl"
TEST = ROOT / "data/gsm8k_test.jsonl"
ARMS = ("fixed2", "fixed3", "fixed5", "mixed")
DEPTHS = (2, 3, 5, 8)
BATCH, STEPS, PROBES, HELDOUT, MAX_LENGTH = 6, 24, 12, 96, 256
LR, CLIP = 2e-5, 1.0
MANIFEST = "a2c92445a0c885c05094f78d9374109398c2237851e45bdce7d3bbfc38b99cc4"


@dataclass
class Batch:
    rows: list
    inputs: torch.Tensor
    targets: torch.Tensor
    counts: list

    def select(self, indices):
        return Batch(
            [self.rows[i] for i in indices],
            self.inputs[indices],
            self.targets[indices],
            [self.counts[i] for i in indices],
        )


def batches(tokenizer, rows, order, amount, exclude):
    examples, seen = [], set(exclude)
    for i in order:
        row = rows[i]
        question = " ".join(row["question"].split())
        if question in seen:
            continue
        prompt = row["question"].strip() + "\nAnswer:"
        prefix = tokenizer.encode(prompt, bos=True, eos=False)
        ids = tokenizer.encode(
            prompt + " " + row["answer"].strip(), bos=True, eos=False
        )
        if (
            len(ids) > MAX_LENGTH
            or ids[: len(prefix)] != prefix
            or len(ids) <= len(prefix)
        ):
            continue
        examples.append(
            (int(i), ids[:-1], [-100] * (len(prefix) - 1) + ids[len(prefix) :])
        )
        seen.add(question)
        if len(examples) == amount:
            break
    if len(examples) != amount or amount % BATCH:
        raise ValueError("Could not build the requested complete batches")
    for j in range(0, amount, BATCH):
        ids, x, y = zip(*examples[j : j + BATCH], strict=True)
        width = max(map(len, x))
        yield Batch(
            list(ids),
            torch.tensor(
                [t + [tokenizer.eos_id] * (width - len(t)) for t in x], device="cuda"
            ),
            torch.tensor([t + [-100] * (width - len(t)) for t in y], device="cuda"),
            [sum(t != -100 for t in row) for row in y],
        )


def selected_logits(model, state, ctx, target_mask):
    head = model._run_layers(range(model.loop_end_layers, model.num_layers), state, ctx)
    return model._finish_forward(head[target_mask][None], None, None)[0]


def losses(model, batch, depths):
    from pretraining_depth_window import start, update

    mask = batch.targets != -100
    fixed, state, ctx = start(model, batch.inputs)
    result = {}
    for depth in range(1, max(depths) + 1):
        state = update(model, state, fixed, ctx)
        if depth in depths:
            logits = selected_logits(model, state, ctx, mask)
            token_losses = F.cross_entropy(
                logits.float(), batch.targets[mask], reduction="none"
            )
            result[depth] = torch.stack(
                [v.mean() for v in token_losses.split(batch.counts)]
            )
    return result


@torch.no_grad()
def verify(model, batch):
    from pretraining_depth_window import start, update, readout

    x = batch.inputs[:1, :32].contiguous()
    mask = torch.ones_like(x, dtype=torch.bool)
    official = model(x, multi_segments=False)[0]
    fixed, state, ctx = start(model, x)
    for _ in range(model.loop_times):
        state = update(model, state, fixed, ctx)
    torch.testing.assert_close(readout(model, state, ctx), official, atol=0, rtol=0)
    torch.testing.assert_close(
        selected_logits(model, state, ctx, mask), official[0], atol=0, rtol=0
    )
    full = losses(model, batch, DEPTHS)
    split = losses(model, batch.select([1, 4]), DEPTHS)
    for d in DEPTHS:
        torch.testing.assert_close(split[d], full[d][[1, 4]], atol=2e-4, rtol=2e-4)


def mix_assignment(repeat, step):
    return set(
        np.random.default_rng([23716, repeat, step])
        .choice(BATCH, BATCH // 3, replace=False)
        .tolist()
    )


def backward(model, batch, arm, long):
    model.zero_grad(set_to_none=True)
    if arm == "mixed":
        groups = [(2, [i for i in range(BATCH) if i not in long]), (5, sorted(long))]
    else:
        groups = [(int(arm[-1]), list(range(BATCH)))]
    loss = 0.0
    for d, indices in groups:
        part = losses(model, batch.select(indices), (d,))[d].sum() / BATCH
        part.backward()
        loss += part.item()
    return loss


def geometry(vectors, layer_sizes):
    """Use one Euclidean inner product over all scalar parameters in each layer."""
    names = list(vectors)
    pairs = list(combinations(names, 2))
    dots = {}
    for a, b in [(n, n) for n in names] + pairs:
        values = torch.stack(
            [
                torch.dot(x.flatten(), y.flatten())
                for x, y in zip(vectors[a], vectors[b], strict=True)
            ]
        ).double()
        dots[a, b] = torch.stack(
            [values.sum(), *(v.sum() for v in values.split(layer_sizes))]
        ).tolist()
    result = {}
    for i, group in enumerate(["all", *map(str, range(1, len(layer_sizes) + 1))]):
        norms = {n: math.sqrt(dots[n, n][i]) for n in names}
        result[group] = {
            "norm": norms,
            "cosine": {
                f"{a}/{b}": dots[a, b][i] / (norms[a] * norms[b]) for a, b in pairs
            },
        }
    return result


@torch.no_grad()
def evaluate(model, heldout):
    result = {d: [] for d in DEPTHS}
    for batch in heldout:
        for d, values in losses(model, batch, DEPTHS).items():
            result[d].extend(values.tolist())
    return result


def snapshot(path, parameters, initial):
    tmp = path.with_suffix(".tmp")
    torch.save(
        [(p.detach() - p0).cpu() for p, p0 in zip(parameters, initial, strict=True)],
        tmp,
    )
    tmp.replace(path)


def run(args):
    from xllm.modules.causal_attention import CausalSoftmaxAttention
    from xllm.paper_part1 import native_inference

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(native_inference.__file__).parent,
        text=True,
    ).strip()
    manifest = json.loads((args.artifact / "artifact_manifest.json").read_text())
    assert manifest["manifest_sha256"] == MANIFEST and commit == XLLM_COMMIT
    model, tokenizer, cfg = native_inference.load_native_model(args.artifact)
    assert (
        model.loop_start_layer,
        model.loop_end_layers,
        model.num_layers,
        model.loop_times,
    ) == (8, 20, 28, 8)
    assert model.huginn_state_init == "input" and model.input_injection is None
    assert cfg.dropout == cfg.attention_dropout == cfg.hidden_dropout == 0
    model.float().requires_grad_(False)
    for module in model.modules():
        if isinstance(module, CausalSoftmaxAttention):
            module.backend = None
    torch.backends.cuda.matmul.allow_tf32 = True
    layers = [
        list(layer.requires_grad_(True).parameters()) for layer in model.layers[8:20]
    ]
    parameters = [p for layer in layers for p in layer]
    layer_sizes = [len(layer) for layer in layers]

    train_raw, test_raw = args.train.read_bytes(), args.test.read_bytes()
    train_rows, test_rows = [
        list(map(json.loads, raw.splitlines())) for raw in (train_raw, test_raw)
    ]
    test_questions = {" ".join(row["question"].split()) for row in test_rows}
    train_order = np.random.default_rng(25032).permutation(len(train_rows))[
        args.repeat :: 2
    ]
    held_order = np.random.default_rng(1268).permutation(len(test_rows))
    train = list(
        batches(tokenizer, train_rows, train_order, args.steps * BATCH, test_questions)
    )
    held = list(batches(tokenizer, test_rows, held_order, args.heldout, ()))
    verify(model, train[0])
    data = dict(
        manifest_sha256=MANIFEST,
        xllm_commit=commit,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        matmul_tf32=True,
        dtype="float32",
        train_sha256=hashlib.sha256(train_raw).hexdigest(),
        test_sha256=hashlib.sha256(test_raw).hexdigest(),
        train_rows=[b.rows for b in train],
        train_answer_tokens=[b.counts for b in train],
        train_padded_positions=[b.inputs.shape[1] for b in train],
        held_rows=[i for b in held for i in b.rows],
        held_answer_tokens=[n for b in held for n in b.counts],
        parameter_count=sum(p.numel() for p in parameters),
        layer_sizes=layer_sizes,
        repeat=args.repeat,
        arm=args.arm,
        records=[],
        native_check="exact logits; split-batch NLL checked",
    )
    path = args.out / f"{args.arm}_{args.repeat}.json"
    if args.arm == "probe":
        for step, batch in enumerate(train[: args.probes], 1):
            long = mix_assignment(args.repeat, step)
            gradients, loss = {}, {}
            for arm in ARMS:
                loss[arm] = backward(model, batch, arm, long)
                gradients[arm] = [p.grad.detach() for p in parameters]
            gradients["mean25"] = [
                g2.mul(2 / 3).add_(g5, alpha=1 / 3)
                for g2, g5 in zip(gradients["fixed2"], gradients["fixed5"], strict=True)
            ]
            data["records"].append(
                dict(
                    step=step,
                    long_rows=sorted(long),
                    loss=loss,
                    geometry=geometry(gradients, layer_sizes),
                )
            )
            print(args.repeat, args.arm, step, flush=True)
    else:
        args.cache.mkdir(parents=True, exist_ok=True)
        initial = [p.detach().clone() for p in parameters]
        data.update(before=evaluate(model, held), lr=LR, clip=CLIP)
        optimizer = torch.optim.AdamW(
            parameters, lr=LR, betas=(0.9, 0.98), weight_decay=0, fused=True
        )
        for step, batch in enumerate(train, 1):
            long = mix_assignment(args.repeat, step)
            loss = backward(model, batch, args.arm, long)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                parameters, CLIP, error_if_nonfinite=True
            ).item()
            optimizer.step()
            data["records"].append(
                dict(
                    loss=loss,
                    grad_norm=grad_norm,
                    long_rows=sorted(long) if args.arm == "mixed" else [],
                )
            )
            if step in {1, args.steps}:
                snapshot(
                    args.cache / f"{args.arm}_{args.repeat}_{step}.pt",
                    parameters,
                    initial,
                )
            print(args.repeat, args.arm, step, flush=True)
        model.zero_grad(set_to_none=True)
        data["after"] = evaluate(model, held)
    write_json(path, data)


def compare_updates(args):
    for repeat in (0, 1):
        reference = json.loads((args.out / f"fixed2_{repeat}.json").read_text())
        output = {}
        for step in sorted({1, args.steps}):
            changes = {
                arm: torch.load(
                    args.cache / f"{arm}_{repeat}_{step}.pt",
                    map_location="cuda",
                    weights_only=True,
                )
                for arm in ARMS
            }
            output[step] = geometry(changes, reference["layer_sizes"])
            del changes
        write_json(args.out / f"updates_{repeat}.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(*ARMS, "probe", "compare"))
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--repeat", type=int, choices=(0, 1), default=0)
    parser.add_argument("--train", type=Path, default=TRAIN)
    parser.add_argument("--test", type=Path, default=TEST)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--cache", type=Path, default=Path("/tmp/section5_training_gradient_deltas")
    )
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--probes", type=int, default=PROBES)
    parser.add_argument("--heldout", type=int, default=HELDOUT)
    args = parser.parse_args()
    if args.arm == "compare":
        compare_updates(args)
    elif (
        args.artifact is None
        or not 0 < args.probes <= args.steps
        or args.heldout < BATCH
        or args.heldout % BATCH
    ):
        parser.error(
            "provide --artifact, 0 < probes <= steps, and a positive multiple of six for --heldout"
        )
    else:
        run(args)
