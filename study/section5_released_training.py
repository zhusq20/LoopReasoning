"""Measure exit-round gradients, solution readout, and state convergence on seven releases."""

import argparse
import hashlib
import json
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from early_late_families import ReleasedFamily
from early_late_ifm import json_dump
from section5_training_gradients import TEST, TRAIN, geometry

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/section5_released_training"
REVISIONS = ROOT / "results/early_late_loop/released_revisions.json"
# Shallow, reference, deep, and maximum number of gradient-bearing recurrences.
DESIGNS = {
    "ouro-1.4b": (2, 4, 6, 6),
    "ouro-2.6b": (3, 4, 5, 5),
    "huginn-0125": (24, 32, 40, 8),
    "parcae-770m": (4, 8, 12, 4),
    "dory1.0-4b-bf16": (1, 2, 3, 3),
    "inkling-2-mini": (2, 3, 4, 4),
    "tml-d24-varloop-research": (1, 3, 5, 5),
}
ARMS = ("shallow", "reference", "deep", "mixed")
STEPS, PROBES, HELDOUT, CONVERGENCE = 12, 6, 24, 8
MAX_LENGTH = 384
CALCULATION = re.compile(r"<<[^<>]*=\s*([^<>]+)>>")
NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?")


@dataclass
class Example:
    row: int
    ids: list
    prefix: list
    targets: torch.Tensor
    intermediate: list
    final: list


def reference_text(row):
    body, marker, final = row["answer"].strip().rpartition("####")
    final = final.strip()
    if not marker or not NUMBER.fullmatch(final):
        return None
    prefix = row["question"].strip() + "\nAnswer:"
    text, spans, end = prefix + " ", [], 0
    for calc in CALCULATION.finditer(body):
        text += body[end : calc.start()]
        value = re.match(
            r"\s*[$£]?([-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)", body[calc.end() :]
        )
        if value and value[1].replace(",", "") == calc[1].strip().replace(",", ""):
            spans.append(tuple(len(text) + j for j in value.span(1)))
        end = calc.end()
    if not spans:
        return None
    text = (text + body[end:]).rstrip() + "\nFinal answer: "
    return prefix, text + final, spans, [(len(text), len(text) + len(final))]


def rows(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def canonical(row):
    return " ".join(row["question"].split())


def eligible(all_rows, order, count, avoid):
    seen, selected = set(avoid), []
    for i in order:
        q = canonical(all_rows[i])
        if q in seen:
            continue
        entry = reference_text(all_rows[i])
        if entry is not None and len(entry[1]) <= 750:
            selected.append((int(i), entry))
            seen.add(q)
        if len(selected) == count:
            return selected
    raise ValueError(
        "Too few unique short examples with a written calculation and final number"
    )


def encode(family, row, reference):
    prompt, text, intermediate, final = reference
    encoding = family.tk.encode(text, add_special_tokens=False)
    ids = family.encode(text)
    prefix = family.encode(prompt)
    n = len(prefix)
    assert ids[n:] and len(ids) <= MAX_LENGTH and ids[:n] == prefix, (family.name, row)
    offsets = ([(0, 0)] if family.bos else []) + encoding.offsets

    def positions(spans):
        return [
            i
            for i, (a, b) in enumerate(offsets[n:])
            if a < b and any(a < y and x < b for x, y in spans)
        ]

    inter, last = positions(intermediate), positions(final)
    assert inter and last and inter[-1] < last[0], (
        family.name,
        row,
        intermediate,
        final,
    )
    return Example(
        row, ids[:-1], prefix, torch.tensor(ids[n:], device="cuda"), inter, last
    )


def parameters(family):
    model = family.m.requires_grad_(False)
    if family.ink:
        from inkling_schedule_training import trainable

        return trainable(model)
    model.float()
    if family.dory:
        active = [model.backbone.layers[i] for i in model.backbone.recurrent_layers]
    elif family.seeded:
        tr = model.m.transformer if family.name == "parcae-770m" else model.transformer
        active = [*tr.core_block, tr.adapter]
    else:
        active = [*model.model.layers, model.model.norm]
    for module in active:
        module.requires_grad_(True)
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def read_loss(family, hidden, example):
    start = len(example.prefix) - 1
    positions = list(range(start, len(example.ids)))
    logits = family.read(hidden, positions)
    return F.cross_entropy(logits.float(), example.targets, reduction="none")


def forward_loss(family, example, padding, depth, window):
    with torch.no_grad():
        hidden = family.begin(example.ids + padding, f"train-{example.row}")
        for k in range(1, depth - window + 1):
            hidden = family.step(hidden, k)
    for k in range(max(1, depth - window + 1), depth + 1):
        hidden = family.step(hidden, k)
    return read_loss(family, hidden, example).mean()


def backward(family, batch, depths, window):
    family.m.zero_grad(set_to_none=True)
    width = max(len(example.ids) for example in batch)
    pad = min(family.eos)
    loss = 0.0
    for example, depth in zip(batch, depths, strict=True):
        term = forward_loss(
            family, example, [pad] * (width - len(example.ids)), depth, window
        ) / len(batch)
        term.backward()
        loss += term.item()
    return loss


def gradients(parameters):
    return [
        p.grad.detach() if p.grad is not None else torch.zeros_like(p)
        for p in parameters
    ]


@torch.no_grad()
def evaluate(family, examples, depths, horizon, count):
    loss, dynamics = [], []
    for i, x in enumerate(examples):
        key = f"test-{x.row}"
        state = family.begin(x.ids, key)
        profile = {}
        for k in range(1, max(depths) + 1):
            state = family.step(state, k)
            if k in depths:
                values = read_loss(family, state, x)
                profile[k] = torch.stack(
                    [
                        values.mean(),
                        values[x.intermediate].mean(),
                        values[x.final].mean(),
                    ]
                ).tolist()
        loss.append(dict(row=x.row, nll=profile))
        if i >= count:
            continue
        state = family.begin(x.prefix, key)
        history, adjacent, lags, anchor = deque(maxlen=3), [], [], None
        for k in range(1, horizon + 1):
            state = family.step(state, k)
            vec = family.view(state).float()
            relative = [(vec - past).norm() / past.norm() for past in reversed(history)]
            if relative:
                adjacent.append(relative[0])
            if k > horizon - 4:
                lags.append(torch.stack(relative))
            if k == family.R:
                anchor = vec
            history.append(vec)
        dynamics.append(
            dict(
                row=x.row,
                adjacent=torch.stack(adjacent).tolist(),
                tail_lag=torch.stack(lags).median(dim=0).values.tolist(),
                net_from_reference=((vec - anchor).norm() / anchor.norm()).item(),
            )
        )
    return dict(loss=loss, dynamics=dynamics)


@torch.no_grad()
def restore(parameters, initial):
    torch._foreach_copy_(parameters, initial)


def verify_model(name, path):
    reference = json.loads(REVISIONS.read_text())[name]
    for file, expected in reference["files_sha256"].items():
        with (path / file).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"{name}: checksum mismatch for {file}")
    return reference["revision"]


def schedules(low, middle, high, steps, repeat):
    rng = np.random.default_rng([14521, repeat])
    return [
        {
            "shallow": (low, low),
            "reference": (middle, middle),
            "deep": (high, high),
            "mixed": tuple(map(int, rng.permutation((low, high)))),
        }
        for _ in range(steps)
    ]


def run(args):
    from vllm_rlt.kernels.activation import silu_and_mul_reference
    from vllm_rlt.models import ouro

    ouro.silu_and_mul = silu_and_mul_reference
    torch.backends.cuda.matmul.allow_tf32 = True
    revision = verify_model(args.model, args.path)
    family = ReleasedFamily(args.model, args.path, initial_capacity=MAX_LENGTH)
    low, middle, high, window = DESIGNS[args.model]
    assert low + high == 2 * middle
    # The existing inference study used the upper evaluation depth as variable Inkling's R.
    family.R = middle
    horizon = max(16, 2 * middle)
    depths = sorted({1, low, middle, high})
    named = parameters(family)
    params = list(named.values())
    initial = [p.detach().clone() for p in params]
    lr = 3e-4 if family.ink else 2e-5
    train_rows, test_rows = rows(TRAIN), rows(TEST)
    train_order = np.random.default_rng(25032).permutation(len(train_rows))
    held_order = np.random.default_rng(1268).permutation(len(test_rows))
    train_forbidden = {canonical(row) for row in test_rows}
    held = [
        encode(family, *r) for r in eligible(test_rows, held_order, args.heldout, ())
    ]
    before = evaluate(family, held, depths, horizon, args.convergence)
    print(args.model, "baseline", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for repeat in args.repeat:
        samples = [
            encode(family, *r)
            for r in eligible(
                train_rows, train_order[repeat::2], args.steps * 2, train_forbidden
            )
        ]
        batches = [samples[j : j + 2] for j in range(0, len(samples), 2)]
        planned = schedules(low, middle, high, args.steps, repeat)
        record = dict(
            model=args.model,
            revision=revision,
            metadata=family.meta,
            repeat=repeat,
            train_rows=[[x.row for x in batch] for batch in batches],
            answer_token_counts=[[len(x.targets) for x in batch] for batch in batches],
            dtype=(
                "BF16 with FP32 trainable controls"
                if family.ink
                else "FP32 with TF32 matmul"
            ),
            parameter_sizes={n: p.numel() for n, p in named.items()},
            depths=[low, middle, high],
            backprop_limit=window,
            evaluation_depths=depths,
            convergence_horizon=horizon,
            lr=lr,
            schedule=planned,
            before=before,
            gradients=[],
            training={},
        )
        for j, batch in enumerate(batches[: args.probes]):
            restore(params, initial)
            grads, loss = {}, {}
            for arm in ARMS:
                loss[arm] = backward(family, batch, planned[j][arm], window)
                grads[arm] = gradients(params)
            record["gradients"].append(
                dict(geometry=geometry(grads, [len(params)])["all"], loss=loss)
            )
            del grads
            print(args.model, repeat, "probe", j + 1, flush=True)
        changes = {}
        for arm in ARMS:
            restore(params, initial)
            opt = torch.optim.AdamW(
                params, lr=lr, betas=(0.9, 0.98), weight_decay=0, fused=True
            )
            trace = []
            for j, batch in enumerate(batches):
                loss = backward(family, batch, planned[j][arm], window)
                norm = torch.nn.utils.clip_grad_norm_(
                    params, 1, error_if_nonfinite=True
                ).item()
                opt.step()
                trace.append([loss, norm])
                print(args.model, repeat, arm, j + 1, flush=True)
            del opt
            family.m.zero_grad(set_to_none=True)
            changes[arm] = [
                (p.detach() - p0).cpu() for p, p0 in zip(params, initial, strict=True)
            ]
            record["training"][arm] = dict(
                trace=trace,
                after=evaluate(family, held, depths, horizon, args.convergence),
            )
        changes = {arm: [v.cuda() for v in d] for arm, d in changes.items()}
        record["actual_update"] = geometry(changes, [len(params)])["all"]
        del changes
        restore(params, initial)
        json_dump(args.out / f"{args.model}_{repeat}.json", record)
        print(args.model, repeat, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(DESIGNS))
    parser.add_argument("path", type=Path)
    parser.add_argument("--repeat", type=int, choices=(0, 1), nargs="+", default=[0, 1])
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--probes", type=int, default=PROBES)
    parser.add_argument("--heldout", type=int, default=HELDOUT)
    parser.add_argument("--convergence", type=int, default=CONVERGENCE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not (0 < args.probes <= args.steps and 0 < args.convergence <= args.heldout):
        parser.error("require 0 < probes <= steps and 0 < convergence <= heldout")
    run(args)
