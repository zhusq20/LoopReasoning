"""Measure paired state, gradient, and gate signals on fixed held-out prefixes."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from early_late_families import ReleasedFamily
from early_late_ifm import json_dump
from section5_corpus_training import training_parameters
from section5_released_training import (
    TEST,
    eligible,
    encode,
    parameters,
    rows,
    verify_model,
)

OUT = Path(__file__).resolve().parent / "results/section5_gradient_gate_correlations"
ARC = Path(__file__).resolve().parent / "data/pilot.jsonl"
# Anchor, late horizon, maximum backward window.
DESIGN = {
    "ouro-1.4b": (4, 16, 4),
    "ouro-2.6b": (4, 16, 4),
    "huginn-0125": (32, 48, 8),
    "parcae-770m": (8, 20, 4),
    "dory1.0-4b-bf16": (2, 16, 1),
    "inkling-2-mini": (3, 18, 3),
    "tml-d24-varloop-research": (3, 18, 5),
}
KINDS = ("q", "k", "v", "mlp")


def sample(family, corpus, selection):
    if corpus == "gsm":
        source = rows(TEST)
        order = np.random.default_rng(17241).permutation(len(source))
        for row, reference in eligible(source, order, 64, set()):
            item = encode(family, row, reference)
            pos = item.intermediate[0]
            yield row, item.ids[: len(item.prefix) + pos], int(item.targets[pos])
    else:
        # Each tokenizer reads up to (at least) the same 64th whitespace-delimited word.
        for record in selection["wiki"]["test"][:48]:
            words = list(re.finditer(r"\S+", record["text"]))
            assert len(words) > 66, record["row"]
            boundary = words[64].start()
            enc = family.tk.encode(
                record["text"][: words[66].end()], add_special_tokens=False
            )
            pos = next(
                i for i, (a, b) in enumerate(enc.offsets) if b > boundary and a < b
            )
            prefix = ([family.m.config.bos_token_id] if family.bos else []) + enc.ids[
                :pos
            ]
            yield record["row"], prefix, enc.ids[pos]


class Gates:
    def __init__(self, family):
        self.ready = False
        self.values = []
        self.routes = []
        self.handles = []
        if family.ink:
            c = family.m.config
            for layer in family.layers[c.core_start : c.core_end]:
                self.handles.append(layer.mlp.gate.register_forward_hook(self.router))
                for kind in KINDS:
                    gate = getattr(layer, f"{kind}_message_gate")
                    branch = {}
                    for name in ("forget", "message"):
                        proj = getattr(gate, f"{name}_gate_proj")
                        self.handles.append(
                            proj.register_forward_hook(self.branch(branch, name))
                        )
                    self.handles.append(
                        gate.register_forward_hook(self.message(branch))
                    )
        elif family.dory:
            for i in family.m.backbone.recurrent_layers:
                layer = family.layers[i]
                if layer.is_attention:
                    self.handles.append(
                        layer.mixer.g_proj.register_forward_hook(
                            self.attention(layer.mixer)
                        )
                    )

    @staticmethod
    def last(x):
        return x.reshape(-1, x.shape[-1])[-1]

    def router(self, module, args, output):
        if self.ready:
            self.routes.append(self.last(output[2]))

    def branch(self, values, name):
        def hook(module, args, output):
            if self.ready:
                values[name] = self.last(output).float().tanh()

        return hook

    def message(self, values):
        def hook(module, args, output):
            if self.ready:
                f, m = values["forget"], values["message"]
                hidden, msg = (self.last(x).float() for x in args)
                a = ((1 - f) * hidden).norm()
                b = (m * msg).norm()
                self.values.append(
                    torch.stack(
                        (m.abs().mean(), f.mean(), b / (a + b).clamp_min(1e-12))
                    )
                )

        return hook

    def attention(self, mixer):
        def hook(module, args, output):
            if self.ready:
                scale = (mixer.s_gate.float() * mixer.s_gate_factor).square()
                gate = (self.last(output).float() * scale).sigmoid()
                self.values.append(
                    torch.stack(
                        (gate.mean(), ((gate < 0.05) | (gate > 0.95)).float().mean())
                    )
                )

        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()

    def pop(self):
        values = torch.stack(self.values).mean(0).tolist() if self.values else None
        routes = torch.stack(self.routes) if self.routes else None
        self.values.clear()
        self.routes.clear()
        return values, routes


def state_dist(new, old):
    return (new - old).norm() / old.norm().clamp_min(1e-12)


@torch.no_grad()
def trajectory(family, observer, ids, key, target, horizon, captures):
    h = family.begin(ids, key)
    retained = {0: h} if 0 in captures else {}
    states, rounds, previous_routes = [], [], None
    for k in range(1, horizon + 1):
        observer.ready = True
        h = family.step(h, k)
        observer.ready = False
        if k in captures:
            retained[k] = h
        x = family.view(h).float()
        states.append(x)
        logits = family.read(h, [-1]).flatten()
        logp = logits.log_softmax(-1)
        record = dict(
            loss=-logp[target], entropy=-(logp.exp() * logp).sum(), top=logits.argmax()
        )
        if k > 1:
            record.update(
                step=state_dist(x, states[-2]),
                last_step=state_dist(x[-1], states[-2][-1]),
            )
        if k > 3:
            record.update(
                lag3=state_dist(x, states[-4]),
                last_lag3=state_dist(x[-1], states[-4][-1]),
            )
        if family.name.startswith("ouro") and k < 4:
            record["stop_logit"] = (
                family.m.model.early_exit_gate(h[-1:]).float().squeeze()
            )
        gate, routes = observer.pop()
        if family.ink and gate is not None:
            record.update(zip(("message_abs", "forget_signed", "message_share"), gate))
        if family.dory:
            record.update(zip(("attention_open", "attention_saturated"), gate))
        if routes is not None and previous_routes is not None:
            shared = (routes.unsqueeze(-1) == previous_routes.unsqueeze(-2)).any(-1)
            record["router_turnover"] = 1 - shared.float().mean()
        previous_routes = routes
        rounds.append(
            {
                n: v.item() if isinstance(v, torch.Tensor) else v
                for n, v in record.items()
            }
        )
        if len(states) == 4:
            states.pop(0)
    return rounds, retained


def named_parameters(family):
    if not (family.ink or family.dory):
        return parameters(family)
    if family.dory:
        family.m.requires_grad_(False)
        for i in family.m.backbone.recurrent_layers:
            family.layers[i].requires_grad_(True)
    else:
        training_parameters(family)
        c = family.m.config
        for i, layer in enumerate(family.layers):
            if not c.core_start <= i < c.core_end:
                layer.requires_grad_(False)
    return {n: p for n, p in family.m.named_parameters() if p.requires_grad}


def gradient(family, params, start, h, depth, target):
    for k in range(start + 1, depth + 1):
        h = family.step(h, k)
    logits = family.read(h, [-1]).flatten()
    loss = -logits.log_softmax(-1)[target]
    return torch.autograd.grad(loss, params, allow_unused=True), loss.item()


def compare(a, b):
    na, nb, cross = [], [], []
    for x, y in zip(a, b, strict=True):
        if x is not None:
            x = x.detach().float().flatten()
            na.append(torch.dot(x, x))
        if y is not None:
            y = y.detach().float().flatten()
            nb.append(torch.dot(y, y))
        if x is not None and y is not None:
            cross.append(torch.dot(x, y))
    a2, b2, ab = (torch.stack(v).double().sum().item() for v in (na, nb, cross))
    # Dot products are accumulated by tensor, in FP32; sums across tensors are FP64.
    norm_a, norm_b = math.sqrt(a2), math.sqrt(b2)
    cosine = max(-1.0, min(1.0, ab / (norm_a * norm_b)))
    delta = math.sqrt(max(0.0, a2 + b2 - 2 * ab)) / norm_a
    if 1 - cosine < 1e-4:
        # Evaluate differences directly near alignment to avoid subtracting two
        # nearly equal FP32 dot products.
        displacement, angle = [], []
        for x, y in zip(a, b, strict=True):
            if x is None and y is None:
                continue
            x = (
                x.detach().float()
                if x is not None
                else torch.zeros_like(y, dtype=torch.float32)
            )
            y = y.detach().float() if y is not None else torch.zeros_like(x)
            dx = (y - x).flatten()
            unit_dx = (y / norm_b - x / norm_a).flatten()
            displacement.append(torch.dot(dx, dx))
            angle.append(torch.dot(unit_dx, unit_dx))
        delta = math.sqrt(torch.stack(displacement).double().sum().item()) / norm_a
        cosine = 1 - 0.5 * torch.stack(angle).double().sum().item()
    return dict(
        norm_a=norm_a,
        norm_b=norm_b,
        cosine=cosine,
        relative_delta=delta,
    )


def run(args):
    from vllm_rlt.kernels.activation import silu_and_mul_reference
    from vllm_rlt.models import ouro

    ouro.silu_and_mul = silu_and_mul_reference
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    reference, horizon, window = DESIGN[args.model]
    revision = verify_model(args.model, args.path)
    family = ReleasedFamily(args.model, args.path, initial_capacity=512)
    if args.ouro_holdout:
        run_ouro_holdout(family, revision)
        return
    if args.dory_fp32:
        assert family.dory
        family.m.float()
    named = named_parameters(family)
    params = list(named.values())
    observer = Gates(family)
    digest = hashlib.sha256(args.selection.read_bytes()).hexdigest()
    selection = json.loads(args.selection.read_text())
    output = dict(
        model=args.model,
        revision=revision,
        runtime=family.meta,
        dense_precision="BF16"
        if (family.dory and not args.dory_fp32) or family.ink
        else "FP32",
        selection_sha256=digest,
        gsm_sha256=hashlib.sha256(TEST.read_bytes()).hexdigest(),
        reference=reference,
        horizon=horizon,
        backward_window=window,
        seed_capacity=512,
        parameter_count=sum(p.numel() for p in params),
        parameter_names=list(named),
        complete=False,
        data={},
    )
    suffix = f"-{args.corpus}-{args.start}-{args.limit}" if args.corpus else ""
    if args.dory_fp32:
        suffix += "-fp32"
    dest = OUT / (args.model + suffix + ".json.gz")
    for corpus in (args.corpus,) if args.corpus else ("wiki", "gsm"):
        output["data"][corpus] = records = []
        for index, (row, ids, target) in enumerate(sample(family, corpus, selection)):
            if index < args.start:
                continue
            if args.limit and index == args.start + args.limit:
                break
            key = f"correlation-{corpus}-{row}"
            pairs = {"anchor": (reference, reference + 1)}
            if index < 32:
                pairs["tail"] = horizon - 1, horizon
                if family.ink:
                    pairs["tail_lag3"] = horizon - 3, horizon
            depths = sorted({k for pair in pairs.values() for k in pair})
            starts = {k: max(0, k - window) for k in depths}
            rounds, retained = trajectory(
                family, observer, ids, key, target, horizon, set(starts.values())
            )
            gradients, diagnostic_losses = {}, {}
            for k in depths:
                gradients[k], diagnostic_losses[k] = gradient(
                    family, params, starts[k], retained[starts[k]], k, target
                )
                expected = rounds[k - 1]["loss"]
                if abs(expected - diagnostic_losses[k]) > 0.01:
                    raise ValueError(
                        (args.model, corpus, row, k, expected, diagnostic_losses[k])
                    )
            records.append(
                dict(
                    row=row,
                    prefix_pieces=len(ids),
                    target=family.decode([target]),
                    rounds=rounds,
                    gradients={
                        label: dict(a=a, b=b, **compare(gradients[a], gradients[b]))
                        for label, (a, b) in pairs.items()
                    },
                )
            )
            del gradients
            if (index + 1) % 8 == 0 or index == 0:
                print(args.model, corpus, index + 1, flush=True)
                json_dump(dest, output)
        json_dump(dest, output)
    observer.close()
    output["complete"] = True
    json_dump(dest, output)


@torch.no_grad()
def run_ouro_holdout(family, revision):
    """Check stopping signals on new math prefixes and four-choice science questions."""
    assert family.name.startswith("ouro")
    observer = Gates(family)
    source = rows(TEST)
    order = np.random.default_rng(17241).permutation(len(source))
    selected = eligible(source, order, 256, set())[64:]
    result = {"gsm_holdout": [], "arc": []}
    for row, reference in selected:
        item = encode(family, row, reference)
        i = item.intermediate[0]
        ids = item.ids[: len(item.prefix) + i]
        states, _ = trajectory(
            family, observer, ids, f"holdout-gsm-{row}", int(item.targets[i]), 4, set()
        )
        result["gsm_holdout"].append(dict(row=row, rounds=states))
    for item in rows(ARC):
        if item["task"] != "arc":
            continue
        row = item["id"]
        ids = family.encode(item["prompt"])
        options = [family.encode(item["prompt"] + " " + c) for c in "ABCD"]
        assert all(x[:-1] == ids for x in options), row
        h = family.begin(ids, f"holdout-arc-{row}")
        record = []
        for k in range(1, 5):
            h = family.step(h, k)
            logits = family.read(h, [-1]).flatten()[[x[-1] for x in options]]
            logp = logits.log_softmax(-1)
            values = dict(
                loss=-logp[item["gold"]],
                entropy=-(logp.exp() * logp).sum(),
                top=logits.argmax(),
                correct=logits.argmax() == item["gold"],
            )
            if k < 4:
                values["stop_logit"] = (
                    family.m.model.early_exit_gate(h[-1:]).float().squeeze()
                )
            record.append({n: v.item() for n, v in values.items()})
        result["arc"].append(dict(row=row, rounds=record))
    json_dump(
        OUT / (family.name + "-stop-holdout.json.gz"),
        dict(
            model=family.name,
            revision=revision,
            data=result,
            gsm_sha256=hashlib.sha256(TEST.read_bytes()).hexdigest(),
            arc_sha256=hashlib.sha256(ARC.read_bytes()).hexdigest(),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=DESIGN)
    parser.add_argument("path", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--corpus", choices=("wiki", "gsm"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--ouro-holdout", action="store_true")
    parser.add_argument("--dory-fp32", action="store_true")
    run(parser.parse_args())
