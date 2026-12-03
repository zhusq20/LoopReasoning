"""Matched exit-depth continuations on encyclopedia text and instruction-response data."""

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from early_late_families import PromptAttention, ReleasedFamily, seed_for
from early_late_ifm import json_dump
from section5_released_training import (
    DESIGNS,
    TEST,
    eligible,
    encode,
    evaluate,
    geometry,
    gradients,
    restore,
    rows,
    verify_model,
)

OUT = Path(__file__).resolve().parent / "results/section5_corpus_training"
BATCH, WIKI_TOKENS, LIMIT = 8, 128, 256
DOMAINS = ("wiki", "sft", "tulu", "huginn")
ARMS = ("native", "control")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def wiki_articles(path, limit):
    import pyarrow.parquet as pq

    title_re = re.compile(r"= [^=].*?[^=] =")
    result, title, used = [], None, set()
    i = 0
    for chunk in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=8192):
        for line in chunk[0].to_pylist():
            line = line.strip()
            if title_re.fullmatch(line):
                title = line[2:-2]
            elif (
                title
                and title not in used
                and len(line) >= 1000
                and not line.startswith("=")
            ):
                result.append(dict(row=i, title=title, text=line))
                used.add(title)
                if len(result) == limit:
                    return result
            i += 1
    return result


def dolly_records(path):
    result, seen = [], set()
    for i, row in enumerate(rows(path)):
        inst, context, response = [
            row[k].strip() for k in ("instruction", "context", "response")
        ]
        key = (" ".join(inst.lower().split()), " ".join(context.lower().split()))
        if (
            key in seen
            or not inst
            or len(response) < 120
            or len(inst) + len(context) + len(response) > 740
        ):
            continue
        seen.add(key)
        context = f"\n\nContext:\n{context}" if context else ""
        prompt = f"Instruction:\n{inst}{context}\n\nResponse:"
        result.append(
            dict(
                row=i,
                prompt=prompt,
                user=inst + context,
                answer=response,
                category=row["category"],
            )
        )
    return result


def tulu_records(path):
    import pyarrow.parquet as pq

    result, seen = [], set()
    for batch in pq.ParquetFile(path).iter_batches(
        columns=["id", "messages", "source"], batch_size=8192
    ):
        for row in batch.to_pylist():
            messages = row["messages"]
            if [m["role"] for m in messages] != ["user", "assistant"]:
                continue
            user, answer = [m["content"].strip() for m in messages]
            key = " ".join(user.lower().split())
            if (
                key in seen
                or not user
                or len(answer) < 120
                or len(user) + len(answer) > 700
            ):
                continue
            seen.add(key)
            result.append(
                dict(row=row["id"], user=user, answer=answer, category=row["source"])
            )
    return result


def huginn_records(path):
    import pyarrow.parquet as pq

    f = pq.ParquetFile(path)
    rng = np.random.default_rng(12271)
    offsets = np.cumsum(
        [0] + [f.metadata.row_group(i).num_rows for i in range(f.num_row_groups)]
    )
    result, seen = [], set()
    for g in rng.permutation(f.num_row_groups):
        sequences = (
            f.read_row_group(int(g), columns=["input_ids"]).column(0).to_pylist()
        )
        for offset in rng.permutation(len(sequences)):
            seq = sequences[offset]
            starts = [i for i, x in enumerate(seq) if x == 65504] + [len(seq)]
            for a, b in zip(starts, starts[1:]):
                if b - a > WIKI_TOKENS:
                    tokens = seq[a : a + WIKI_TOKENS + 1]
                    key = tuple(tokens)
                    if key not in seen:
                        result.append(dict(row=int(offsets[g] + offset), ids=tokens))
                        seen.add(key)
                    break
            if len(result) == 480:
                return result
    return result


def prepare(args):
    train, held, dolly = (
        wiki_articles(args.wiki_train, 6000),
        wiki_articles(args.wiki_test, 10000),
        dolly_records(args.dolly),
    )
    held_titles = {r["title"].casefold() for r in held}
    train = [r for r in train if r["title"].casefold() not in held_titles]
    rng = np.random.default_rng(17132)
    train = [train[i] for i in rng.permutation(len(train))[:768]]
    held = [held[i] for i in rng.permutation(len(held))]
    dolly = [dolly[i] for i in rng.permutation(len(dolly))[:832]]
    tulu = tulu_records(args.tulu)
    tulu = [tulu[i] for i in rng.permutation(len(tulu))[:832]]
    if min(len(train), len(dolly) - 64, len(tulu) - 64) < 768 or len(held) < 42:
        raise ValueError("Not enough independent corpus rows")
    json_dump(
        args.corpora,
        dict(
            hashes={
                k: digest(getattr(args, k))
                for k in (
                    "wiki_train",
                    "wiki_test",
                    "dolly",
                    "tulu",
                    "huginn_train",
                    "huginn_test",
                )
            },
            wiki=dict(train=train, test=held[:64]),
            sft=dict(train=dolly[64:], test=dolly[:64]),
            tulu=dict(train=tulu[64:], test=tulu[:64]),
            huginn=dict(
                train=huginn_records(args.huginn_train),
                test=huginn_records(args.huginn_test)[:64],
            ),
        ),
    )


@dataclass
class Item:
    row: int | str
    ids: list[int]
    first: int
    prefix: list[int]

    @property
    def targets(self):
        return len(self.ids) - self.first - 1


def encode_corpus(family, records, domain, size):
    result = []
    for r in records:
        if domain in ("wiki", "huginn"):
            ids = r["ids"] if domain == "huginn" else family.encode(r["text"])
            if len(ids) <= WIKI_TOKENS:
                continue
            ids = ids[: WIKI_TOKENS + 1]
            prefix, first = ids[:64], 0
        else:
            if family.chat is None:
                prompt = r.get("prompt", f"Instruction:\n{r['user']}\n\nResponse:")
                sep = " "
            else:
                prompt = family.chat.apply_chat_template(
                    [dict(role="user", content=r["user"])],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    reasoning_effort="none",
                )
                if family.ink:
                    prompt += "<|message_model|><|content_text|>"
                sep = ""
            prefix = family.encode(prompt)
            ids = family.encode(prompt + sep + r["answer"])
            if (
                len(ids) > LIMIT
                or ids[: len(prefix)] != prefix
                or len(ids) <= len(prefix)
            ):
                continue
            first = len(prefix) - 1
        result.append(Item(r["row"], ids, first, prefix))
        if len(result) == size:
            return result
    raise ValueError(
        f"Not enough {domain} rows for {family.name}; found {len(result)} of {size}"
    )


class BatchedAttention(PromptAttention):
    def _attend_prepared(self, layer, meta, q, window=None):
        q, k, v = (
            x.view(meta.batch, meta.length, *x.shape[1:]).transpose(1, 2)
            for x in (q, self.k, self.v)
        )
        ratio = q.shape[1] // k.shape[1]
        k, v = (x.repeat_interleave(ratio, dim=1) for x in (k, v))
        mask = meta.distance >= 0
        if window:
            mask = mask & (meta.distance < window)
        logits = (q @ k.transpose(-1, -2)).float() / math.sqrt(q.shape[-1])
        p = logits.masked_fill_(~mask, -torch.inf).softmax(-1)
        return (p.to(v.dtype) @ v).transpose(1, 2).reshape(-1, q.shape[1], q.shape[-1])


def begin(family, ids, keys, batches):
    b, length = ids.shape
    pos = torch.arange(length, device=ids.device)
    family.ctx = SimpleNamespace(
        batch=b,
        length=length,
        position_ids=pos.repeat(b),
        positions=range(ids.numel()),
        distance=pos[:, None] - pos[None, :],
        graph_variant="first",
        start=0,
    )
    family.att = batches
    if family.ink:
        return family.m.prefill(ids)
    if not (family.dory or family.seeded):
        return family.m.prelude(ids.flatten())
    h = family.m.prelude_prepared(ids.flatten(), family.ctx, batches)
    if family.seeded:
        std, scale = (
            (family.m.config.initializer_range, math.sqrt(family.width))
            if family.name == "huginn-0125"
            else (family.m.cfg.init.get_std("embedding"), family.m.m.emb_scale)
        )
        # Draw each row at the same capacity, regardless of padding and grouping.
        init = [
            torch.nn.init.trunc_normal_(
                torch.empty(LIMIT, family.width),
                std=std,
                a=-3 * std,
                b=3 * std,
                generator=torch.Generator().manual_seed(seed_for(key)),
            )[:length]
            for key in keys
        ]
        h[:, : family.width] = (torch.cat(init) * scale).to("cuda", torch.bfloat16)
    return h


def batch_tensors(items, width, filler):
    inputs, positions, targets = [], [], []
    for i, x in enumerate(items):
        ids = x.ids[:-1]
        inputs.append(ids + [filler] * (width - len(ids)))
        positions.extend(range(i * width + x.first, i * width + len(ids)))
        targets.extend(x.ids[x.first + 1 :])
    return tuple(torch.tensor(x, device="cuda") for x in (inputs, positions, targets))


def losses(family, items, width, depths, attention, domain, *, window=None):
    ids, positions, targets = batch_tensors(items, width, min(family.eos))
    keys = [f"{domain}-{x.row}" for x in items]
    depth = max(depths)
    early = max(0, depth - window) if window is not None else 0
    h = begin(family, ids, keys, attention)
    if early:
        injection = h[:, family.width :]
        with torch.no_grad():
            for k in range(1, early + 1):
                h = family.step(h, k)
        # The prelude remains trainable through its input to the retained recurrences.
        h = torch.cat((h[:, : family.width], injection), dim=-1)
    for k in range(early + 1, depth + 1):
        h = (
            checkpoint(family.step, h, k, use_reentrant=False)
            if family.ink and torch.is_grad_enabled()
            else family.step(h, k)
        )
        if k in depths:
            logits = family.read(h, positions).float()
            values = F.cross_entropy(logits, targets, reduction="none")
            yield k, torch.stack(
                [v.mean() for v in values.split([x.targets for x in items])]
            )


def ouro_loss(family, batch, width, attention, domain, arm):
    ids, positions, targets = batch_tensors(batch, width, min(family.eos))
    hidden = begin(family, ids, [f"{domain}-{x.row}" for x in batch], attention)
    gates, token_losses = [], []
    for depth in range(1, family.R + 1):
        hidden = family.step(hidden, depth)
        if depth < family.R:
            gates.append(
                family.m.model.early_exit_gate(hidden[positions]).float().squeeze(-1)
            )
        if arm == "native" or depth == family.R:
            token_losses.append(
                F.cross_entropy(
                    family.read(hidden, positions).float(), targets, reduction="none"
                )
            )
    logits = torch.stack(gates)
    continuation = F.logsigmoid(-logits).cumsum(0)
    remaining = torch.cat((torch.zeros_like(continuation[:1]), continuation), dim=0)
    log_prob = torch.cat((remaining[:-1] + F.logsigmoid(logits), remaining[-1:]), dim=0)
    prob = log_prob.exp()
    nll = (
        (prob * torch.stack(token_losses)).sum(0)
        if arm == "native"
        else token_losses[0]
    )
    value = nll + 0.05 * ((prob * log_prob).sum(0) + math.log(family.R))
    return value.mean()


def backward(family, batch, schedule, attention, domain, window, arm):
    family.m.zero_grad(set_to_none=True)
    for _, master in family.master_pairs:
        master.grad = None
    width = max(len(x.ids) - 1 for x in batch)
    if family.name.startswith("ouro-") and arm in ARMS:
        loss = ouro_loss(family, batch, width, attention, domain, arm)
        loss.backward()
        return float(loss.detach())
    count = sum(x.targets for x in batch)
    total = 0.0
    for d in sorted(set(schedule)):
        items = [x for x, depth in zip(batch, schedule, strict=True) if d == depth]
        micro = 2 if family.ink else len(items)
        for start in range(0, len(items), micro):
            group = items[start : start + micro]
            _, values = next(
                losses(family, group, width, (d,), attention, domain, window=window)
            )
            weights = values.new_tensor([x.targets for x in group]) / count
            loss = values.dot(weights)
            loss.backward()
            for param, master in family.master_pairs:
                if param.grad is not None:
                    value = param.grad.float()
                    if master.grad is None:
                        master.grad = value
                    else:
                        master.grad.add_(value)
                    param.grad = None
            total += float(loss.detach())
    return total


@torch.no_grad()
def held_losses(family, held, depths, attention, domain):
    result = []
    for i in range(0, len(held), 4):
        batch = held[i : i + 4]
        width = max(len(x.ids) - 1 for x in batch)
        values = {
            d: v.tolist()
            for d, v in losses(family, batch, width, depths, attention, domain)
        }
        result.extend(
            dict(row=x.row, loss={d: v[j] for d, v in values.items()})
            for j, x in enumerate(batch)
        )
    return result


@torch.no_grad()
def dynamics(family, held, horizon, label):
    family.att = PromptAttention()
    result = []
    for x in held:
        h = family.begin(x.prefix, f"{label}-{x.row}")
        history, distances, reference = [], [], None
        for k in range(1, horizon + 1):
            h = family.step(h, k)
            v = family.view(h).float()
            # Report distances at all rounds after each requested lag is defined.
            if k > 3:
                distances.append(
                    torch.stack(
                        [(v - h0).norm() / h0.norm() for h0 in reversed(history)]
                    )
                )
            history = [*history[-2:], v]
            if k == family.R:
                reference = v
        result.append(
            dict(
                row=x.row,
                lags=torch.stack(distances).tolist(),
                net=((v - reference).norm() / reference.norm()).item(),
            )
        )
    return result


def score(family, held, math_held, depths, attention, domain, horizon, final):
    math = math_held if final else math_held[:8]
    family.att = PromptAttention()
    values = dict(
        math=evaluate(family, math, depths, 8, 0)["loss"],
        math_states=dynamics(family, math[:16] if final else math, horizon, "gsm"),
    )
    values["same_domain_states"] = dynamics(
        family, held[domain][:16] if final else held[domain][:8], horizon, domain
    )
    if final:
        values["corpus_loss"] = {
            d: held_losses(family, samples, depths, attention, d)
            for d, samples in held.items()
        }
    return values


def lora_pair(module, name, out_features, in_features, leading=()):
    device = next(module.parameters()).device
    a = torch.empty(*leading, 8, in_features, device=device, dtype=torch.float32)
    b = torch.zeros(*leading, out_features, 8, device=device, dtype=torch.float32)
    a.uniform_(-1 / math.sqrt(in_features), 1 / math.sqrt(in_features))
    module.register_parameter(f"{name}_a", torch.nn.Parameter(a))
    module.register_parameter(f"{name}_b", torch.nn.Parameter(b))


def linear_lora(module, args, out):
    x = args[0]
    low = F.linear(x, module.lora_a.to(x.dtype))
    return out + 4 * F.linear(low, module.lora_b.to(x.dtype))


def expert_lora(module, x, indices, weights):
    n, k = indices.shape
    flat = indices.flatten()
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=module.num_experts)
    size = counts.max().item()
    starts = counts.cumsum(0) - counts
    dest = (
        flat[order] * size + torch.arange(n * k, device=x.device) - starts[flat[order]]
    )
    packed = x.new_zeros(module.num_experts * size, x.shape[-1]).index_copy(
        0, dest, x[order // k]
    )
    packed = packed.view(module.num_experts, size, -1)

    def project(value, weight, a, b):
        update = (value @ a.to(value.dtype).mT) @ b.to(value.dtype).mT
        return value @ weight.mT + 4 * update

    gate = module._apply_gate(
        project(packed, module.gate_up_proj, module.gate_lora_a, module.gate_lora_b)
    )
    v = project(gate, module.down_proj, module.down_lora_a, module.down_lora_b)
    y = (
        torch.empty_like(v.flatten(0, 1)[dest])
        .index_copy(0, order, v.flatten(0, 1)[dest])
        .view(n, k, -1)
    )
    return (y.float() * weights.float().unsqueeze(-1)).sum(1).to(x.dtype)


def training_parameters(family):
    model = family.m
    if family.dory:
        model.requires_grad_(True)
    elif not family.ink:
        model.float().requires_grad_(True)
    else:
        model.requires_grad_(False)
        torch.manual_seed(1234)
        for layer in model.tm.layers:
            att = layer.self_attn
            for projection in (
                att.q_proj.linear,
                att.k_proj.linear,
                att.v_proj.linear,
                att.o_proj.linear,
                att.o_proj.gate_proj,
            ):
                lora_pair(
                    projection, "lora", projection.out_features, projection.in_features
                )
                projection.register_forward_hook(linear_lora)
            experts = layer.mlp.experts
            for name, weight in (
                ("gate_lora", experts.gate_up_proj),
                ("down_lora", experts.down_proj),
            ):
                lora_pair(
                    experts,
                    name,
                    weight.shape[-2],
                    weight.shape[-1],
                    (experts.num_experts,),
                )
            experts.forward = MethodType(expert_lora, experts)
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


@torch.no_grad()
def copy_master_weights(family):
    for model_param, master in family.master_pairs:
        model_param.copy_(master)


def optimizer(family, named, huginn_code, huginn_lr):
    if family.name == "huginn-0125":
        # Load the authors' optimizer and its sibling SOAP module without importing
        # the cluster launcher and its optional Lightning dependencies.
        pkg = "section5_huginn_recpre"
        if pkg not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                pkg,
                huginn_code / "recpre/optim.py",
                submodule_search_locations=[str(huginn_code / "recpre")],
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[pkg] = module
            spec.loader.exec_module(module)
        official = sys.modules[pkg]
        return official.ELLISAdam(
            official.get_param_groups(named.items()),
            lr=huginn_lr,
            betas=(0.9, 0.95),
            weight_decay=4e-5,
            update_clipping=True,
            atan_adam=True,
            running_init=True,
            decouple_wd=True,
        )
    if family.name == "parcae-770m":
        from recpre.optim import MuonAdamW, get_muon_param_groups

        return MuonAdamW(
            get_muon_param_groups(
                named.items(),
                adamw_lr=6e-5,
                muon_lr=8e-5,
                adamw_betas=(0.8, 0.95),
                adamw_eps=1e-10,
                muon_wd=0.2 * (768 / 1280) ** 2,
            )
        )
    lr, wd = (1e-4, 0.1) if family.ink else (1e-5, 0.0) if family.dory else (3e-5, 0.1)
    return torch.optim.AdamW(
        named.values(), lr=lr, betas=(0.9, 0.95), weight_decay=wd, fused=True
    )


@torch.no_grad()
def normalize_dory(named):
    for name, p in named.items():
        if p.ndim == 2:
            dim = 0 if name.endswith((".o_proj.weight", ".down_proj.weight")) else 1
            p.div_(p.norm(dim=dim, keepdim=True))


def schedules(family, steps):
    rng = np.random.default_rng(1234)
    middle = family.R
    if family.ink:
        mixed = np.concatenate(
            [
                rng.permutation([1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5])
                for _ in range(steps // 12)
            ]
        )
        sampled = np.repeat(mixed[:, None], BATCH, axis=1)
        fixed = np.full_like(sampled, middle)
        return (fixed, sampled) if not family.m.config.is_varloop else (sampled, fixed)
    if family.name.startswith("ouro-"):
        fixed = np.full((steps, BATCH), middle)
        return fixed, fixed.copy()
    if family.dory:
        shared = np.concatenate(
            [rng.permutation([1, 2, 3, 4]) for _ in range(steps // 4)]
        )
        native = np.repeat(shared[:, None], BATCH, axis=1)
        native.reshape(-1)[np.arange(0, steps * BATCH, 10)] = 1
    elif family.name == "huginn-0125":
        sigma = 0.5
        depth = (
            rng.poisson(
                rng.lognormal(math.log(middle) - sigma**2 / 2, sigma, size=steps)
            )
            + 1
        )
        native = np.repeat(depth[:, None], BATCH, axis=1)
        # The published sampler uses one common depth per microbatch.
        base, extra = divmod(int(depth.sum()), steps)
        narrow = rng.permutation([base] * (steps - extra) + [base + 1] * extra)
        return native, np.repeat(narrow[:, None], BATCH, axis=1)
    else:
        model = family.m.m
        depths = []
        model.training = True
        try:
            for i in range(steps):
                model.step = i
                n, k = model._sample_batch_depths(BATCH)
                depths.append((n + k).numpy())
        finally:
            model.training = False
        native = np.stack(depths)
    total = int(native.sum())
    flat = native.size
    base, extra = divmod(total, flat)
    control = rng.permutation([base] * (flat - extra) + [base + 1] * extra).reshape(
        steps, BATCH
    )
    return native, control


def run(args):
    from vllm_rlt.kernels.activation import silu_and_mul_reference
    from vllm_rlt.models import load_tokenizer, ouro

    ouro.silu_and_mul = silu_and_mul_reference
    torch.backends.cuda.matmul.allow_tf32 = True
    revision = verify_model(args.model, args.path)
    family = ReleasedFamily(args.model, args.path, initial_capacity=LIMIT)
    family.chat = load_tokenizer(args.path) if family.ink or family.dory else None
    model_params = training_parameters(family)
    named = (
        {n: p.detach().float().requires_grad_(True) for n, p in model_params.items()}
        if family.dory
        else model_params
    )
    if family.dory and any(
        named[n] is p or named[n].data_ptr() == p.data_ptr()
        for n, p in model_params.items()
    ):
        raise ValueError("Dory requires separate FP32 masters and BF16 model weights")
    family.master_pairs = (
        [(p, named[n]) for n, p in model_params.items()] if family.dory else []
    )
    params = list(named.values())
    initial = [p.detach().clone() for p in params]
    low, middle, high, window = DESIGNS[args.model]
    family.R = middle
    if family.dory:
        low, high, window = 1, 4, 1
    if family.ink:
        low, high, window = 1, 5, 5
    horizon = max(32, 2 * middle)
    grid = sorted({low, middle, high})
    source = json.loads(args.corpora.read_text())
    train = encode_corpus(
        family, source[args.domain]["train"], args.domain, args.steps * BATCH
    )
    held = {
        d: encode_corpus(family, source[d]["test"], d, 40 if d == "wiki" else 48)
        for d in dict.fromkeys((args.domain, "wiki", "sft"))
    }
    test = rows(TEST)
    math = [
        encode(family, *row)
        for row in eligible(
            test, np.random.default_rng(1268).permutation(len(test)), 48, ()
        )
    ]
    batches = [train[j : j + BATCH] for j in range(0, len(train), BATCH)]
    planned = dict(zip(ARMS, schedules(family, args.steps), strict=True))
    att = BatchedAttention()
    with torch.no_grad():
        first = batches[0][:2]
        width = max(len(x.ids) - 1 for x in first)
        _, grouped = next(losses(family, first, width, (middle,), att, args.domain))
        solo = torch.cat(
            [
                next(losses(family, [x], width, (middle,), att, args.domain))[1]
                for x in first
            ]
        )
        torch.testing.assert_close(
            grouped, solo, atol=0.03 if family.ink or family.dory else 0.003, rtol=0
        )
    base = score(family, held, math, grid, att, args.domain, horizon, True)
    path = args.out / f"{args.model}_{args.domain}.json"
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(
        model=args.model,
        revision=revision,
        domain=args.domain,
        hashes=source["hashes"],
        parameters=sum(p.numel() for p in params),
        precision=(
            "BF16 model with FP32 masters and accumulated gradients"
            if family.dory
            else (
                "BF16 model with FP32 LoRA"
                if family.ink
                else "FP32 model with TF32 matmul"
            )
        ),
        rounds=grid,
        backprop=window,
        horizon=horizon,
        steps=args.steps,
        batch=BATCH,
        training_ids=[x.row for x in train],
        train_targets=[x.targets for x in train],
        schedule={arm: depth.tolist() for arm, depth in planned.items()},
        padded_positions=[max(len(x.ids) - 1 for x in b) * BATCH for b in batches],
        batching_check=float((grouped - solo).abs().max()),
        before=base,
        gradient=[],
        arms={},
    )
    print(
        args.model,
        args.domain,
        "baseline",
        len(train),
        sum(report["train_targets"]),
        flush=True,
    )
    for j, batch in enumerate(batches[:2]):
        vectors = {}
        for arm in ARMS:
            backward(family, batch, planned[arm][j], att, args.domain, window, arm)
            vectors[arm] = gradients(params)
        report["gradient"].append(geometry(vectors, [len(params)])["all"])
        del vectors
    changes = {}
    for arm in ARMS:
        restore(params, initial)
        copy_master_weights(family)
        opt = optimizer(family, named, args.huginn_code, args.huginn_lr)
        report["optimizer"] = type(opt).__name__
        report["learning_rates"] = [float(group["lr"]) for group in opt.param_groups]
        trace, measures = [], {}
        report["arms"][arm] = dict(trace=trace, measures=measures)
        for j, batch in enumerate(batches, 1):
            loss = backward(
                family, batch, planned[arm][j - 1], att, args.domain, window, arm
            )
            norm = torch.nn.utils.clip_grad_norm_(
                params, 1, error_if_nonfinite=True
            ).item()
            opt.step()
            if family.dory:
                normalize_dory(named)
                copy_master_weights(family)
            trace.append([loss, norm])
            if j == 1 or j % 8 == 0:
                print(args.model, args.domain, arm, j, round(loss, 4), flush=True)
            if j in (12, args.steps):
                family.m.zero_grad(set_to_none=True)
                for _, master in family.master_pairs:
                    master.grad = None
                measures[j] = score(
                    family, held, math, grid, att, args.domain, horizon, j == args.steps
                )
                json_dump(path, report)
        del opt
        changes[arm] = [p.detach() - p0 for p, p0 in zip(params, initial, strict=True)]
    report["actual_update"] = geometry(changes, [len(params)])["all"]
    json_dump(path, report)
    print(args.model, args.domain, "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("prepare")
    for flag in (
        "wiki-train",
        "wiki-test",
        "dolly",
        "tulu",
        "huginn-train",
        "huginn-test",
        "corpora",
    ):
        a.add_argument(f"--{flag}", type=Path, required=True)
    a = actions.add_parser("run")
    a.add_argument("model", choices=tuple(DESIGNS))
    a.add_argument("domain", choices=DOMAINS)
    a.add_argument("path", type=Path)
    a.add_argument("--corpora", type=Path, required=True)
    a.add_argument("--huginn-code", type=Path)
    a.add_argument("--huginn-lr", type=float, default=4e-5)
    a.add_argument("--steps", type=int, choices=(24, 48), default=48)
    a.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if (
        args.action == "run"
        and args.model == "huginn-0125"
        and args.huginn_code is None
    ):
        a.error(
            "Huginn requires its published recurrent-pretraining checkout via --huginn-code"
        )
    (prepare if args.action == "prepare" else run)(args)
