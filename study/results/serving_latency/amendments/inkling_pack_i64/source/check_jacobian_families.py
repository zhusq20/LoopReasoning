"""Full-prefix loop derivatives on Dory, Parcae, and both Inkling checkpoints."""

import argparse
import json
import math

import numpy as np
import torch
from tokenizers import Tokenizer

from loop_roles_engine import path_of
from real_loop_paths import questions
from verify_loop_jacobian import AutoModelForCausalLM, KVCacheManager, ROOT

OUT = ROOT / "results/loop_jacobian/families"
ROUNDS = {
    "dory1.0-4b-bf16": 2,
    "parcae-770m": 8,
    "inkling-2-mini": 3,
    "tml-d24-varloop-research": 5,
}


class DenseAttention:
    def _write_prepared(self, layer, batch, k, v):
        self.k, self.v = k, v

    def _attend_prepared(self, layer, batch, q, window=None):
        heads = q.size(1) // self.k.size(1)
        q, k, v = (
            x.transpose(0, 1)
            for x in (
                q,
                self.k.repeat_interleave(heads, dim=1),
                self.v.repeat_interleave(heads, dim=1),
            )
        )
        n = q.size(1)
        distance = (
            torch.arange(n, device=q.device)[:, None] - torch.arange(n, device=q.device)[None]
        )
        allowed = distance >= 0
        if window is not None:
            allowed &= distance < window
        return (
            ((q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1)))
            .masked_fill(~allowed, -torch.inf)
            .softmax(-1)
            @ v
        ).transpose(0, 1)


def length(x):
    return x.double().norm().item()


def ratio(a, b):
    return a / b if b else None


def compare(pred, actual):
    a, b = length(pred), length(actual)
    return {
        "relative_error": ratio(length(pred.double() - actual.double()), b),
        "cosine": ratio((pred.double() * actual.double()).sum().item(), a * b),
    }


def jvp(step, x, v):
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, v.contiguous())
        tangent = torch.autograd.forward_ad.unpack_dual(step(dual)).tangent
        if tangent is None:
            raise RuntimeError("No forward derivative on this model path")
        return tangent.clone()


def integrate(step, h, delta, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    result = torch.zeros_like(delta, dtype=torch.float64)
    for s, weight in zip(nodes, weights, strict=True):
        result.add_(jvp(step, h + float((1 + s) / 2) * delta, delta), alpha=float(weight / 2))
    return result


class DenseModel:
    def __init__(self, name, dory_device="cuda"):
        self.name = name
        self.path = path_of(name)
        self.parcae = name.startswith("parcae")
        if self.parcae:
            from parcae_prefill import ParcaePrefill

            self.model = ParcaePrefill(self.path, dtype=torch.float32)
            self.revision = self.model.checkpoint
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.path, device=dory_device, dtype=torch.float32
            )
            self.revision = (
                (self.path / ".cache/huggingface/download/config.json.metadata")
                .read_text()
                .splitlines()[0]
            )
        self.model.eval().requires_grad_(False)
        self.tokenizer = Tokenizer.from_file(str(self.path / "tokenizer.json"))

    def setup(self, prompt, seed):
        cfg = self.model.config
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        if self.parcae:
            ids = [cfg.bos_token_id] + ids
        n = len(ids)
        cache = KVCacheManager(
            cfg.num_hidden_layers if self.parcae else cfg.num_kv_layers,
            cfg.num_key_value_heads,
            cfg.head_dim,
            math.ceil(n / 16) + 1,
            16,
            1,
            device="cuda",
            dtype=torch.float32,
            backend="triton",
            recurrent_layers=self.model.recurrent_kv_layers,
        )
        assert cache.allocate("p", n)
        meta = cache._prepare_batch(["p"] * n, [0] * n, list(range(n)))
        torch.cuda.manual_seed(seed)
        initial, fixed = self.model.prelude_prepared(
            torch.tensor(ids, device="cuda"), meta, cache
        ).chunk(2, dim=-1)
        self.fixed, self.meta = fixed, meta

        def run(h, attention):
            out, _ = self.model.recurrent_prepared(
                torch.cat([h, fixed], dim=-1), meta, attention, compute_gate=False
            )
            return out[:, : h.size(-1)].contiguous()

        return (
            ids,
            initial.contiguous(),
            lambda h: run(h, DenseAttention()),
            lambda h: run(h, cache),
        )


def cross_depth(step, states, early, late):
    # One absolute size across both states and both real directions, within each question.
    eps = 0.001 * min(length(states[t]) for t in (early, late))
    results = {}
    for t in (early, late):
        h = states[t]
        for s in (early, late):
            v = states[s + 1] - states[s]
            if not length(v):
                continue
            v = v / length(v)
            local = jvp(step, h, v)
            change = (step(h + eps * v) - step(h - eps * v)) / (2 * eps)
            results[f"{t},{s}"] = {
                "local_gain": length(local),
                "finite_gain": length(change),
                "epsilon": eps,
                "finite_vs_local": compare(change, local),
            }
    return results


@torch.no_grad()
def measure(model, name, item, prompt):
    seed = 100 + int(item.split("-")[1]) + (16 if item.startswith("gsm") else 0)
    ids, initial, step, native = model.setup(prompt, seed)
    ink = name.startswith(("inkling", "tml"))
    early, late = (0, 1) if name.startswith("dory") else (1, ROUNDS[name] - 1)
    depths = sorted(set((1, 3, 8, 30, early, late, ROUNDS[name] - 2)) - {-1})
    first_index = 1 if ink else 0
    depths = [t for t in depths if t >= first_index]
    states = {first_index: initial}
    for t in range(first_index, max(depths) + 2):
        states[t + 1] = step(states[t])
    rng = torch.Generator(device="cuda").manual_seed(3117 + seed)
    rows = {}
    for t in depths:
        h, nxt, after = [states[t + j] for j in range(3)]
        d, actual = nxt - h, after - nxt
        mag = length(d)
        scale = length(nxt)
        ng = native(nxt) - native(h)
        nerr = length(ng - actual)
        row = {
            "input_relative_step": ratio(mag, length(h)),
            "output_relative_step": ratio(length(actual), scale),
            "actual_gain": ratio(length(actual), mag),
            "native_abs_error_over_state": ratio(nerr, scale),
            "native_update_error": ratio(nerr, length(actual)),
        }
        tangent = jvp(step, h, d)
        gains = []
        for _ in range(4):
            v = torch.randn(h.shape, device=h.device, generator=rng)
            gains.append(length(jvp(step, h, v)) / length(v))
        row.update(
            local_gain=ratio(length(tangent), mag),
            local=compare(tangent, actual),
            random_gains=gains,
        )
        if ink:
            row.update(model.route_checks(step, h, nxt, actual))
        else:
            for order in (8, 16):
                z = integrate(step, h, d, order)
                row[f"integral{order}"] = compare(z, actual)
                row[f"abs_error{order}_over_state"] = ratio(length(z - actual), scale)
        rows[t] = row
    result = {
        "model": name,
        "revision": model.revision,
        "item": item,
        "ids": ids,
        "seed": seed,
        "normal_rounds": ROUNDS[name],
        "cross_depth_rounds": [early, late],
        "rows": rows,
        "cross_depth": cross_depth(step, states, early, late),
    }
    if ink:
        result["implementation_check"] = model.validation
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=ROUNDS)
    p.add_argument("--items", nargs="+")
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(exist_ok=True, parents=True)
    records = {k: p for k, p, _ in questions(8)}
    if args.model.startswith(("inkling", "tml")):
        from inkling_jacobian import InklingModel

        model = InklingModel(args.model)
    else:
        model = DenseModel(args.model)
    for item in args.items or records:
        dest = OUT / f"{args.model}_{item}.json"
        if dest.exists():
            continue
        obj = measure(model, args.model, item, records[item])
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
        tmp.replace(dest)
        print(item, {t: r["actual_gain"] for t, r in obj["rows"].items()}, flush=True)
