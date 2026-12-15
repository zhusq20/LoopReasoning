"""Compare integrated directional derivatives with the next full-prefix loop update."""

import argparse
import json
import math
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from loop_roles_engine import path_of
from run import AutoModelForCausalLM, KVCacheManager, ROOT
from vllm_rlt.kernels.activation import silu_and_mul_reference

MODELS = ("huginn-0125", "ouro-2.6b")
START_ROUNDS = (1, 3, 8, 30)
OUT = ROOT / "results/loop_jacobian"


class DensePrefixAttention:
    """Attend within one complete prefix using differentiable PyTorch operations."""

    def _write_prepared(self, layer, batch, k, v):
        self.k, self.v = k, v

    def _attend_prepared(self, layer, batch, q):
        q, k, v = (x.transpose(0, 1) for x in (q, self.k, self.v))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        future = torch.ones_like(scores[0], dtype=torch.bool).triu(1)
        return (scores.masked_fill(future, -torch.inf).softmax(-1) @ v).transpose(0, 1)


def relative_error(estimate, target):
    return ((estimate.double() - target.double()).norm() / target.double().norm()).item()


def metrics(estimate, target):
    pred, actual = estimate.double().flatten(), target.double().flatten()
    return {
        "relative_vector_error": relative_error(estimate, target),
        "cosine": F.cosine_similarity(pred, actual, dim=0).item(),
        "predicted_over_actual_length": (pred.norm() / actual.norm()).item(),
    }


def check_segment(step, native, h, following, after, generator, fixed_order=None):
    delta, actual = following - h, after - following

    def jvp(s, vector):
        return torch.func.jvp(step, (h + s * delta,), (vector,))[1]

    start = jvp(0, delta)
    midpoint = jvp(0.5, delta)
    random = torch.randn(delta.shape, generator=generator, device=h.device)
    random *= delta.norm() / random.norm()
    native_following, native_after = native(h), native(following)
    row = {
        "input_step_relative_to_state": (delta.norm() / h.norm()).item(),
        "observed_gain": (actual.norm() / delta.norm()).item(),
        "start_jvp_gain": (start.norm() / delta.norm()).item(),
        "start_random_direction_gain": (jvp(0, random).norm() / random.norm()).item(),
        "start_jvp": metrics(start, actual),
        "midpoint": metrics(midpoint, actual),
        "copy_previous_step": metrics(delta, actual),
        "native_endpoint_error": max(
            relative_error(native_following, following), relative_error(native_after, after)
        ),
        "native_update_error": relative_error(native_after - native_following, actual),
        "quadrature": {},
    }
    eps = 0.01
    fd = (step(h + (0.5 + eps) * delta) - step(h + (0.5 - eps) * delta)) / (2 * eps)
    row["midpoint_finite_difference_error"] = relative_error(fd, midpoint)
    for order in ((fixed_order,) if fixed_order is not None else (2, 4, 8, 16, 32, 64, 128)):
        nodes, weights = np.polynomial.legendre.leggauss(order)
        estimate = torch.zeros_like(actual, dtype=torch.float64)
        for node, weight in zip(nodes, weights, strict=True):
            tangent = jvp((node + 1) / 2, delta)
            estimate.add_(tangent, alpha=float(weight / 2))
        result = metrics(estimate, actual)
        row["quadrature"][order] = result
        if order >= 8 and result["relative_vector_error"] < 0.001:
            break
    return row


@torch.no_grad()
def measure(model_name, selected_ids, grid_factor=0):
    model_path = path_of(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, device="cuda", dtype=torch.float32
    ).eval()
    model.requires_grad_(False)
    cfg = model.config
    huginn = model_name == "huginn-0125"
    source = ROOT / "results/real_loop_paths" / f"{model_name}.json"
    rows = {r["id"]: r for r in json.loads(source.read_text()) if r["arm"] == "native"}
    folder = OUT / {0: "", 1: "fixed_grid", 2: "double_grid"}[grid_factor]
    folder.mkdir(exist_ok=True, parents=True)
    revision = (
        (model_path / ".cache/huggingface/download/config.json.metadata")
        .read_text()
        .splitlines()[0]
    )
    for item_id in selected_ids:
        record = rows[item_id]
        ids = ([cfg.bos_token_id] if huginn else []) + record["ids"]
        tokens = torch.tensor(ids, device="cuda")
        n = len(ids)
        cache = KVCacheManager(
            cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            cfg.head_dim,
            math.ceil(n / 16) + 1,
            16,
            1,
            device="cuda",
            dtype=torch.float32,
            backend="triton",
            recurrent_layers=getattr(model, "recurrent_kv_layers", None),
        )
        assert cache.allocate("p", n)
        meta = cache._prepare_batch(["p"] * n, [0] * n, list(range(n)))
        index = int(item_id.split("-")[1]) + (16 if item_id.startswith("gsm") else 0)
        seed = 100 + index
        if huginn:
            combined = model.prelude_prepared(tokens, meta, cache)
            _, fixed = combined.split(cfg.n_embd, dim=-1)
            # Match the original study's shared CPU initial draw and BF16 rounding.
            g = torch.Generator().manual_seed(seed)
            std = cfg.initializer_range
            initial = torch.empty(n, cfg.n_embd)
            torch.nn.init.trunc_normal_(initial, std=std, a=-3 * std, b=3 * std, generator=g)
            initial = (initial * math.sqrt(cfg.n_embd)).to(torch.bfloat16).to("cuda", torch.float32)
        else:
            initial = model.prelude(tokens)

        def one_round(h, attention):
            combined = torch.cat((h, fixed), dim=-1) if huginn else h
            result, _ = model.recurrent_prepared(combined, meta, attention, compute_gate=False)
            return result[:, : h.shape[-1]]

        def native(h):
            return one_round(h, cache)

        def step(h):
            # The native Ouro fused activation does not expose a forward derivative.
            ctx = (
                nullcontext()
                if huginn
                else patch("vllm_rlt.models.ouro.silu_and_mul", silu_and_mul_reference)
            )
            with ctx:
                return one_round(h, DensePrefixAttention())

        trajectory = [initial]
        for _ in range(max(START_ROUNDS) + 2):
            trajectory.append(step(trajectory[-1]))
        generator = torch.Generator(device="cuda").manual_seed(3117 + index)
        results = {}
        for t in START_ROUNDS:
            fixed_order = None
            if grid_factor:
                fixed_order = grid_factor * (8 if huginn else {1: 64, 3: 16, 8: 8, 30: 8}[t])
            row = check_segment(step, native, *trajectory[t : t + 3], generator, fixed_order)
            results[t] = row
            print(model_name, item_id, t, list(row["quadrature"].items())[-1], flush=True)
        data = dict(
            model=model_name,
            revision=revision,
            item=item_id,
            input_ids=ids,
            initial_seed=seed if huginn else None,
            random_probe_seed=3117 + index,
            dtype="float32",
            torch_version=torch.__version__,
            results=results,
        )
        dest = folder / f"{model_name}_{item_id}.json"
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("ids", nargs="+", help="e.g. arc-0 gsm-0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fixed-grid",
        dest="grid_factor",
        action="store_const",
        const=1,
        help="Use frozen quadrature orders on held-out prompts",
    )
    mode.add_argument(
        "--double-grid",
        dest="grid_factor",
        action="store_const",
        const=2,
        help="Double the frozen orders for a separate precision check",
    )
    parser.set_defaults(grid_factor=0)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    measure(args.model, args.ids, args.grid_factor)
