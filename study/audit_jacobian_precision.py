"""Re-evaluate full loop trajectories with double-precision recurrent arithmetic."""

import argparse
import json

import torch
from torch.overrides import TorchFunctionMode

from check_jacobian_families import OUT, DenseAttention, DenseModel, compare, integrate, length
from real_loop_paths import questions


class PreserveDouble(TorchFunctionMode):
    """Keep the checkpoint's explicit accumulator casts at the audit precision."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.float and args[0].dtype == torch.float64:
            return args[0]
        return func(*args, **(kwargs or {}))


@torch.no_grad()
def audit(name, items, deep_only):
    dest = OUT / "precision"
    dest.mkdir(exist_ok=True, parents=True)
    m = DenseModel(name, dory_device="cpu")
    if not m.parcae:
        b = m.model.backbone
        del m.model.lm_head
        for i in b.output_layers:
            b.layers[i] = torch.nn.Identity()
        m.model.cuda()
    inputs = {}
    for item, prompt, _ in questions(8):
        if deep_only and (dest / f"{name}_{item}.json").exists():
            continue
        if item in items or (deep_only and not items):
            index = int(item.split("-")[1])
            seed = 100 + index + 16 * item.startswith("gsm")
            _, initial, _, _ = m.setup(prompt, seed)
            extra = (m.model.ids, m.model.freqs.double()) if m.parcae else None
            inputs[item] = initial.double(), m.fixed.double(), m.meta, extra
    if not m.parcae:
        b = m.model.backbone
        del b.embeddings
        for i in b.input_layers:
            b.layers[i] = torch.nn.Identity()
    m.model.double()
    torch.cuda.empty_cache()
    with PreserveDouble():
        for item, (h, fixed, meta, extra) in inputs.items():
            if extra:
                m.model.ids, m.model.freqs = extra

            def step(x):
                result, _ = m.model.recurrent_prepared(
                    torch.cat((x, fixed), dim=-1), meta, DenseAttention(), compute_gate=False
                )
                return result[:, : x.shape[-1]].contiguous()

            states = [h]
            for _ in range(32):
                states.append(step(states[-1]))
            diagnostics = {}
            depths = [(30, (4, 8))]
            if not (m.parcae or deep_only):
                depths.append((0, (32, 64)))
            for t, orders in depths:
                h, nxt, after = states[t : t + 3]
                actual, delta = after - nxt, nxt - h
                row = {
                    "output_over_state": length(actual) / length(nxt),
                    "actual_gain": length(actual) / length(delta),
                }
                for order in orders:
                    row[str(order)] = compare(integrate(step, h, delta, order), actual)
                diagnostics[t] = row
                print(name, item, t, row, flush=True)
            path = dest / f"{name}_{item}.json"
            path.write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["parcae-770m", "dory1.0-4b-bf16"])
    p.add_argument("--items", nargs="+")
    p.add_argument(
        "--deep-only", action="store_true", help="Check all missing round-30 trajectories"
    )
    args = p.parse_args()
    audit(args.model, args.items or ([] if args.deep_only else ["arc-0", "gsm-0"]), args.deep_only)
