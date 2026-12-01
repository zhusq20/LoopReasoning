"""Resolve Dory's first, highly curved segment by subdividing the integration path."""

import argparse
import json

import torch

from check_jacobian_families import OUT, DenseAttention, DenseModel, compare, integrate, length
from real_loop_paths import questions


def adaptive(step, h, end, actual, max_depth, target=0.0005):
    # Endpoints choose which intervals to subdivide. Only JVPs enter the estimate.
    # A floor prevents recursion into differences at the FP32 resolution.
    scale = length(actual)
    leaves = []
    calls = 0

    def part(a, b, ya, yb, width, depth):
        nonlocal calls
        q = integrate(step, a, b - a, 8)
        calls += 8
        error = length(q - (yb.double() - ya.double())) / scale
        if error <= max(target * width, 0.00004) or depth == max_depth:
            leaves.append([width, depth, error])
            return q
        mid = (a + b) * 0.5
        ym = step(mid)
        return part(a, mid, ya, ym, width / 2, depth + 1) + part(
            mid, b, ym, yb, width / 2, depth + 1
        )

    z = part(h, end, step(h), step(end), 1, 0)
    return dict(
        relative_vector=compare(z, actual),
        jvp_evaluations=calls,
        intervals=len(leaves),
        max_subdivision=max(x[1] for x in leaves),
        sum_interval_errors=sum(x[2] for x in leaves),
    )


@torch.no_grad()
def main(args):
    torch.set_float32_matmul_precision("highest")
    name = "dory1.0-4b-bf16"
    model = DenseModel(name, dory_device="cpu")
    b = model.model.backbone
    del model.model.lm_head
    for i in b.output_layers:
        b.layers[i] = torch.nn.Identity()
    model.model.cuda()
    items = []
    for k, p, _ in questions(8):
        if args.items and k not in args.items:
            continue
        _, h, _, _ = model.setup(p, 0)
        items.append((k, h, model.fixed, model.meta))
    del b.embeddings
    for i in b.input_layers:
        b.layers[i] = torch.nn.Identity()
    torch.cuda.empty_cache()
    dest = OUT / "dory_first_step"
    if args.max_depth != 8:
        dest = dest / f"depth{args.max_depth}"
    dest.mkdir(exist_ok=True, parents=True)
    for k, h, fixed, meta in items:
        path = dest / f"{k}.json"
        if path.exists():
            continue

        def step(x):
            out, _ = model.model.recurrent_prepared(
                torch.cat((x, fixed), dim=-1), meta, DenseAttention(), compute_gate=False
            )
            return out[:, : x.shape[-1]].contiguous()

        end = step(h)
        actual = step(end) - end
        row = adaptive(step, h, end, actual, args.max_depth)
        path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
        print(k, row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", nargs="+")
    parser.add_argument("--max-depth", type=int, default=8)
    main(parser.parse_args())
