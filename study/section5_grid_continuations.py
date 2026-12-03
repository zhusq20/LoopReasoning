"""Evaluate signed-off continuation parameter files on one resident Inkling backbone."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from section5_grid_measure import GRID, Runner, main


@torch.inference_mode()
def run(args):
    runner = Runner(args.model, args.weights)
    for delta in sorted(args.deltas.glob("*.pt")):
        opts = SimpleNamespace(
            model=args.model,
            weights=args.weights,
            mode=args.mode,
            out=args.out / (delta.stem + ".db"),
            corpus=GRID / "corpus/texts.jsonl.gz",
            pilot=args.pilot,
            alternate=False,
            fp32=False,
            audit64=False,
            shard=0,
            shards=1,
            delta=delta,
            skip_fraction=args.skip_fraction,
            split_fraction=args.split_fraction,
        )
        print(delta.name, flush=True)
        main(opts, runner)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["inkling-2-mini", "tml-d24-varloop-research"])
    p.add_argument("weights", type=Path)
    p.add_argument("deltas", type=Path)
    p.add_argument("mode", choices=["forward", "skip"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--skip-fraction", type=float, choices=[0.5, 1.0], default=1.0)
    p.add_argument("--split-fraction", type=float, choices=[0.25, 0.5], default=0.5)
    args = p.parse_args()
    names = {p.name for p in args.deltas.glob("*.pt")}
    assert names == {
        f"{schedule}_{seed}.pt"
        for schedule in ["three", "mixed"]
        for seed in [117, 519]
    }
    run(args)
