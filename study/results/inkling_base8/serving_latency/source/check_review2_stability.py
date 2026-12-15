"""Verify the selected-state identity, including the original model's outer operations."""

import argparse
from pathlib import Path

import torch
from review2_stability import Runner, Text, GRID, rows, baseline


@torch.inference_mode()
def check(name, weights):
    runner = Runner(name, weights)
    for row in rows(GRID / "corpus/texts.jsonl.gz", True, 0, 1):
        if row["index"]:
            continue
        text = Text(row, runner.m)
        runner.prepare(text)
        runner.selected = set()
        (top, _), previous, restart = baseline(runner, text)
        _, h = restart
        model = runner.m.m
        if runner.m.dory:
            from vllm_rlt.models.dory import justnorm

            state, fixed = h.chunk(2, dim=-1)
            expected = torch.cat((justnorm(justnorm(state + fixed)), fixed), dim=-1)
        else:
            expected = model.model.norm(h)
        mask = (previous == top) & ~text.back
        runner.where = mask
        runner.selected = {
            i for i, (_, r, _, _) in enumerate(runner.grid) if r == runner.rounds
        }
        with runner.hooks():
            runner.at = runner.edge + (runner.rounds - 1) * runner.width
            runner.capture = False
            actual = runner.m.step(h, runner.rounds)
            assert torch.equal(actual[mask], expected[mask])
            pred = runner.m.read(actual, slice(None)).argmax(-1)
        # Restore only the selected recurrent states before reading them again.
        actual[mask] = h[mask]
        restored = runner.m.read(actual, slice(None)).argmax(-1)
        print(
            name,
            row["dataset"],
            "stable",
            int(mask.sum()),
            "changed",
            int(((pred != top) & mask).sum()),
            "after_state_reset",
            int(((restored != top) & mask).sum()),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["ouro-1.4b", "ouro-2.6b", "dory1.0-4b-bf16"])
    p.add_argument("weights", type=Path)
    args = p.parse_args()
    check(args.model, args.weights)
