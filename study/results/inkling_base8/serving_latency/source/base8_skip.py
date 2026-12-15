"""Exact reuse of clean layer outputs up to the first edited cell for the Base grid."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import section5_grid_measure as grid
from paper_depths import BASE


class Reuse(grid.Runner):
    def __init__(self, weights, check):
        super().__init__(BASE, weights)
        self.check = check
        self.checked = set()
        self.reference = False
        assert self.rounds == 3 and self.width == 12 and len(self.grid) == 48

    def wrapped(self, forward):
        # Runner's original forward hook applies the intervention to this unedited output.
        def call(*args, **kwargs):
            if self.reference:
                return forward(*args, **kwargs)
            if not self.selected:
                out = forward(*args, **kwargs)
                self.layers[self.at] = out
                return out
            if self.at <= self.first:
                return self.layers[self.at]
            if self.at in self.selected and self.where == "all":
                return args[0]
            return forward(*args, **kwargs)

        return call

    @contextmanager
    def hooks(self):
        self.layers = {}
        orig = [m.forward for m in self.m.layers]
        step = self.m.step

        def save_final(h, k):
            out = step(h, k)
            if not self.selected and k == self.rounds:
                self.final = out
            return out

        try:
            self.m.step = save_final
            for layer, fn in zip(self.m.layers, orig, strict=True):
                layer.forward = self.wrapped(fn)
            with super().hooks():
                yield
        finally:
            self.m.step = step
            for layer, fn in zip(self.m.layers, orig, strict=True):
                layer.forward = fn
            self.layers.clear()
            self.final = None

    def run(self, text, **kwargs):
        if not self.selected:
            return super().run(text, **kwargs)
        self.first = min(self.selected)
        alt = dict(kwargs)
        if self.grid[self.first][0] == "coda":
            alt["restart"] = self.rounds + 1, self.final
        result = super().run(text, **alt)
        key = self.where, tuple(sorted(self.selected))
        if self.check and key not in self.checked:
            self.reference = True
            try:
                ref = super().run(text, **kwargs)[0]
            finally:
                self.reference = False
            assert torch.equal(ref, result[0]), (
                key,
                (ref - result[0]).abs().max().item(),
            )
            self.checked.add(key)
            if len(self.checked) in (60, 108, 156):
                print("exact logits", len(self.checked), flush=True)
                self.check.write_text(
                    json.dumps(dict(model=BASE, full_logits_equal=len(self.checked)))
                    + "\n"
                )
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--check", type=Path)
    p.add_argument("--cooperate", choices=("primary", "helper"), default="helper")
    p.add_argument("--helper-texts", type=int)
    a = p.parse_args()
    params = SimpleNamespace(
        **vars(a),
        model=BASE,
        mode="skip",
        corpus=grid.GRID / "corpus/texts.jsonl.gz",
        delta=None,
        audit64=False,
        pilot=False,
        fp32=False,
        alternate=False,
        shard=0,
        shards=1,
        skip_fraction=1.0,
        split_fraction=0.5,
    )
    grid.main(params, runner=Reuse(a.weights, a.check))
