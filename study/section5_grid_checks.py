"""Paired attention and position-mask checks on frozen prompts for the grid experiment."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from early_late_inputs import prompt
from section5_grid_measure import GRID, METRICS, ROOT, Runner, Text, rows


@torch.inference_mode()
def run(args):
    runner = Runner(args.model, args.weights)
    record = next(rows(GRID / "corpus/texts.jsonl.gz", True, 0, 1))
    text = Text(record, runner.m)
    runner.prepare(text)
    original = runner.run(text)[0]
    histories = {}
    with runner.hooks():
        handles = []

        def collect(module, args, out):
            t = out[0] if isinstance(out, tuple) else out
            history.append(t.reshape(-1, t.shape[-1])[~text.back].clone())

        for layer in runner.m.layers:
            handles.append(layer.register_forward_hook(collect))
        cell = next(
            i
            for i, g in enumerate(runner.grid)
            if g[0] in ("loop", "segment") and g[3] == 1
        )
        for where in ("none", "back", "all", "front"):
            history = []
            runner.selected = set() if where == "none" else {cell}
            runner.where = where
            z = runner.run(text)[0]
            if where == "none":
                assert torch.equal(z, original)
            histories[where] = history
        for h in handles:
            h.remove()
    for a, b in (("none", "back"), ("all", "front")):
        assert len(histories[a]) == len(histories[b]) == len(runner.grid)
        for layer, (x, y) in enumerate(zip(histories[a], histories[b])):
            assert torch.equal(x, y), (a, b, layer, (x - y).abs().max())
    result = dict(
        model=args.model,
        noop_logits_exact=True,
        prefix_states_exact=True,
        checked_cells=len(runner.grid),
    )
    runner.selected = set()
    if args.entropy:
        errors = []
        for line in (ROOT / "results/early_late_loop/inputs/eval.jsonl").open():
            old = json.loads(line)
            if old["dataset"] != "2Wiki":
                continue
            path = (
                ROOT
                / "results/early_late_loop/eval"
                / args.model
                / "trace"
                / (old["id"] + ".json.gz")
            )
            ref = json.load(gzip.open(path))
            full = prompt(old)
            row = dict(
                dataset="2Wiki",
                id=old["id"],
                text=full + " " + old["answer"],
                cut=len(full),
                units=[
                    [0, len(full), "other"],
                    [len(full), len(full) + 1 + len(old["answer"]), "answer"],
                ],
                passages=[],
                question_start=full.rfind("Question:"),
            )
            text = Text(row, runner.m)
            ids = runner.m.encode(full)
            assert ids == ref["prompt_ids"]
            text.ids = ids
            text.mass = torch.ones((1, len(ids)), device="cuda") / len(ids)
            # Only the full-prompt mean is compared. Keep the native subset axis.
            text.mass = text.mass.expand(9, -1)
            text.input_offsets = text.input_offsets[: len(ids)]
            text.back = text.back[: len(ids)]
            runner.prepare(text)
            with runner.hooks():
                runner.run(text, capture=True)
            new = (
                torch.stack(runner.stats)[:, METRICS.index("entropy"), 0].cpu().numpy()
            )
            errors.append(float(np.max(np.abs(new - np.array(ref["entropy"])[:, 0]))))
            if len(errors) == 64:
                break
        assert len(errors) == 64 and max(errors) < 1e-5, (len(errors), max(errors))
        result.update(
            original_2wiki_texts=len(errors), max_entropy_difference=max(errors)
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("weights", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--entropy", action="store_true")
    run(p.parse_args())
