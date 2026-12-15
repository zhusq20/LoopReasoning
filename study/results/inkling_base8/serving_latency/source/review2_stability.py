"""Measure final-pass skips at positions tagged on the unedited text."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch
from section5_grid_measure import GRID, Runner, Text, rows

OUT = GRID.parent / "review2/stability"
VAR = "tml-d24-varloop-research"
SIZES = {
    "ouro-1.4b": 3072,
    "ouro-2.6b": 768,
    "dory1.0-4b-bf16": 3072,
    VAR: 768,
    "Qwen3-1.7B-Base": 3072,
    "Qwen3-4B-Base": 3072,
}


def scores(z, text):
    top = z.argmax(-1)
    z = z[text.back].float()
    targets = text.targets[text.back, None]
    return top, z.logsumexp(-1) - z.gather(1, targets).squeeze(1)


def baseline(runner, text):
    """Read the state entering the last pass, without modifying the forward."""
    if runner.plain:
        inputs = []

        def save(module, args, kwargs):
            inputs.append(args[0] if args else kwargs["hidden_states"])

        model = runner.m.m
        layer = runner.m.layers[-runner.width]
        with layer.register_forward_pre_hook(save, with_kwargs=True):
            base = scores(runner.run(text)[0], text)
        (h,) = inputs
        previous = model.lm_head(model.model.norm(h))[0]
        return base, previous.argmax(-1), None
    z, cache, _ = runner.run(text, checkpoints=True)
    base = scores(z, text)
    del z
    h = cache[runner.rounds]
    previous = runner.m.read(h, slice(None))
    return base, previous.argmax(-1), (runner.rounds, h)


def measure(runner, row, check):
    text = Text(row, runner.m)
    runner.prepare(text)
    runner.selected = set()
    (top, nll), previous, restart = baseline(runner, text)
    assert nll.numel() > 0 and (~text.back).any()
    stable = top == previous
    result = dict(
        dataset=row["dataset"],
        index=row["index"],
        id=row["id"],
        front=int((~text.back).sum()),
        back=nll.numel(),
        base_loss=float(nll.double().mean()),
    )
    if runner.m.ink:
        repeat, control = scores(runner.run(text)[0], text)
        result.update(
            repeat_delta=float((control - nll).double().mean()),
            repeat_flips=int((repeat != top).sum()),
        )
    runner.selected = {
        i for i, (_, r, _, _) in enumerate(runner.grid) if r == runner.rounds
    }
    assert len(runner.selected) == runner.width
    with runner.hooks():
        if check:
            runner.where = torch.zeros_like(text.back)
            same, loss = scores(runner.run(text, restart=restart)[0], text)
            assert torch.equal(same, top) and torch.equal(loss, nll), (
                "empty mask changed output"
            )
        groups = ["stable"] if runner.plain else ["stable", "unstable"]
        for group in groups:
            mask = ~text.back & (stable if group == "stable" else ~stable)
            runner.where = mask
            pred, loss = scores(runner.run(text, restart=restart)[0], text)
            assert torch.isfinite(loss).all()
            result[group + "_n"] = int(mask.sum())
            result[group + "_flips"] = int(((pred != top) & mask).sum())
            result[group + "_delta"] = float((loss - nll).double().mean())
    return result


@torch.inference_mode()
def run(name, weights):
    provenance = json.loads((GRID / "provenance.json").read_text())
    dest = GRID.parent / "varloop3/stability.csv" if name == VAR else OUT / (name + ".csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    run_cohort(name, weights, provenance["models"][name], dest, SIZES[name])


@torch.inference_mode()
def run_cohort(name, weights, info, dest, size):
    """Use the architecture in name with a verified checkpoint and a separate cohort."""
    torch.backends.cuda.matmul.allow_tf32 = False
    provenance = json.loads((GRID / "provenance.json").read_text())
    corpus = GRID / "corpus/texts.jsonl.gz"
    with corpus.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == provenance["corpus"]
    for filename, digest in info["files_sha256"].items():
        with (weights / filename).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest, filename
    runner = Runner(name, weights)
    done = set()
    if dest.exists():
        with dest.open() as f:
            for r in csv.DictReader(f):
                key = (r["dataset"], int(r["index"]))
                assert None not in r.values() and key not in done
                done.add(key)
    print(
        name,
        info["revision"],
        torch.__version__,
        torch.cuda.get_device_name(),
        len(done),
    )
    start = time.monotonic()
    count = 0
    with dest.open("a", newline="") as f:
        for row in rows(corpus, False, 0, 1):
            limit = size // (3 if row["dataset"] in ("WikiText", "GSM8K") else 6)
            if row["index"] >= limit or (row["dataset"], row["index"]) in done:
                continue
            data = measure(runner, row, count == 0)
            if count == 0:
                writer = csv.DictWriter(f, fieldnames=list(data), lineterminator="\n")
                if not done:
                    writer.writeheader()
            writer.writerow(data)
            f.flush()
            count += 1
            if count <= 2 or count % 50 == 0:
                print(
                    name,
                    count + len(done),
                    row["dataset"],
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    assert count + len(done) == size
    print("complete", name, count + len(done))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=SIZES)
    p.add_argument("weights", type=Path)
    args = p.parse_args()
    run(args.model, args.weights)
