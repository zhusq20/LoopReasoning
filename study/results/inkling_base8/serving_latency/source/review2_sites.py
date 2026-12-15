"""Single-pass whole-state swaps on the held-out paired lookup tables."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import torch
from review_layers import sample, GROUPS, OUT as LAYERS
from restore_review_bridge import Capture, old, load

OUT = LAYERS.parent / "review2/sites"


def regions(tk, a, b, *, answer_marker="<|content_text|>"):
    (pos,) = [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    assert tk.decode([a[pos]]).strip() in ("Alice", "Bob", "Clara", "David", "Emma")
    tail = tk.encode(" end up?\n", add_special_tokens=False)
    start = pos + 1 + len(tail)
    assert a[pos + 1 : start] == tail and tk.decode([a[start]]) == "A"
    assert tk.decode([a[-1]]) == answer_marker
    return dict(
        name=[pos],
        question=range(pos + 1, start),
        options=range(start, len(a) - 1),
        answer=[len(a) - 1],
    )


def control(model, base, target, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    split = model.prelude_blocks * model.config.width
    delta = target.float() - base.float()
    shifts = []
    for part in (delta[:, :split], delta[:, split:]):
        noise = torch.randn(part.shape, generator=g, device="cuda")
        noise -= part * (
            (noise * part).sum(-1, True) / part.square().sum(-1, True).clamp_min(1e-20)
        )
        noise *= part.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True)
        torch.testing.assert_close(noise.norm(dim=-1), part.norm(dim=-1))
        shifts.append(noise)
    return (base.float() + torch.cat(shifts, -1)).to(base.dtype)


def batch(model, tk, start, labels):
    ids, ends, letters, y, gold = sample(tk, start)
    seqs = [s[: n + 1] for s, n in zip(ids.tolist(), ends.tolist())]
    width = ids.size(1)
    bounds = [regions(tk, seqs[i], seqs[i + 1]) for i in range(0, len(seqs), 2)]
    states, meta = old.features(model, seqs, width, tk.eos_token_id)
    ends += torch.arange(len(ids), device="cuda") * width
    offset = model.prelude_blocks * model.config.width

    def predict(h):
        return (
            old.read(model, h, meta, ends, letters.expand(len(ids), -1))
            .argmax(-1)
            .tolist()
        )

    clean = predict(states[5])
    for i in range(len(ids)):
        if start + i // 2 >= 2500:
            assert y[i].tolist() == labels[start + i // 2, i % 2]
    for j, site in enumerate(bounds[0]):
        loc = torch.tensor(
            [i * width + p for i in range(len(ids)) for p in bounds[i // 2][site]],
            device="cuda",
        )
        donor = ((loc // width) ^ 1) * width + loc % width
        for t in range(1, 6):
            base = states[t][loc, :-1]
            swap = states[t][donor, :-1]
            random = control(model, base, swap, 121405 + start * 20 + 5 * j + t)
            result = {}
            for arm, change in [("swap", swap), ("random", random)]:
                h = states[t].clone()
                h[loc, :-1] = change
                for d in range(t + 1, 6):
                    h, _ = model.recurrent_prepared(h, meta, None)
                    if d == t + 1:
                        h[loc, :offset] = states[d][loc, :offset]
                result[arm] = predict(h)
            for i in range(len(ids)):
                if start + i // 2 >= 2500:
                    yield dict(
                        table=start + i // 2,
                        query=i % 2,
                        site=site,
                        loop=t,
                        orig=gold[i],
                        cf=gold[i ^ 1],
                        clean=clean[i],
                        swap=result["swap"][i],
                        random=result["random"][i],
                    )


@torch.inference_mode()
def run(weights):
    tk, lm = load(weights)
    model = Capture(weights, lm)
    with gzip.open(LAYERS / "test_predictions.jsonl.gz", "rt") as f:
        labels = {(r["table"], r["query"]): r["gold"] for r in map(json.loads, f)}
    assert len(labels) == 1000
    dest = OUT / "cases.csv"
    with dest.with_suffix(".tmp").open("w", newline="") as f:
        writer = None
        count = 0
        for start in range(2500 // GROUPS * GROUPS, 3000, GROUPS):
            for row in batch(model, tk, start, labels):
                if writer is None:
                    writer = csv.DictWriter(
                        f, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
                count += 1
            f.flush()
            print(start, count, flush=True)
    assert count == 20000
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    run(p.parse_args().weights)
