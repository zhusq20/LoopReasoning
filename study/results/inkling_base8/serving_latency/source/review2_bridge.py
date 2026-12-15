"""Sustained natural interchange and timed restoration on the locked Figure 3b pairs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from restore_review_bridge import Capture, load, old

OUT = old.ROOT / "results/review2/bridge"


def indices(tk, rows, specs, width, site):
    instruction = tk.encode(" select one", add_special_tokens=False)
    assert len(instruction) == 2
    take, give, lengths = [], [], []
    for i, (r, s) in enumerate(zip(rows, specs, strict=True)):
        if r["task"] != "final":
            continue
        (j,) = [
            j
            for j, other in enumerate(rows)
            if other["group"] == r["group"] and other["task"] == "final" and j != i
        ]
        assert rows[j]["stem"] == r["donor"] and rows[j]["gold"] == r["cf"]
        pair = [s, specs[j]]
        if site == "question_reference":
            a, b = old.location(pair, site)
        else:
            a, b = [
                [
                    k
                    for k in range(len(x["prefix"]), len(x["ids"]) - 1)
                    if x["ids"][k : k + 2] == instruction
                ]
                for x in pair
            ]
            assert len(a) == len(b) == 1
            a, b = [a[0], a[0] + 1], [b[0], b[0] + 1]
        assert len(a) == len(b)
        take.extend(i * width + k for k in a)
        give.extend(j * width + k for k in b)
        lengths.append(len(a))
    return torch.tensor(take, device="cuda"), torch.tensor(give, device="cuda"), lengths


def batch(model, tk, rows, reference):
    specs = old.batch_specs(tk, rows)
    width = max(len(s["ids"]) for group in specs.values() for s in group)
    clean = specs["clean"]
    states, meta = old.features(
        model, [s["ids"] for s in clean], width, tk.eos_token_id
    )
    ends = torch.tensor(
        [i * width + len(x["ids"]) - 1 for i, x in enumerate(clean)], device="cuda"
    )
    letters = torch.tensor([x["letters"] for x in clean], device="cuda")
    final = [i for i, row in enumerate(rows) if row["task"] == "final"]

    def read(h):
        return old.read(model, h, meta, ends, letters)[final].argmax(-1).tolist()

    baseline = read(states[5])
    for i, pred in zip(final, baseline, strict=True):
        assert pred == reference[rows[i]["id"]]
    for site in ("question_reference", "instruction"):
        take, give, sizes = indices(tk, rows, clean, width, site)
        for restore in (0, 2, 3, 4, 5):
            h = states[1].clone()
            for d in range(1, 6):
                if d > 1:
                    h, _ = model.recurrent_prepared(h, meta, None)
                source = take if restore and d >= restore else give
                h[take] = states[d][source]
            direct = read(h)
            h[take] = states[5][take]
            transmitted = read(h)
            if restore == 0:
                ablated = h
            if restore == 5:
                assert torch.equal(ablated, h)
            for k, i in enumerate(final):
                row = rows[i]
                yield dict(
                    group=row["group"],
                    id=row["id"],
                    site=site,
                    positions=sizes[k],
                    restore=restore,
                    orig=row["gold"],
                    cf=row["cf"],
                    clean=baseline[k],
                    transmitted=transmitted[k],
                    direct=direct[k],
                )


@torch.inference_mode()
def run(weights):
    lock = json.loads((old.OUT / "selection.json").read_text())
    assert (
        hashlib.sha256(Path(old.__file__).read_bytes()).hexdigest()
        == lock["inference_sha256"]
    )
    source = old.dataset()
    assert old.split_groups(source) == lock["split"]
    tk, lm = load(weights)
    model = Capture(weights, lm)
    dest = OUT / "cases.csv"
    with dest.with_suffix(".tmp").open("w", newline="") as f:
        writer = None
        count = 0
        for part in range(4):
            groups = set(lock["split"]["heldout"][part::4])
            rows = sorted(
                [r for r in source if r["group"] in groups],
                key=lambda r: (r["group"], r["id"], r["task"]),
            )
            with (old.OUT / f"heldout_{part}_of_4.csv").open() as src:
                ref = {
                    int(r["id"]): int(r["pred"])
                    for r in csv.DictReader(src)
                    if r["arm"] == "clean"
                    and r["task"] == "final"
                    and r["read_loop"] == "5"
                }
            for j in range(0, len(rows), old.BATCH):
                for rec in batch(model, tk, rows[j : j + old.BATCH], ref):
                    if writer is None:
                        writer = csv.DictWriter(
                            f, fieldnames=list(rec), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(rec)
                    count += 1
                f.flush()
                print(part, j, count, flush=True)
    assert count == 1760
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    run(parser.parse_args().weights)
