"""Fit the Figure 2a ridge readouts and localize hop readout to a layer execution."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from review_layers import GROUPS, LAYERS, OUT, PASSES, ROOT, sha

D = (1, 2, 3, 5, 10)


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fit(x, y):
    # bank_readout.fit_predict, retaining the coefficients for the intervention.
    mean = x.mean(0)
    x = x - mean
    gram = x.T @ x
    gram.diagonal().add_(0.2 * x.square().sum() / len(x))
    w = torch.linalg.solve(gram, x.T @ (y - y.mean(0)))
    return w, y.mean(0) - mean @ w


def position(j):
    return dict(loop=j // LAYERS + 1, layer=j % LAYERS + 1)


def first_pair(a):
    good = a >= 0.5
    return next((j for j in range(len(a) - 1) if good[j] and good[j + 1]), None)


def read_states(cache):
    files = sorted(cache.glob("states_*.npz"))
    assert [int(p.stem[-4:]) for p in files] == list(range(0, 3000, GROUPS))
    info = [json.loads(p.read_text()) for p in cache.glob("extract_*.json")]
    assert info and all(d == info[0] for d in info)
    assert info[0]["extract"] == sha(ROOT / "review_layers.py")
    assert info[0]["protocol"] == sha(OUT / "protocol.md")
    x = torch.empty((6000, LAYERS * PASSES, 2304), device="cuda", dtype=torch.float16)
    labels = []
    for p in files:
        offset = int(p.stem[-4:]) * 2
        with np.load(p) as f:
            t = torch.from_numpy(f["x"])
            x[offset : offset + len(t)].copy_(t)
            labels.append(f["y"])
    return x, np.concatenate(labels), info[0]


def shared_check(x, enc, y):
    old = ROOT / "results/tml-d24-varloop-research/probe_bank/readouts.csv"
    with old.open() as f:
        rows = {
            (int(r["test_depth"]), int(r["hop"])): float(r["acc"])
            for r in csv.DictReader(f)
            if (r["split"], r["position"], r["train_depth"], r["groups"])
            == ("test", "answer_prefix", "shared", "2000")
        }
    bank = (
        x[:, [d * LAYERS - 1 - j for d in D for j in (6, 0)]]
        .reshape(6000, len(D), -1)
        .float()
    )
    w, b = fit(bank[:4000].flatten(0, 1), enc.repeat_interleave(len(D), 0))
    pred = (bank[5000:] @ w + b).reshape(1000, len(D), 3, 5).argmax(-1).cpu().numpy()
    output = []
    for i, d in enumerate(D):
        for j in range(3):
            acc = float((pred[:, i, j] == y[5000:, j]).mean())
            output.append(dict(loop=d, hop=j + 1, archive=rows[d, j + 1], rerun=acc))
    write("boundary_check.csv", output)


@torch.inference_mode()
def main(cache):
    x, y, info = read_states(cache)
    enc = torch.tensor(
        np.eye(5, dtype=np.float32)[y[:4000]].reshape(4000, 15), device="cuda"
    )
    perm = np.random.default_rng(702).permutation(2000)
    both = torch.cat([enc, enc.reshape(2000, 2, 15)[perm].reshape(4000, 15)], 1)
    dev = []
    coefs = []
    for j in range(PASSES * LAYERS):
        z = x[:5000, j].float()
        w, b = fit(z[:4000], both)
        coefs.append((w, b))
        dev.append((z[4000:] @ w[:, :15] + b[:15]).reshape(-1, 3, 5).argmax(-1))
    dev = (torch.stack(dev, 1).cpu().numpy() == y[4000:5000, None]).mean(0)
    lock = dict(run=info, fit_code=sha(Path(__file__)), sites=[])
    for h in (0, 1):
        a = dev[: 5 * LAYERS, h]
        j = first_pair(a)
        method = "two_at_50"
        if j is None:
            j, method = int(a.argmax()), "maximum"
        lock["sites"].append(
            dict(
                hop=h + 1, **position(j), step=j, rule=method, dev_accuracy=float(a[j])
            )
        )
    path = OUT / "selection.json"
    if path.exists():
        assert json.loads(path.read_text()) == lock
    else:
        path.write_text(json.dumps(lock, indent=2) + "\n")
    print(lock, flush=True)
    # Store only the predictors used for the swaps or the next-hop readout.
    need = {s["step"] for s in lock["sites"]} | {59}
    torch.save(
        {
            j: (coefs[j][0][:, :15].cpu().clone(), coefs[j][1][:15].cpu().clone())
            for j in need
        },
        cache / "fit.pt",
    )
    test = []
    for j, (w, b) in enumerate(coefs):
        test.append((x[5000:, j].float() @ w + b).reshape(-1, 2, 3, 5).argmax(-1))
    predictions = torch.stack(test, 1).cpu().numpy()
    with gzip.open(OUT / "test_predictions.jsonl.gz", "wt") as f:
        for i, (p, g) in enumerate(zip(predictions, y[5000:], strict=True)):
            f.write(
                json.dumps(
                    dict(
                        table=2500 + i // 2,
                        query=i % 2,
                        gold=g.tolist(),
                        predicted=p[:, 0].tolist(),
                        shuffled=p[:, 1].tolist(),
                    ),
                    separators=(",", ":"),
                )
                + "\n"
            )
    shared_check(x, enc, y)
    report()


def report():
    # The test bootstrap needs no hidden states.
    with gzip.open(OUT / "test_predictions.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    assert [(r["table"], r["query"]) for r in rows] == [
        (2500 + i // 2, i % 2) for i in range(1000)
    ]
    y = np.array([r["gold"] for r in rows])
    acc, shuffled = [
        np.array([r[k] for r in rows]) == y[:, None] for k in ["predicted", "shuffled"]
    ]
    block = acc.reshape(500, 2, -1).mean(1)
    rng = np.random.default_rng(18337)
    draws = rng.multinomial(500, np.ones(500) / 500, 10000) @ block / 500
    mean = block.mean(0)
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0).reshape(2, -1, 3)
    # One-sided simultaneous lower band with a common maximum bootstrap deviation.
    band = float(np.quantile((draws - mean).max(1), 0.95))
    mean = mean.reshape(-1, 3)
    results = []
    onset = []
    for h in range(3):
        for j, a in enumerate(mean[:, h]):
            results.append(
                dict(
                    hop=h + 1,
                    **position(j),
                    n=1000,
                    accuracy=a,
                    low=lo[j, h],
                    high=hi[j, h],
                    simultaneous_low=round(max(0, a - band), 6),
                    shuffled=shuffled[:, j, h].mean(),
                )
            )
        times = {
            "above_chance": next(
                (j for j, a in enumerate(mean[:, h]) if a - band > 0.20), None
            ),
            "two_at_50": first_pair(mean[:, h]),
        }
        for label, j in times.items():
            onset.append(
                dict(
                    hop=h + 1,
                    criterion=label,
                    **(position(j) if j is not None else dict(loop="", layer="")),
                    accuracy=mean[j, h] if j is not None else "",
                )
            )
    write("grid.csv", results)
    write("onset.csv", onset)
    print(onset)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    main(a.cache) if a.cache else report()
