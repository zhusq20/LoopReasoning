"""Interchange the decoded hop at a single intermediate Inkling-V layer."""

import csv
import json

import numpy as np
import torch

from review_layers import GROUPS, OUT, ROOT, arguments, load, run_layers, sample, sha


@torch.inference_mode()
def batch(model, tk, start, cache, sites, coefs, *, passes=5):
    ids, ends, letters, y, gold = sample(tk, start)
    endpoint = passes * 12 - 1
    other = torch.arange(len(ids), device="cuda") ^ 1
    records = []
    with np.load(cache / f"states_{start:04d}.npz") as f:
        assert np.array_equal(y, f["y"]) and np.array_equal(gold, f["gold"])
        original = torch.tensor(f["x"], device="cuda").float()

    def evaluate(h, j, hop):
        w, b = coefs[j]
        c = slice(5 * hop, 5 * hop + 5)
        return (h.float() @ w[:, c] + b[c]).argmax(-1).tolist()

    for site in sites:
        h, j = site["hop"] - 1, site["step"]
        w = coefs[j][0][:, 5 * h : 5 * h + 5]
        basis = torch.linalg.qr(w[:, :4] - w[:, 4:]).Q
        x = original[:, j]
        delta = ((x[other] - x) @ basis) @ basis.T
        torch.testing.assert_close(
            (x + delta) @ basis, x[other] @ basis, atol=5e-4, rtol=1e-4
        )
        noise = torch.randn(
            x.shape,
            generator=torch.Generator(device="cuda").manual_seed(
                654927 + start * 2 + h
            ),
            device="cuda",
        )
        noise -= (noise @ basis) @ basis.T
        noise *= delta.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True)
        torch.testing.assert_close(delta.norm(dim=-1), noise.norm(dim=-1))
        for arm, d in (("clean", None), ("target", delta), ("random", noise)):
            read = {}

            def change(step, out, rows, pos):
                if step == j:
                    clean = out[rows, pos].float()
                    torch.testing.assert_close(clean, x, atol=0, rtol=0)
                    if d is not None:
                        out[rows, pos] = (clean + d).to(out.dtype)
                    read["hop"] = evaluate(out[rows, pos], j, h)
                if step == endpoint:
                    if d is None:
                        torch.testing.assert_close(
                            out[rows, pos].float(), original[:, step], atol=0, rtol=0
                        )
                    read["next"] = evaluate(out[rows, pos], endpoint, h + 1)

            logits = run_layers(model, ids, ends, letters, passes, change)
            pred = logits.argmax(-1).tolist()
            for i, z in enumerate(logits.tolist()):
                if start + i // 2 < 2500:
                    continue
                records.append(
                    dict(
                        table=start + i // 2,
                        query=i % 2,
                        hop=h + 1,
                        loop=site["loop"],
                        layer=site["layer"],
                        arm=arm,
                        probe=read["hop"][i],
                        probe_orig=y[i, h],
                        probe_cf=y[i ^ 1, h],
                        next=read["next"][i],
                        next_orig=y[i, h + 1],
                        next_cf=y[i ^ 1, h + 1],
                        answer=pred[i],
                        answer_orig=gold[i],
                        answer_cf=gold[i ^ 1],
                        margin=z[gold[i ^ 1]] - z[gold[i]],
                    )
                )
    return records


if __name__ == "__main__":
    a = arguments()
    lock = json.loads((OUT / "selection.json").read_text())
    assert lock["fit_code"] == sha(ROOT / "score_review_layers.py")
    assert lock["run"]["extract"] == sha(ROOT / "review_layers.py")
    fit = torch.load(a.cache / "fit.pt", map_location="cuda", weights_only=True)
    tk, model = load(a.weights)
    path = a.cache / f"edit_{a.shard}_of_{a.shards}.csv"
    with path.with_suffix(".tmp").open("w") as f:
        writer = None
        first = 2500 // GROUPS * GROUPS
        for start in range(first + a.shard * GROUPS, 3000, a.shards * GROUPS):
            records = batch(model, tk, start, a.cache, lock["sites"], fit)
            if writer is None:
                writer = csv.DictWriter(
                    f, fieldnames=list(records[0]), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerows(records)
            print(start, flush=True)
    path.with_suffix(".tmp").replace(path)
