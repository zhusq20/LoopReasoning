"""Train a shared cross-attention block and calibrate the three-hop diagnostics.

The static memory consists of (source entity, destination entity) rows. Only the
query state recurs. No hop labels or intermediate losses are used during training.
"""

import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from bank_readout import D, fit_predict
from data import DOMAINS, ROOT, lookup
from score_loop_evidence import OUT, write_csv

NAMES = [v for domain in DOMAINS for v in domain]
N = len(NAMES)
IDS = {name: i for i, name in enumerate(NAMES)}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class LoopAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Parameter(torch.randn(N, N) * 0.02)

    def forward(self, h, keys, values):
        # Keys and values are fixed one-hot embeddings. Gathering dot products
        # and summing attention at each destination is exactly Q K^T and A V.
        scores = (h @ self.query).gather(1, keys)
        weights = scores.softmax(1)
        return torch.zeros_like(h).scatter_add(1, values, weights), weights


def onehot(ids):
    return F.one_hot(ids, N).float()


def train_model(seed):
    torch.manual_seed(seed)
    model = LoopAttention().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.08)
    for step in range(1200):
        hops = 1 + step % 3
        keys = torch.rand(96, N, device=DEVICE).argsort(1)[:, : 5 * (hops + 1)]
        values = torch.cat([keys[:, 5:], keys[:, -5:]], dim=1)
        # Independently relabel the whole table every minibatch.
        h = onehot(keys[:, 0])
        for _ in range(hops):
            h, _ = model(h, keys, values)
        loss = F.cross_entropy(h * 16, keys[:, 5 * hops])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def tables(hops):
    rows = [r for g in range(3000) for r in lookup(hops, 1000 + g, True)]
    keys, values = [], []
    for r in rows:
        edges = [
            pair.split(" -> ")
            for line in r["prompt"].splitlines()[:hops]
            for pair in line.split(", ")
        ]
        edges.extend((v, v) for v in DOMAINS[hops])
        keys.append([IDS[a] for a, b in edges])
        values.append([IDS[b] for a, b in edges])

    def tensor(v):
        return torch.tensor(v, device=DEVICE)

    return (
        rows,
        tensor(keys),
        tensor(values),
        tensor([[IDS[name] for name in r["chain"]] for r in rows]),
    )


def first_rank(scores, target):
    level = scores.gather(1, target[:, None])
    return (
        1
        + (scores > level).sum(1)
        + ((scores == level) & (torch.arange(N, device=DEVICE) < target[:, None])).sum(
            1
        )
    )


@torch.no_grad()
def evaluate(model):
    metrics = []
    for hops in (1, 2, 3):
        rows, keys, values, chain = tables(hops)
        h = onehot(chain[:, 0])
        observed = []
        for t in range(1, 11):
            h, w = model(h, keys, values)
            observed.append(h)
            selected = keys.gather(1, w.argmax(1, keepdim=True))[:, 0]
            ix = slice(5000, None)
            metrics.append(
                dict(
                    hops=hops,
                    loop=t,
                    n=1000,
                    route_hits=int((selected[ix] == chain[ix, min(t - 1, hops)]).sum()),
                    correct=int((h[ix].argmax(1) == chain[ix, -1]).sum()),
                )
            )
    write_csv(OUT / "control_scaling.csv", metrics)
    x = torch.stack([observed[t - 1] for t in D[1:]], dim=1)
    y = chain[:, 1:] % 5
    targets = F.one_hot(y, 5).float().reshape(len(rows), -1)
    tr = x[:4000].reshape(-1, N)
    te = x[5000:].reshape(-1, N)
    probe = []
    rng = np.random.default_rng(702)
    shuffle = np.arange(4000).reshape(-1, 2)[rng.permutation(2000)].ravel()
    for name, yy in (("shared", targets[:4000]), ("permuted", targets[shuffle])):
        scores = fit_predict(tr, yy.repeat_interleave(len(D) - 1, dim=0), te)
        pred = scores.reshape(1000, len(D) - 1, 3, 5).argmax(-1)
        for t, depth in enumerate(D[1:]):
            for j in range(3):
                probe.append(
                    dict(
                        training=name,
                        loop=depth,
                        hop=j + 1,
                        n=1000,
                        correct=int((pred[:, t, j] == y[5000:, j]).sum()),
                    )
                )
    write_csv(OUT / "control_probe.csv", probe)
    ranks = []
    for i, state in enumerate(observed[:3], 1):
        for index, r in enumerate(
            first_rank(state[5000:], chain[5000:, -1]).tolist(), 5000
        ):
            ranks.append(
                dict(
                    model="stepwise-control",
                    dataset="lookup",
                    id=index,
                    group="three_hop",
                    loop=i,
                    gold_rank=r,
                )
            )
    write_csv(OUT / "stepwise-control_ranks.csv", ranks)
    # Use the identical archived recipients, donors, five-option counterfactuals
    # and rank-four intervention used on the released model.
    archive = ROOT / "results/tml-d24-varloop-research/probe_bank/patch200.json"
    config = json.loads(archive.read_text())
    assert config["depth"] == 1 and config["position"] == "query_end"
    pairs = config["pairs"]
    ix = np.array([p["ix"] for p in pairs])
    donors = np.array([p["picks"]["change"] for p in pairs])
    options = torch.tensor(
        [[IDS[v] for v in rows[i]["options"]] for i in ix], device=DEVICE
    )
    cf = torch.tensor([p["cf"]["change"] for p in pairs], device=DEVICE)
    dev = x[:4000, 0].double()
    centered = dev - dev.mean(0)
    gram = centered.T @ centered
    gram.diagonal().add_(0.2 * centered.square().sum() / len(dev))
    yy = targets[:4000, :5].double()
    w = torch.linalg.solve(gram, centered.T @ (yy - yy.mean(0)))
    u, s, _ = torch.linalg.svd(w, full_matrices=False)
    u = u[:, s > 1e-5 * s[0]].float()
    assert u.shape[1] == config["rank"]
    base = x[ix, 0]

    def proj(delta):
        return (delta @ u) @ u.T

    change = proj(x[donors, 0] - base)
    orth = torch.randn_like(change)
    orth -= proj(orth)
    orth *= change.norm(dim=1, keepdim=True) / orth.norm(dim=1, keepdim=True)
    held = np.setdiff1d(np.arange(2500, 3000), ix // 2)
    train = np.column_stack((2 * held, 2 * held + 1)).ravel()
    patch = []
    for arm, h in (
        ("identity", base),
        ("change", base + change),
        ("orthogonal", base + orth),
    ):
        bridge = fit_predict(x[train, 0], targets[train, :5], h).argmax(1)
        clean = fit_predict(x[train, 0], targets[train, :5], base).argmax(1)
        switched = (clean == y[ix, 0]) & (bridge == y[donors, 0])
        for t in range(1, 6):
            if t > 1:
                h, _ = model(h, keys[ix], values[ix])
            pred = h.gather(1, options).argmax(1)
            patch.append(
                dict(
                    arm=arm,
                    loop=t,
                    n=len(ix),
                    bridge_switched=int(switched.sum()),
                    recomposed=int((pred == cf).sum()),
                    donor_final=int(
                        (
                            pred
                            == torch.tensor(
                                [p["donor_final"] for p in pairs], device=DEVICE
                            )
                        ).sum()
                    ),
                )
            )
    write_csv(OUT / "control_patch.csv", patch)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    model = train_model(1907)
    np.savetxt(
        OUT / "control_query_weights.csv",
        model.query.detach().cpu().numpy(),
        delimiter=",",
        fmt="%.9g",
    )
    evaluate(model.to(DEVICE))
