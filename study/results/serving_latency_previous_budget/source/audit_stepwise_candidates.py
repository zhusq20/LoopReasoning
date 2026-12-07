"""Calibrate the saved stepwise control against legal endpoints and archived Inkling choices."""

import json

import numpy as np
import pandas as pd
import torch

from data import ROOT
from stepwise_control import (
    DEVICE,
    IDS,
    N,
    OUT,
    LoopAttention,
    first_rank,
    onehot,
    tables,
)


@torch.inference_mode()
def predict(model, keys, values, starts, depth):
    state = onehot(starts)
    trajectory = []
    for _ in range(depth):
        state, _ = model(state, keys, values)
        trajectory.append(state)
    return torch.stack(trajectory, dim=1)


def true_option_ranks(scores, gold):
    """Order tied scores by the displayed option order in both models."""
    order = np.argsort(-scores, axis=-1, kind="stable")
    return np.take_along_axis(
        np.argsort(order, axis=-1) + 1, gold[:, None, None], axis=-1
    )[:, :, 0]


def calibrate_control(model):
    rows, keys, values, chains = tables(3)
    test = slice(5000, None)
    states = predict(model, keys[test], values[test], chains[test, 0], 5)
    options = torch.tensor(
        [[IDS[v] for v in r["options"]] for r in rows[test]], device=DEVICE
    )
    gold = chains[test, -1]
    ranks = (
        torch.stack([first_rank(states[:, 0], o) for o in options.T], dim=1)
        .cpu()
        .numpy()
    )
    actual = first_rank(states[:, 0], gold).cpu().numpy()
    archived = (
        pd.read_csv(OUT / "stepwise-control_ranks.csv")
        .query("loop == 1")
        .sort_values("id")
    )
    np.testing.assert_array_equal(actual, archived.gold_rank)
    assert (actual > 1).all() and (states[:, 2].argmax(1) == gold).all()
    rng = np.random.default_rng(1907)
    # Both queries for a given table stay together.
    boot = rng.integers(500, size=(10000, 500))
    output = []
    for k in (1, 5, 10, 20):
        baseline = (ranks <= k).mean(axis=1)
        difference = (actual <= k) - baseline
        samples = difference.reshape(500, 2).mean(axis=1)[boot].mean(axis=1)
        lo, hi = np.quantile(samples, [0.025, 0.975])
        output.append(
            dict(
                k=k,
                n=len(actual),
                gold_hits=int((actual <= k).sum()),
                uniform_endpoint=baseline.mean(),
                difference=difference.mean(),
                low=lo,
                high=hi,
            )
        )
    pd.DataFrame(output).to_csv(OUT / "control_endpoint_baseline.csv", index=False)

    # On these 200 distinct held-out tables both models have scores for the same displayed answers.
    pairs = json.loads(
        (ROOT / "results/tml-d24-varloop-research/probe_bank/patch200.json").read_text()
    )["pairs"]
    ix = np.array([p["ix"] for p in pairs])
    assert len(np.unique(ix // 2)) == len(ix) == 200
    gold_index = np.array([p["gold"] for p in pairs])
    assert [rows[i]["gold"] for i in ix] == gold_index.tolist()
    depths = [1, 2, 3, 5]
    chosen = torch.as_tensor(ix - 5000, device=DEVICE)
    control = states[chosen][:, [t - 1 for t in depths]].gather(
        2, options[chosen, None].expand(-1, len(depths), -1)
    )
    published = np.array(
        [
            [p["arms"]["identity"][str(t)]["option_logits"] for t in depths]
            for p in pairs
        ]
    )
    output = []
    for name, scores in [
        ("stepwise-control", control.cpu().numpy()),
        ("tml-d24-varloop-research", published),
    ]:
        ranks = true_option_ranks(scores, gold_index)
        for j, t in enumerate(depths):
            gains = (ranks[:, 0] != 1) & (ranks[:, j] == 1)
            for k in (1, 2, 3, 5):
                output.append(
                    dict(
                        model=name,
                        depth=t,
                        k=k,
                        n=len(ix),
                        oracle_hits=int((ranks[:, j] <= k).sum()),
                        gains=int(gains.sum()),
                        early_hits_on_gains=int(((ranks[:, 0] <= k) & gains).sum()),
                    )
                )
    pd.DataFrame(output).to_csv(OUT / "paired_three_hop_candidates.csv", index=False)


def compare_depths(model):
    archived = pd.concat(
        [
            pd.read_csv(f)
            for f in sorted(
                (ROOT / "results/paired_multihop").glob("lookup_dots_*_of_2.csv")
            )
        ]
    )
    direct = archived.query("dots==0 and hop<=3")
    assert len(direct) == 90 * 5 and not direct.duplicated(["id", "loop"]).any()
    questions = {
        r["id"]: r
        for r in map(
            json.loads, (ROOT / "data/fictional1000.jsonl").read_text().splitlines()
        )
    }
    result = []
    for hop, part in direct.groupby("hop"):
        by_id = part.pivot(index="id", columns="loop", values="option_pred")
        assert by_id.shape == (30, 5)
        keys, values, starts, choices, gold = [], [], [], [], []
        for i in by_id.index:
            q = questions[i]
            lines = q["prompt"].splitlines()
            edges = [
                edge.split(" -> ")
                for line in lines[:hop]
                for edge in line.split(": ", 1)[1].split(", ")
            ]
            names = sorted(set(v for edge in edges for v in edge))
            ids = dict(
                zip(
                    names,
                    np.random.default_rng(37501 + int(i)).permutation(N)[: len(names)],
                )
            )
            start = lines[hop].removesuffix("?").split()[-1]
            assert start == q["chain"][0] and q["options"][q["gold"]] == q["chain"][-1]
            edges.extend(
                (v, v) for v in q["options"]
            )  # Terminal self-loops of the trained control.
            keys.append([ids[a] for a, b in edges])
            values.append([ids[b] for a, b in edges])
            starts.append(ids[start])
            choices.append([ids[v] for v in q["options"]])
            gold.append(q["gold"])
        assert np.array_equal(
            gold, part.drop_duplicates("id").set_index("id").loc[by_id.index, "gold"]
        )

        def tensor(x):
            return torch.tensor(x, device=DEVICE)

        states = predict(model, tensor(keys), tensor(values), tensor(starts), 5)
        pred = (
            states.gather(2, tensor(choices)[:, None].expand(-1, 5, -1))
            .argmax(2)
            .cpu()
            .numpy()
        )
        for name, p in [
            ("stepwise-control", pred),
            ("tml-d24-varloop-research", by_id.to_numpy()),
        ]:
            for t, hits in enumerate((p == np.array(gold)[:, None]).sum(axis=0), 1):
                result.append(
                    dict(model=name, hop=hop, loop=t, n=30, correct=int(hits))
                )
    pd.DataFrame(result).to_csv(OUT / "paired_hop_depth.csv", index=False)


if __name__ == "__main__":
    model = LoopAttention().to(DEVICE).eval()
    with torch.no_grad():
        model.query.copy_(
            torch.as_tensor(
                np.loadtxt(OUT / "control_query_weights.csv", delimiter=","),
                device=DEVICE,
            )
        )
    calibrate_control(model)
    compare_depths(model)
