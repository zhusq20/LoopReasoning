"""Transfer a fixed evidence-paragraph readout across eight depth-matched blocks."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from score_early_late import ROOT, interval

MODELS = ("middle", "d112")
DATASETS = ("2Wiki", "MuSiQue")
OFFSETS = (2, 6, 10)  # Second layer within each successive group of four.
DEPTHS = 8 + 12 * np.arange(8)[:, None] + np.array(OFFSETS)
OUT = ROOT / "summary" / "layer_roles"


def questions(split):
    with (ROOT / "inputs" / f"{split}.jsonl").open() as stream:
        return [r for r in map(json.loads, stream) if r["dataset"] in DATASETS]


def states(model, split, rows, variant="normal"):
    folder = (
        ROOT / split / model / ("trace" if variant == "normal" else f"trace_{variant}")
    )
    indices = DEPTHS.ravel() - 1

    def load(row):
        return np.load(folder / (row["id"] + ".npy"))[indices]

    with ThreadPoolExecutor(12) as pool:
        data = np.stack(list(pool.map(load, rows)))
    x = torch.from_numpy(data).to("cuda", dtype=torch.float32)
    if not torch.isfinite(x).all() or (x.norm(dim=-1) == 0).any():
        raise ValueError(f"Non-finite or empty hidden state in {folder}")
    # Each test state supplies only its own RMS, including when changing rounds.
    return F.normalize(x, dim=-1) * x.shape[-1] ** 0.5


def evidence(rows):
    return torch.tensor([r["evidence"] for r in rows], device="cuda", dtype=torch.long)


def fit(x, labels, validation, validation_labels):
    """Select ridge strength on validation questions separately for the two facts."""
    mean = x.mean(0)
    x = x - mean
    y = F.one_hot(labels, 4).flatten(1).to(x.dtype)
    bias = y.mean(0)
    gram = x.T @ x / len(x)
    rhs = x.T @ (y - bias) / len(x)
    weights, losses = [], []
    penalties = (0.01, 0.1, 1.0, 10.0)
    for penalty in penalties:
        system = gram.clone()
        system.diagonal().add_(penalty)
        w = torch.cholesky_solve(rhs, torch.linalg.cholesky(system))
        prediction = ((validation - mean) @ w + bias).reshape(-1, 2, 4)
        target = F.one_hot(validation_labels, 4)
        losses.append((prediction - target).square().mean((0, 2)))
        weights.append(w.reshape(-1, 2, 4))
    best = torch.stack(losses).argmin(0).tolist()
    w = torch.stack([weights[index][:, fact] for fact, index in enumerate(best)], 1)
    w = w.flatten(1)
    return w, bias - mean @ w, [penalties[i] for i in best]


def write(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize_layer_groups(eval_rows):
    """Pair the existing per-layer probe decisions within each held-out question."""
    result = []
    for model in MODELS:
        folder = ROOT / "probes" / model
        with (
            np.load(folder / "answer_trained_normal.npz") as a,
            np.load(folder / "intermediate_trained_normal.npz") as b,
        ):
            matched_ids = set(a["ids"]) & set(b["ids"])
        for target in ("evidence1", "evidence2", "intermediate", "answer"):
            with np.load(folder / f"{target}_trained_normal.npz") as probe:
                by_id = {uid: i for i, uid in enumerate(probe["ids"])}
                correct = probe["scores"].argmax(-1) == probe["labels"]
            for ds in DATASETS:
                rows = [
                    r
                    for r in eval_rows
                    if r["dataset"] == ds
                    and (target.startswith("evidence") or r["id"] in matched_ids)
                ]
                cols = [by_id[r["id"]] for r in rows]
                groups = [r["group"] for r in rows]
                bands = correct[8:104, cols].reshape(8, 3, 4, len(cols)).mean(2)
                for label, values in (
                    ("first", bands[0]),
                    ("last", bands[-1]),
                    ("mean_of_eight", bands.mean(0)),
                ):
                    early, center, late = values
                    for contrast, diff in (
                        ("exit_minus_entry", late - early),
                        ("center_minus_edges", center - (early + late) / 2),
                    ):
                        result.append(
                            dict(
                                model=model,
                                dataset=ds,
                                target=target,
                                block=label,
                                entry=early.mean(),
                                center=center.mean(),
                                exit=late.mean(),
                                contrast=contrast,
                                **interval(diff, groups),
                            )
                        )
    write("layer_groups.csv", result)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    OUT.mkdir(exist_ok=True)
    rows = {s: questions(s) for s in ("train", "validation", "eval")}
    labels = {s: evidence(q) for s, q in rows.items()}
    masks = {
        ds: np.array([r["dataset"] == ds for r in rows["eval"]]) for ds in DATASETS
    }
    groups = np.array([r["group"] for r in rows["eval"]])
    scores, effects = [], []
    costs = {}
    for model in MODELS:
        print("Loading saved states:", model, flush=True)
        train, val = [states(model, s, rows[s]) for s in ("train", "validation")]
        learned = [
            fit(train[:, i], labels["train"], val[:, i], labels["validation"])
            for i in range(DEPTHS.size)
        ]
        del train, val
        for condition in ("normal", "reverse", "no_question"):
            test = states(model, "eval", rows["eval"], condition)
            gold = 3 - labels["eval"] if condition == "reverse" else labels["eval"]
            for j, offset in enumerate(OFFSETS):
                target = test[:, j :: len(OFFSETS)]
                at_final = {}
                for source in range(8):
                    w, b, penalties = learned[source * len(OFFSETS) + j]
                    correct = (
                        (
                            (target @ w + b).reshape(len(test), 8, 2, 4).argmax(-1)
                            == gold[:, None, :]
                        )
                        .cpu()
                        .numpy()
                    )
                    for ds, mask in masks.items():
                        totals = correct[mask].sum(0)
                        for dest, counts in enumerate(totals):
                            for k, count in enumerate(counts):
                                scores.append(
                                    dict(
                                        model=model,
                                        dataset=ds,
                                        condition=condition,
                                        evidence=k + 1,
                                        offset=offset,
                                        source=source + 1,
                                        dest=dest + 1,
                                        source_depth=DEPTHS[source, j],
                                        dest_depth=DEPTHS[dest, j],
                                        penalty=penalties[k],
                                        correct=count,
                                        n=int(mask.sum()),
                                    )
                                )
                    if condition == "normal" and source in (0, 7):
                        at_final[source] = correct[:, -1, 0].astype(float)
                if condition == "normal":
                    costs[model, offset] = at_final[7] - at_final[0]
            del test
        print("Scored:", model, flush=True)
    for ds, mask in masks.items():
        for offset in OFFSETS:
            paired = {m: costs[m, offset] for m in MODELS}
            paired["middle_minus_d112"] = paired["middle"] - paired["d112"]
            for m, cost in paired.items():
                effects.append(
                    dict(
                        dataset=ds,
                        model=m,
                        offset=offset,
                        **interval(cost[mask], groups[mask]),
                    )
                )
    summarize_layer_groups(rows["eval"])
    write("transfer.csv", scores)
    write("round8_refit_minus_transfer.csv", effects)


if __name__ == "__main__":
    main()
