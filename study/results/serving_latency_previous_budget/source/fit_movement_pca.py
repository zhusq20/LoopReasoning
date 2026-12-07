"""Fit per-model movement PCA to every generated position, with equal question weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from latent_positions import COUNT, DEPTH, DEST, save_npz
from scipy.linalg import eigh

RESULT = DEST / "mean_trajectories" / "movement_pca"
ROUNDS = 32


def answers(model, raw_dir, source):
    for folder in sorted((source / model).glob("batch_*")):
        raw = np.load(raw_dir / model / (folder.name + ".npy"), mmap_mode="c")
        records = [
            json.loads(line) for line in (folder / "responses.jsonl").read_text().splitlines()
        ]
        offset = 0
        for record in records:
            size = len(record["ids"]) - record["prompt_len"]
            assert size == len(record["pieces"]) and size > 0
            yield record["id"], raw[:, offset : offset + size]
            offset += size
        assert raw.shape[:2] == (ROUNDS, offset)


def movement(states, device):
    # Subtraction before division is algebraically equivalent and keeps small movements accurate.
    block = torch.as_tensor(states, device=device, dtype=torch.float64).contiguous()
    initial_lengths = torch.linalg.vector_norm(block[0], dim=1).clamp_min(1e-12)
    block.sub_(block.mean(dim=0)).div_(initial_lengths[None, :, None])
    return block


def fit(model, raw_dir, source, out, device):
    with np.load(source / "mean_trajectories" / "requests" / (model + ".npz")) as archived:
        qids, counts, reference = archived["qid"], archived["tokens"], archived["mean"]
    width = reference.shape[-1]
    assert reference.shape == (COUNT, ROUNDS, width)
    covariance = torch.zeros((width, width), dtype=torch.float64, device=device)
    for (qid, states), old_qid, count, old_mean in zip(
        answers(model, raw_dir, source), qids, counts, reference, strict=True
    ):
        assert qid == old_qid and states.shape == (ROUNDS, count, width)
        np.testing.assert_allclose(
            states.mean(axis=1, dtype=np.float64), old_mean, atol=1e-11, rtol=1e-10
        )
        block = movement(states, device).reshape(-1, width)
        covariance.addmm_(block.T, block, alpha=1.0 / (COUNT * count * ROUNDS))
    matrix = covariance.cpu().numpy()
    values, vectors = eigh(matrix, subset_by_index=(width - 2, width - 1), check_finite=False)
    fractions = values[::-1] / np.trace(matrix)
    axes = vectors[:, ::-1].copy()
    np.testing.assert_allclose(matrix @ axes, axes * values[::-1], atol=1e-11, rtol=1e-8)
    projection = torch.as_tensor(axes, device=device)
    coordinates = []
    for _, states in answers(model, raw_dir, source):
        xy = (movement(states, device) @ projection).cpu().numpy()
        coordinates.append(xy.transpose(1, 0, 2))
    mean = np.stack([xy.mean(axis=0) for xy in coordinates]).mean(axis=0)
    # Fix the arbitrary PCA signs once for endpoints, intermediate rounds and the mean.
    direction = np.array([mean[-1, 0] - mean[0, 0], mean[np.abs(mean[:, 1]).argmax(), 1]])
    sign = np.where(direction < 0, -1.0, 1.0)
    xy = np.concatenate(coordinates) * sign
    mean *= sign
    np.testing.assert_allclose(xy.mean(axis=1), 0, atol=2e-12)
    weights = np.repeat(1.0 / (COUNT * counts * ROUNDS), counts)
    projected_variance = np.einsum("nrd,nre,n->de", xy, xy, weights)
    np.testing.assert_allclose(projected_variance, np.diag(values[::-1]), atol=1e-12, rtol=1e-9)
    out.mkdir(parents=True, exist_ok=True)
    save_npz(
        out / (model + ".npz"),
        {
            "qid": qids,
            "tokens": counts,
            "xy": xy.astype(np.float32),
            "mean": mean,
            "axes": axes * sign,
            "variance_fraction": fractions,
        },
    )
    print(model, int(counts.sum()), fractions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=DEPTH)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=DEST)
    parser.add_argument("--out", type=Path, default=RESULT / "coordinates")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    fit(args.model, args.raw_dir, args.source, args.out, args.device)
