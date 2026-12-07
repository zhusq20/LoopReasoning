"""Compute a full-dimensional mean at every loop within each original natural answer."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from latent_positions import COUNT, DEPTH, DEST, load, native_steps, save_npz


@torch.inference_mode()
def extract(name, weights, source, out, states_dir=None):
    model, tokenizer = load(name, weights)
    if states_dir is not None:
        states_dir = states_dir / name
        states_dir.mkdir(parents=True, exist_ok=True)
    qids, counts, means = [], [], []
    token_steps, path_lengths = [], []
    top_matches = top_total = vector_checks = 0
    bos = int(name.startswith(("parcae", "huginn")))
    for folder in sorted((source / name).glob("batch_*")):
        answers = [json.loads(s) for s in (folder / "responses.jsonl").read_text().splitlines()]
        rows = [{"ids": a["ids"][:-1]} for a in answers]
        lengths = [len(a["pieces"]) for a in answers]
        with np.load(folder / "replay.npz") as saved:
            generated = np.flatnonzero(saved["pos"] >= 0)
            ids, pos = saved["qid"][generated], saved["pos"][generated]
            expected = np.concatenate([np.arange(n) for n in lengths])
            np.testing.assert_array_equal(ids, np.repeat([a["id"] for a in answers], lengths))
            np.testing.assert_array_equal(pos, expected)
            read = []
            offset = 0
            for a, r, n in zip(answers, rows, lengths, strict=True):
                start = offset + bos + a["prompt_len"] - 1
                read.extend(range(start, start + n))
                offset += bos + len(r["ids"])
            ix = torch.tensor(read, device="cuda")
            tops = torch.as_tensor(saved["top"][generated], device="cuda")
            keep = saved["keep"]
            kept_generated = saved["pos"][keep] >= 0
            subset = torch.as_tensor(
                np.searchsorted(generated, keep[kept_generated]), device="cuda"
            )
            states = np.load(folder / "states.npy", mmap_mode="r")[kept_generated]
            # Floats in this checkpoint are stored as their BF16 bits in signed int16 arrays.
            old = torch.as_tensor(states, device="cuda")
            steps = saved["step"][generated]
            absolute = saved["absolute"][generated]
            chunks = np.cumsum(lengths)[:-1]
            token_steps.extend(x.mean(0, dtype=np.float64) for x in np.split(steps, chunks))
            path_lengths.extend(x.mean(0, dtype=np.float64) for x in np.split(absolute, chunks))
        by_loop = []
        raw = None
        for d, (z, h) in enumerate(native_steps(name, model, rows, 32, tokenizer, True)):
            assert h.shape[0] == offset
            h = h[ix]
            if states_dir is not None:
                if d == 0:
                    temp = states_dir / (folder.name + ".tmp")
                    raw = np.lib.format.open_memmap(
                        temp, mode="w+", dtype=np.float32, shape=(32, *h.shape)
                    )
                raw[d] = h.float().cpu().numpy()
            assert torch.equal(h[subset].to(torch.bfloat16).view(torch.int16), old[:, d, :]), (
                name,
                folder,
                d + 1,
            )
            vector_checks += len(subset)
            predicted = z.argmax(dim=-1)[ix]
            top_matches += int((predicted == tops[:, d]).sum())
            top_total += len(ix)
            by_loop.append(
                torch.stack([chunk.mean(0, dtype=torch.float64) for chunk in h.split(lengths)])
                .cpu()
                .numpy()
            )
        assert len(by_loop) == 32
        if raw is not None:
            assert top_matches == top_total
            raw.flush()
            del raw
            temp.replace(states_dir / (folder.name + ".npy"))
        means.append(np.stack(by_loop, axis=1))
        qids.extend(a["id"] for a in answers)
        counts.extend(lengths)
        print(name, folder.name, sum(lengths), flush=True)
    assert len(set(qids)) == len(qids) == COUNT
    assert top_matches == top_total == 32 * sum(counts), (name, top_matches, top_total)
    out.mkdir(exist_ok=True, parents=True)
    save_npz(
        out / (name + ".npz"),
        {
            "qid": qids,
            "tokens": counts,
            "mean": np.concatenate(means),
            "token_step": token_steps,
            "token_absolute": path_lengths,
            "checked_vectors": vector_checks,
            "checked_predictions": top_total,
            "matching_predictions": top_matches,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=DEPTH)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--source", type=Path, default=DEST)
    parser.add_argument("--out", type=Path, default=DEST / "mean_trajectories" / "requests")
    parser.add_argument(
        "--states-dir",
        type=Path,
        help="Also save every generated position's 32 states for movement PCA.",
    )
    a = parser.parse_args()
    extract(a.model, a.weights, a.source, a.out, a.states_dir)
