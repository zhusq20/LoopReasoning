"""Pair Huginn checkpoints and scale the fixed prompt representation after loop eight."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from loop_roles_engine import MODELS, PATHS, ROOT, Engine
from tokenizers import Tokenizer


def step(model, state, meta, cache, width, lengths):
    previous = state[:, :width].float()
    state, _ = model.recurrent_prepared(state, meta, cache, compute_gate=False)
    current = state[:, :width].float()
    distances = [
        (new - old).norm() / old.norm()
        for new, old in zip(current.split(lengths), previous.split(lengths))
    ]
    return state, torch.stack(distances).cpu().tolist()


@torch.inference_mode()
def measure(path, output):
    reference_path = MODELS / "huginn-0125"
    reference = Tokenizer.from_file(str(reference_path / "tokenizer.json"))
    PATHS["huginn-0125"] = path
    engine = Engine("huginn-0125")
    model = engine.model
    arc = [
        json.loads(line)
        for line in (ROOT / "data/pilot.jsonl").read_text().splitlines()
    ][:16]
    gsm = [
        json.loads(line)
        for line in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ][:16]
    prompts = [r["prompt"] for r in arc] + [r["question"] + "\nAnswer:" for r in gsm]
    sequences = [
        engine.backend.encode(p, add_special_tokens=False).ids for p in prompts
    ]
    assert sequences == [
        reference.encode(p, add_special_tokens=False).ids for p in prompts
    ]
    result = []
    for i in range(0, len(prompts), 4):
        batch = sequences[i : i + 4]
        cache, meta, state, width, offsets, lengths = engine._rlt_setup(
            batch, list(range(100 + i, 104 + i))
        )
        ends = torch.tensor(
            [offset + size - 1 for offset, size in zip(offsets, lengths)], device="cuda"
        )
        init_hash = hashlib.sha256(
            state[:, :width].contiguous().view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest()
        original_input = state[:, width:].clone()

        prefix = []
        for _ in range(8):
            state, movement = step(model, state, meta, cache, width, lengths)
            prefix.append(movement)
        assert torch.equal(original_input, state[:, width:])
        for scale in (1.0, 0.9, 1.1, 0.5, 0.0):
            branch = state.clone()
            branch[:, width:].mul_(scale)
            history = prefix.copy()
            choices = {}
            for depth in range(9, 65):
                branch, distance = step(model, branch, meta, cache, width, lengths)
                history.append(distance)
                if depth in (28, 29, 30, 31, 32, 64):
                    logits = engine._rlt_exit(branch, meta, cache, ends)
                    choices[depth] = logits.argmax(1).cpu().tolist()
            assert torch.equal(branch[:, width:], original_input * scale)
            for j, row in enumerate(np.array(history).T):
                result.append(
                    {
                        "domain": "arc" if i < 16 else "gsm8k",
                        "id": (i + j) % 16,
                        "input_scale": scale,
                        "init_batch_sha256": init_hash,
                        "ids": batch[j],
                        "step": row.tolist(),
                        "top": {d: t[j] for d, t in choices.items()},
                    }
                )
        del cache
        print(i + 4, flush=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))
    temp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.weights, args.output)
