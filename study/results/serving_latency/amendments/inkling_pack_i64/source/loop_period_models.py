"""Full 64x64 state distances for each looped model on the 32 prompts of the Inkling phase probe.

The prompts (16 ARC, 16 GSM8K) stop at "Answer:"; the text stays fixed and the
recurrent block runs 64 passes. Model loading, initial states and seeds follow
measure_loop128_distance.py, so the first 8+8 prompts reproduce the archived
64-pass trajectories in results/loop64_distance/prompts.
"""

import argparse
import csv

import numpy as np
import torch

from check_jacobian_families import DenseModel
from loop_roles_engine import DEPTHS
from measure_loop128_distance import HuginnOuro
from real_loop_paths import questions
from verify_loop_jacobian import ROOT

OUT = ROOT / "results/loop_period_models"
ARCHIVE = ROOT / "results/loop64_distance/prompts"


@torch.no_grad()
def run(name, passes=64):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    inkling = name.startswith(("inkling", "tml"))
    if inkling:
        from inkling_jacobian import InklingModel

        model = InklingModel(name, validation_dir=OUT / "validation")
    elif name.startswith(("dory", "parcae")):
        model = DenseModel(name)
    else:
        model = HuginnOuro(name)
    items = questions(16)
    dst = OUT / f"{name}.npz"
    if dst.exists():
        return
    D_all, N_all, worst = [], [], 0.0
    for item, prompt, _ in items:
        seed = 100 + int(item.split("-")[1]) + 16 * item.startswith("gsm")
        _, h, step, _ = model.setup(prompt, seed)
        h = h if inkling else step(h)
        states = [h]
        for _ in range(1, passes):
            states.append(step(states[-1]))
        S = torch.stack([s.double().flatten() for s in states])
        D = torch.stack([(S - S[i]).norm(dim=1) for i in range(passes)]).cpu().numpy()
        N = S.norm(dim=1).cpu().numpy()
        del S, states
        ref = ARCHIVE / f"{name}_{item}.csv"
        if ref.exists():
            rows = list(csv.DictReader(ref.open()))
            norm = np.array([float(r["state_norm"]) for r in rows])
            prev = np.array([float(r["distance_from_previous"]) for r in rows[1:]])
            worst = max(worst, np.abs(N / norm - 1).max(), np.abs(np.diagonal(D, -1) / prev - 1).max())
        D_all.append(D)
        N_all.append(N)
        print(name, item, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        items=np.array([i for i, _, _ in items]),
        distance=np.stack(D_all),
        state_norm=np.stack(N_all),
        archive_max_relative_difference=np.array(worst),
    )
    tmp.replace(dst)
    print(name, "saved; archive check", worst, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=DEPTHS)
    run(parser.parse_args().model)
