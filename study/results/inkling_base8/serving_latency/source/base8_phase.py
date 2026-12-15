"""Figure 8. Reuse the phase and gate protocols on the fixed pretraining checkpoint."""

import argparse
import json
import hashlib
import time

import numpy as np
import torch
import inkling_phase_probe as phase
import inkling_gate_intervention as gates
from base8_training import BASE, CACHE, OUT, TRAIN
from inkling_jacobian import InklingModel
from real_loop_paths import questions

DEST = OUT.parent / "phase"
LABELS = ["released", "open1"] + [
    f"{schedule}_{seed}_{steps}"
    for schedule in ("two", "three", "four", "mixed")
    for seed in (117, 519)
    for steps in ([96] if schedule == "mixed" else [96, 192])
]


def save(dst, **kwargs):
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **kwargs)
    tmp.replace(dst)


def checkpoint(label):
    while not (OUT / (label + ".json")).is_file():
        time.sleep(10)
    log = json.loads((OUT / (label + ".json")).read_text())
    assert log["train_file_sha256"] == hashlib.sha256(TRAIN.read_bytes()).hexdigest()
    weights = phase.load(CACHE, BASE, label)
    phase.check_groups(weights)
    return weights


@torch.no_grad()
def run(mode, labels):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    DEST.mkdir(parents=True, exist_ok=True)
    engine = InklingModel(BASE, validation_dir=DEST / "validation")
    model = engine.model
    items = questions(16)
    assert len(items) == 32
    if mode == "states":
        ids = engine.tokenizer.encode(items[0][1], add_special_tokens=False).ids
        engine.prepare(torch.tensor([ids], device="cuda"))
    else:
        blocks, windows = phase.windows(
            engine.tokenizer, phase.ROOT / "data/gsm8k_test.jsonl", 8670, 32
        )
        (DEST / "test_windows.json").write_text(json.dumps(windows) + "\n")
        clean = phase.heldout(model, blocks, 12)
    ctrl = gates.install(engine, None)
    if mode == "states":
        rec = phase.GateRecorder(
            model.tm.layers[model.config.core_start : model.config.core_end]
        )
    params = dict(model.tm.named_parameters())
    for label in labels:
        dst = DEST / f"{mode}_{label}.npz"
        if dst.is_file():
            continue
        if label not in ("released", "open1"):
            phase.apply(params, checkpoint(label))
        ctrl.rule = gates.RULES["open1" if label == "open1" else "none"]
        if mode == "outputs":
            loss = phase.heldout(model, blocks, 12)
            assert np.isfinite(loss).all() and loss.shape == (12, 32)
            if label in ("released", "open1"):
                n = 3 if label == "open1" else 12
                np.testing.assert_array_equal(clean[:n], loss[:n])
            save(dst, heldout_loss=loss)
            print(mode, label, loss.mean(1).round(3).tolist(), flush=True)
        else:
            rows = []
            for qi, (item, prompt, _) in enumerate(items):
                path = DEST / "parts" / label / f"{item}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    row = phase.trajectory(engine, rec, item, prompt, 64)
                    assert (
                        np.isfinite(row["distance"]).all()
                        and np.isfinite(row["gates"][1:]).all()
                    )
                    if label == "open1":
                        base = np.load(DEST / "parts/released" / path.name)
                        np.testing.assert_array_equal(
                            row["distance"][:3, :3], base["distance"][:3, :3]
                        )
                        msg = row["gates"][..., 1, 0]
                        np.testing.assert_array_equal(msg[3::3], msg[2:63:3])
                    save(path, **row)
                with np.load(path) as z:
                    rows.append(dict(z))
                if qi % 4 == 0:
                    print(mode, label, qi, item, flush=True)
            save(
                dst,
                items=np.array([k for k, _, _ in items]),
                **{k: np.stack([row[k] for row in rows]) for k in rows[0]},
            )
            print(mode, label, "saved", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("outputs", "states"))
    p.add_argument("--labels", choices=LABELS, nargs="+", default=LABELS)
    a = p.parse_args()
    run(a.mode, [k for k in LABELS if k in a.labels])
