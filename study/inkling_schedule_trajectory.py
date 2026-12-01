"""Measure matched continuation checkpoints with the original full-state FP32 trajectory."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from inkling_jacobian import InklingModel
from inkling_schedule_training import MODELS, OUT, SEEDS, save
from real_loop_paths import questions


@torch.no_grad()
def states_for_prompt(model, item, prompt):
    index = int(item.split("-")[1])
    _, h, step, _ = model.setup(prompt, 100 + index + 16 * item.startswith("gsm"))
    states = [h]
    for _ in range(1, 64):
        states.append(step(states[-1]))
    return states


@torch.no_grad()
def measure(model, item, prompt):
    states = states_for_prompt(model, item, prompt)
    end = states[-1].double()
    first_distance = (states[0].double() - end).norm()
    rows = []
    for k, state in enumerate(states):
        x = state.double()
        distances = [
            (x - states[k - lag].double()).norm() for lag in range(1, min(5, k) + 1)
        ]
        values = torch.stack(
            [x.norm(), (x - end).norm() / first_distance] + distances
        ).tolist()
        rows.append(values + [None] * (7 - len(values)))
    assert all(np.isfinite(v) for row in rows for v in row if v is not None)
    return rows


@torch.no_grad()
def run(args, model=None):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    folder = OUT / args.model
    if model is None:
        model = InklingModel(
            args.model, validation_dir=folder / "validation" / args.schedule
        )
    if args.answers and not (folder / "released_answers.json").exists():
        from inkling_schedule_answers import measure_answers

        measure_answers(model.model, model.tokenizer, args.model)
    items = questions(16)
    for label in (["baseline"] if args.baseline else []) + [
        f"{args.schedule}_{seed}" for seed in args.seeds
    ]:
        dst = folder / f"trajectory_{label}.json"
        if dst.is_file():
            continue
        if not model.prepared:
            ids = model.tokenizer.encode(items[0][1], add_special_tokens=False).ids
            model.prepare(torch.tensor([ids], device="cuda"))
        if label != "baseline":
            weights = torch.load(
                args.cache / args.model / (label + ".pt"),
                map_location="cpu",
                weights_only=True,
            )
            params = dict(model.model.tm.named_parameters())
            for name, value in weights.items():
                assert (
                    params[name].shape == value.shape and value.dtype == torch.float32
                )
                params[name].copy_(value)
        data = {}
        for item, prompt, _ in items:
            subdir = "prompts" if int(item.split("-")[1]) < 8 else "replication"
            ref = OUT.parent / "loop64_distance" / subdir / f"{args.model}_{item}.csv"
            if label == "baseline" and ref.exists() and item != "arc-0":
                with ref.open() as f:
                    data[item] = [
                        [
                            float(row[col]) if row[col] else None
                            for col in (
                                "state_norm",
                                "distance_relative_to_pass_1",
                                "distance_from_previous",
                                "lag_2",
                                "lag_3",
                                "lag_4",
                                "lag_5",
                            )
                        ]
                        for row in csv.DictReader(f)
                    ]
            else:
                data[item] = measure(model, item, prompt)
            if label == "baseline" and item == "arc-0":
                with ref.open() as f:
                    archived = list(csv.DictReader(f))
                np.testing.assert_allclose(
                    [r[1] for r in data[item]],
                    [float(r["distance_relative_to_pass_1"]) for r in archived],
                    rtol=1e-11,
                    atol=1e-13,
                )
            if len(data) % 8 == 0:
                print(args.model, label, len(data), flush=True)
        save(
            dst,
            {
                "revision": model.revision,
                "columns": [
                    "state_norm",
                    "distance_to_64_over_first",
                    "lag1",
                    "lag2",
                    "lag3",
                    "lag4",
                    "lag5",
                ],
                "passes": [1, 64],
                "questions": data,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("schedule", choices=("three", "mixed"))
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    parser.add_argument(
        "--cache", type=Path, default=Path("/tmp/inkling_schedule_weights")
    )
    run(parser.parse_args())
