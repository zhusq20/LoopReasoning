"""Compare released and continued Inkling models across all passes, relative to passes 1 and 64."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from inkling_round40_curve import OUT, PASSES, SEEDS

MODELS = {"fixed": "inkling-2-mini", "variable": "tml-d24-varloop-research"}
FIGURES = OUT / "endpoint_figures"

LABELS = ["baseline"] + [
    f"{arm}_{seed}" for seed in SEEDS for arm in ("three", "mixed")
]


def archived(model_name, label):
    return json.loads((OUT / model_name / f"trajectory_{label}.json").read_text())


def measure(model_name, part, weights_dir, work):
    import torch
    from inkling_jacobian import InklingModel
    from inkling_schedule_trajectory import states_for_prompt
    from real_loop_paths import questions

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    work.mkdir(parents=True, exist_ok=True)
    items = questions(16)
    with torch.no_grad():
        model = InklingModel(model_name, validation_dir=work / f"validation_{part}")
        ids = model.tokenizer.encode(items[0][1], add_special_tokens=False).ids
        model.prepare(torch.tensor([ids], device="cuda"))
        params = dict(model.model.tm.named_parameters())
        for label in LABELS:
            archive = archived(model_name, label)
            assert model.revision == archive["revision"]
            if label != "baseline":
                checkpoint = torch.load(
                    weights_dir / model_name / (label + ".pt"),
                    map_location="cpu",
                    weights_only=True,
                )
                for name, value in checkpoint.items():
                    params[name].copy_(value)
            cols = archive["columns"]
            data = {}
            for item, prompt, _ in items[part::2]:
                states = states_for_prompt(model, item, prompt)
                first, end = states[0].double(), states[-1].double()
                scale = (first - end).norm()
                stats = (
                    torch.stack(
                        [
                            torch.stack(
                                [(s.double() - first).norm(), (s.double() - end).norm()]
                            )
                            / scale
                            for s in states
                        ]
                    )
                    .cpu()
                    .numpy()
                )
                ref = archive["questions"][item]
                np.testing.assert_allclose(
                    stats[:, 1],
                    [r[cols.index("distance_to_64_over_first")] for r in ref],
                    rtol=1e-10,
                    atol=1e-12,
                )
                for lag in range(1, 6):
                    np.testing.assert_allclose(
                        stats[lag, 0],
                        ref[lag][cols.index(f"lag{lag}")] / float(scale),
                        rtol=1e-10,
                        atol=1e-12,
                    )
                np.testing.assert_array_equal(stats[[0, -1]], [[0.0, 1.0], [1.0, 0.0]])
                data[item] = stats[:, 0]
                if len(data) % 8 == 0:
                    print(label, part, len(data), "/ 16", flush=True)
            np.savez(work / f"first_{label}_{part}.npz", **data)


def collect(model_name, reference, work, question_arrays=None):
    curves = {}
    for label in LABELS:
        archive = archived(model_name, label)
        ids = sorted(archive["questions"])
        assert len(ids) == 32
        if reference == 64:
            ix = archive["columns"].index("distance_to_64_over_first")
            values = [[row[ix] for row in archive["questions"][key]] for key in ids]
        else:
            data = {}
            for part in (0, 1):
                with np.load(work / f"first_{label}_{part}.npz") as shard:
                    assert not set(data).intersection(shard.files)
                    data.update({k: shard[k] for k in shard.files})
            assert set(data) == set(ids)
            values = [data[k] for k in ids]
        a = np.asarray(values)
        assert a.shape == (32, PASSES) and np.isfinite(a).all()
        endpoints = [1.0, 0.0] if reference == 64 else [0.0, 1.0]
        np.testing.assert_array_equal(a[:, [0, -1]], np.tile(endpoints, (32, 1)))
        if question_arrays is not None:
            np.testing.assert_array_equal(question_arrays.setdefault("question_ids", ids), ids)
            question_arrays[f"{model_name}/{label}"] = 100 * a
        curves[label] = 100 * np.median(a, axis=0)
    for arm in ("three", "mixed"):
        curves[arm] = np.mean([curves[f"{arm}_{s}"] for s in SEEDS], axis=0)
    return curves


def export(reference, work):
    FIGURES.mkdir(exist_ok=True)
    columns = {}
    question_arrays = {} if reference == 1 else None
    for origin, model_name in MODELS.items():
        folder = work / origin if work is not None else None
        curves = collect(model_name, reference, folder, question_arrays)
        for condition, values in curves.items():
            columns[f"{origin}_{condition}"] = values
    with (FIGURES / f"reference_{reference}.csv").open("w", newline="") as output:
        w = csv.writer(output)
        w.writerow(["pass", *columns])
        w.writerows([[i + 1, *[v[i] for v in columns.values()]] for i in range(PASSES)])
    if question_arrays is not None:
        np.savez_compressed(FIGURES / "questions_ref1.npz", **question_arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    replay = sub.add_parser("measure")
    replay.add_argument("origin", choices=MODELS)
    replay.add_argument("--part", type=int, choices=(0, 1), required=True)
    replay.add_argument(
        "--weights", type=Path, default=Path("/tmp/inkling_schedule_weights")
    )
    replay.add_argument("--work", type=Path, required=True)
    render = sub.add_parser("export")
    render.add_argument("reference", type=int, choices=(1, 64))
    render.add_argument("--work", type=Path)
    args = p.parse_args()
    if args.action == "measure":
        measure(MODELS[args.origin], args.part, args.weights, args.work / args.origin)
    else:
        if args.reference == 1 and args.work is None:
            p.error("export 1 requires the measurements from --work")
        export(args.reference, args.work)
