"""Summarize the paired published-recipe corpus continuations."""

import csv
import json
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent / "results/section5_corpus_training"
ARMS = ("native", "control")


def interval(values, stat=np.median):
    indices = np.random.default_rng(82265).integers(
        len(values), size=(10000, len(values))
    )
    lo, hi = np.quantile(stat(values[indices], axis=1), (0.025, 0.975))
    return dict(estimate=float(stat(values)), lo95=float(lo), hi95=float(hi))


def save(name, records):
    with (OUT / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def check(run):
    steps, batch = run["steps"], run["batch"]
    ids = run["training_ids"]
    assert len(ids) == len(set(ids)) == steps * batch
    depth = {a: np.array(run["schedule"][a]) for a in ARMS}
    assert all(v.shape == (steps, batch) for v in depth.values())
    assert depth["native"].sum() == depth["control"].sum()
    for arm in ARMS:
        trace = run["arms"][arm]["trace"]
        assert len(trace) == steps and np.isfinite(trace).all()
        np.testing.assert_allclose(
            run["gradient"][0]["norm"][arm], trace[0][1], rtol=8e-5
        )
    for panel, before in run["before"].items():
        for arm in ARMS:
            final = run["arms"][arm]["measures"][str(steps)][panel]
            if panel == "corpus_loss":
                assert final.keys() == before.keys()
                for domain in final:
                    assert [x["row"] for x in final[domain]] == [
                        x["row"] for x in before[domain]
                    ]
                    if domain == run["domain"] and domain != "huginn":
                        assert not set(ids) & {x["row"] for x in final[domain]}
            else:
                assert [x["row"] for x in final] == [x["row"] for x in before]
    return depth


def records(runs):
    sizes, states, predictions = [], [], []
    for run in runs:
        depths = check(run)
        key = dict(model=run["model"], domain=run["domain"])
        steps = run["steps"]
        per_step_width = np.asarray(run["padded_positions"]) / run["batch"]
        native, control = [depths[a] for a in ARMS]
        grad = [g["cosine"]["native/control"] for g in run["gradient"]]
        ratio = [g["norm"]["control"] / g["norm"]["native"] for g in run["gradient"]]
        sizes.append(
            dict(
                **key,
                steps=steps,
                documents=len(run["training_ids"]),
                targets=sum(run["train_targets"]),
                parameters=run["parameters"],
                backprop=min(run["backprop"], int(native.max())),
                mean_rounds=native.mean(),
                native_depth_min=native.min(),
                native_depth_max=native.max(),
                control_depth_min=control.min(),
                control_depth_max=control.max(),
                native_loop_positions=int((native.sum(1) * per_step_width).sum()),
                control_loop_positions=int((control.sum(1) * per_step_width).sum()),
                initial_gradient_cosine_1=grad[0],
                initial_gradient_cosine_2=grad[1],
                initial_gradient_norm_ratio_1=ratio[0],
                initial_gradient_norm_ratio_2=ratio[1],
                update_cosine=run["actual_update"]["cosine"]["native/control"],
                update_native_norm=run["actual_update"]["norm"]["native"],
                update_control_norm=run["actual_update"]["norm"]["control"],
            )
        )
        for checkpoint in (12, steps):
            paired = {a: run["arms"][a]["measures"][str(checkpoint)] for a in ARMS}
            for panel in ("math_states", "same_domain_states"):
                count = len(paired["native"][panel])
                for end in sorted({16, run["horizon"]}):
                    values = {}
                    for arm, info in {"released": run["before"], **paired}.items():
                        values[arm] = np.median(
                            np.array([r["lags"] for r in info[panel][:count]])[
                                :, end - 7 : end - 3, :
                            ],
                            axis=1,
                        )
                    for lag in (1, 2, 3):
                        v = {a: x[:, lag - 1] for a, x in values.items()}
                        states.append(
                            dict(
                                **key,
                                checkpoint=checkpoint,
                                panel=panel,
                                questions=count,
                                end_round=end,
                                lag=lag,
                                released=float(np.median(v["released"])),
                                native=float(np.median(v["native"])),
                                control=float(np.median(v["control"])),
                                **interval(v["control"] - v["native"]),
                            )
                        )
            panels = {"math": {a: item["math"] for a, item in paired.items()}}
            if checkpoint == steps:
                panels.update(
                    {
                        domain: {a: paired[a]["corpus_loss"][domain] for a in ARMS}
                        for domain in paired["native"]["corpus_loss"]
                    }
                )
            for panel, arms in panels.items():
                baseline = (
                    run["before"]["math"]
                    if panel == "math"
                    else run["before"]["corpus_loss"][panel]
                )
                count = len(arms["native"])
                by_arm = {"released": baseline[:count], **arms}
                for depth in run["rounds"]:
                    field = "nll" if panel == "math" else "loss"
                    values = {
                        a: np.array([r[field][str(depth)] for r in v]).reshape(
                            count, -1
                        )
                        for a, v in by_arm.items()
                    }
                    segments = (
                        ("solution", "calculation", "final_number")
                        if panel == "math"
                        else ("targets",)
                    )
                    for j, segment in enumerate(segments):
                        v = {a: x[:, j] for a, x in values.items()}
                        predictions.append(
                            dict(
                                **key,
                                checkpoint=checkpoint,
                                panel=panel,
                                segment=segment,
                                depth=depth,
                                questions=count,
                                released=v["released"].mean(),
                                native=v["native"].mean(),
                                control=v["control"].mean(),
                                **interval(v["control"] - v["native"], np.mean),
                            )
                        )
    return sizes, states, predictions


def plot(runs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {
        "dory1.0-4b-bf16": "Dory",
        "huginn-0125": "Huginn",
        "inkling-2-mini": "Inkling fixed",
        "ouro-1.4b": "Ouro 1.4B",
        "ouro-2.6b": "Ouro 2.6B",
        "parcae-770m": "Parcae",
        "tml-d24-varloop-research": "Inkling variable",
    }
    domains = {
        "sft": "Dolly",
        "tulu": "Tülu 3",
        "wiki": "WikiText",
        "huginn": "Native pretraining",
    }
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.3), layout="constrained")
    for ax, run in zip(axes.flat, runs):
        depth = str(run["steps"])
        panels = [run["before"], *(run["arms"][a]["measures"][depth] for a in ARMS)]
        for frame, name, color in zip(
            panels,
            ("Released", "Published loop training", "Matched control"),
            ("0.5", "#20609f", "#a33e20"),
            strict=True,
        ):
            change = np.array([x["lags"] for x in frame["math_states"]])[:, :, 0]
            ax.plot(
                range(4, run["horizon"] + 1),
                np.maximum(1e-7, np.median(change, axis=0)),
                label=name,
                color=color,
                lw=1.5,
            )
        ax.set(
            title=f"{names[run['model']]} · {domains[run['domain']]}",
            yscale="log",
            ylim=(1e-5, 2),
            xlabel="Loop round",
        )
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(runs) :]:
        ax.axis("off")
    axes[0, 0].set_ylabel("Relative state change")
    axes[1, 0].set_ylabel("Relative state change")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(OUT / "state_convergence.pdf")
    fig.savefig(OUT / "state_convergence.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    runs = [json.loads(f.read_text()) for f in sorted(OUT.glob("*.json"))]
    runs = [r for r in runs if "actual_update" in r]
    for name, rows in zip(
        ("training", "dynamics", "prediction"), records(runs), strict=True
    ):
        save(name, rows)
    if len(runs) == 8:
        plot(runs)
