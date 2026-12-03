"""Paired statistics for seven model-specific exit-round continuation experiments."""

import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results/section5_released_training"
LABELS = {
    "ouro-1.4b": "Ouro 1.4B",
    "ouro-2.6b": "Ouro 2.6B",
    "huginn-0125": "Huginn",
    "parcae-770m": "Parcae",
    "dory1.0-4b-bf16": "Dory",
    "inkling-2-mini": "Inkling fixed",
    "tml-d24-varloop-research": "Inkling variable",
}
ARMS = ("before", "shallow", "reference", "deep", "mixed")


def save(name, rows):
    with (OUT / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def paired(values, stat=np.mean):
    draws = np.random.default_rng(26498).integers(
        len(values), size=(10000, len(values))
    )
    lo, hi = np.quantile(stat(values[draws], axis=1), (0.025, 0.975))
    return dict(
        n=len(values), estimate=float(stat(values)), lo95=float(lo), hi95=float(hi)
    )


def gradient_stats(name, runs):
    grads = [b["geometry"] for run in runs for b in run["gradients"]]
    for a, b in (
        ("shallow", "deep"),
        ("reference", "mixed"),
        ("shallow", "mixed"),
        ("deep", "mixed"),
    ):
        key = f"{a}/{b}"
        norm_ratio = np.array([g["norm"][b] / g["norm"][a] for g in grads])
        cosine = np.array([g["cosine"][key] for g in grads])
        updates = [r["actual_update"] for r in runs]
        yield dict(
            model=name,
            arm_a=a,
            arm_b=b,
            shallow_round=runs[0]["depths"][0],
            reference_round=runs[0]["depths"][1],
            deep_round=runs[0]["depths"][2],
            parameters=sum(runs[0]["parameter_sizes"].values()),
            **{f"cosine_{k}": v for k, v in paired(cosine, np.median).items()},
            **{f"norm_ratio_{k}": v for k, v in paired(norm_ratio, np.median).items()},
            negative_cosines=int(np.sum(cosine < 0)),
            update_cosine_repeat0=updates[0]["cosine"][key],
            update_cosine_repeat1=updates[1]["cosine"][key],
            update_norm_a_repeat0=updates[0]["norm"][a],
            update_norm_a_repeat1=updates[1]["norm"][a],
            update_norm_b_repeat0=updates[0]["norm"][b],
            update_norm_b_repeat1=updates[1]["norm"][b],
        )


def scores(runs, arm, key):
    return [
        r["before"][key] if arm == "before" else r["training"][arm]["after"][key]
        for r in runs
    ]


def role_stats(name, runs):
    low, middle, high = runs[0]["depths"]
    segments = ("full_solution", "intermediate_numbers", "final_number")
    readings = {
        a: {
            d: np.array(
                [[q["nll"][str(d)] for q in loss] for loss in scores(runs, a, "loss")]
            )
            for d in runs[0]["evaluation_depths"]
        }
        for a in ARMS
    }
    for arm, by_depth in readings.items():
        for d, matrix in by_depth.items():
            for j, segment in enumerate(segments):
                yield dict(
                    model=name,
                    arm=arm,
                    reference="",
                    measure="nll",
                    segment=segment,
                    from_round=d,
                    to_round=d,
                    repeat0=matrix[0, :, j].mean(),
                    repeat1=matrix[1, :, j].mean(),
                    **paired(matrix[:, :, j].mean(0)),
                )
    for start, end in ((low, middle), (middle, high)):
        gains = {a: dr[start] - dr[end] for a, dr in readings.items()}
        for arm, reference in [(a, "") for a in ARMS] + [("mixed", "reference")]:
            values = gains[arm] - gains[reference] if reference else gains[arm]
            for segment, series in (
                *zip(segments, values.transpose(2, 0, 1)),
                ("final_minus_intermediate", values[:, :, 2] - values[:, :, 1]),
            ):
                yield dict(
                    model=name,
                    arm=arm,
                    reference=reference,
                    measure="gain",
                    segment=segment,
                    from_round=start,
                    to_round=end,
                    repeat0=series[0].mean(),
                    repeat1=series[1].mean(),
                    **paired(series.mean(0)),
                )


def convergence_stats(name, runs):
    def measures(questions):
        return [[*q["tail_lag"], q["net_from_reference"]] for q in questions]

    profiles = {
        a: np.array([measures(s) for s in scores(runs, a, "dynamics")]) for a in ARMS
    }
    for i, key in enumerate(
        ("adjacent_tail", "lag2_tail", "lag3_tail", "net_from_reference")
    ):
        for arm, other in [(a, "") for a in ARMS] + [
            ("mixed", "reference"),
            ("mixed", "before"),
            ("reference", "before"),
        ]:
            values = profiles[arm][:, :, i]
            if other:
                values = values - profiles[other][:, :, i]
            yield dict(
                model=name,
                arm=arm,
                reference=other,
                measure=key,
                last_round=runs[0]["convergence_horizon"],
                repeat0=np.median(values[0]),
                repeat1=np.median(values[1]),
                **paired(values.mean(0), np.median),
            )


def verify(name, runs, common):
    low, mid, high = runs[0]["depths"]
    assert low + high == 2 * mid and runs[0]["before"] == runs[1]["before"]
    assert not set(sum(runs[0]["train_rows"], [])) & set(sum(runs[1]["train_rows"], []))
    for repeat, run in enumerate(runs):
        assert run["model"] == name and run["repeat"] == repeat
        assert run["train_rows"] == common[repeat]["train_rows"]
        assert set(run["training"]) == set(ARMS[1:])
        for key in ("loss", "dynamics"):
            held = [q["row"] for q in run["before"][key]]
            assert held == [q["row"] for q in common[repeat]["before"][key]]
            for arm in ARMS[1:]:
                assert held == [q["row"] for q in run["training"][arm]["after"][key]]
        for r in run["schedule"]:
            assert sorted(r["mixed"]) == [low, high] and r["reference"] == [mid, mid]
        for arm in ARMS[1:]:
            start = run["gradients"][0]
            item = run["training"][arm]["trace"][0]
            np.testing.assert_allclose(
                item,
                (start["loss"][arm], start["geometry"]["norm"][arm]),
                rtol=5e-5,
                atol=5e-5,
            )


def plot_dynamics(all_runs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(11.0, 5.4), layout="constrained")
    colors = {"before": "#666666", "reference": "#20609f", "mixed": "#a33e20"}
    legends = {
        "before": "Released",
        "reference": "Fixed at reference",
        "mixed": "Mixed shallow/deep",
    }
    for ax, (name, runs) in zip(axes.flat, all_runs.items()):
        for arm, color in colors.items():
            values = np.array(
                [[q["adjacent"] for q in rep] for rep in scores(runs, arm, "dynamics")]
            )
            median = np.median(values.mean(0), axis=0)
            ax.plot(
                range(2, len(median) + 2),
                np.maximum(median, 1e-8),
                label=legends[arm],
                color=color,
                lw=1.6,
            )
        ax.axvline(runs[0]["depths"][1], color="0.55", ls=":", lw=1.0)
        ax.set(title=LABELS[name], yscale="log", ylim=(3e-5, 2), xlabel="Loop round")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Relative state change")
    axes[1, 0].set_ylabel("Relative state change")
    axes[1, 3].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 3].legend(handles, labels, loc="center", frameon=False)
    fig.savefig(OUT / "state_convergence.pdf")
    fig.savefig(OUT / "state_convergence.png", dpi=160)


def main():
    all_runs = {
        name: [json.loads((OUT / f"{name}_{i}.json").read_text()) for i in (0, 1)]
        for name in LABELS
    }
    common = all_runs[next(iter(LABELS))]
    for name, runs in all_runs.items():
        verify(name, runs, common)
    for label, stat in (
        ("gradients", gradient_stats),
        ("solution_roles", role_stats),
        ("convergence", convergence_stats),
    ):
        save(
            label, [row for name, runs in all_runs.items() for row in stat(name, runs)]
        )
    plot_dynamics(all_runs)


if __name__ == "__main__":
    main()
