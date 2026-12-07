"""Summarize paired batch gradients and held-out answer losses across exit schedules."""

import csv
import json
from itertools import combinations

import numpy as np

from section5_training_gradients import ARMS, DEPTHS, OUT


def save(name, rows):
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def interval(values, draws, stat):
    lo, hi = np.quantile(stat(values[draws], axis=1), (0.025, 0.975))
    return {"estimate": stat(values), "lo95": lo, "hi95": hi}


def compare_gradients(probes):
    records = [r["geometry"] for run in probes for r in run["records"]]
    draws = np.random.default_rng(75241).integers(
        len(records), size=(10000, len(records))
    )
    rows = []
    for layer in records[0]:
        groups = [r[layer] for r in records]
        norms = {k: np.array([r["norm"][k] for r in groups]) for k in groups[0]["norm"]}
        cosines = {
            k: np.array([r["cosine"][k] for r in groups]) for k in groups[0]["cosine"]
        }
        ratio = {
            "fixed5/fixed2": norms["fixed5"] / norms["fixed2"],
            "mixed/fixed3": norms["mixed"] / norms["fixed3"],
            "mean25/weighted_norms": norms["mean25"]
            / ((2 * norms["fixed2"] + norms["fixed5"]) / 3),
        }
        for measure, by_condition in (
            ("norm", norms),
            ("cosine", cosines),
            ("norm_ratio", ratio),
        ):
            for contrast, values in by_condition.items():
                rows.append(
                    dict(
                        layer=layer,
                        measure=measure,
                        contrast=contrast,
                        batches=len(values),
                        negative_count=int((values < 0).sum()),
                        **interval(values, draws, np.median),
                    )
                )
    save("gradient_summary.csv", rows)
    return rows


def compare_losses(runs, base):
    depths = {str(d): np.array(base[str(d)]) for d in DEPTHS}
    n = len(depths["2"])
    draws = np.random.default_rng(19666).integers(n, size=(10000, n))
    scores = []
    for d, before in depths.items():
        after = {a: np.array([r[a]["after"][d] for r in runs]) for a in ARMS}
        for arm, other in [(a, "before") for a in ARMS] + [
            ("mixed", "fixed3"),
            ("fixed5", "fixed2"),
        ]:
            reference = before if other == "before" else after[other]
            delta = after[arm] - reference
            scores.append(
                dict(
                    test_round=int(d),
                    arm=arm,
                    reference=other,
                    questions=n,
                    before_nll=before.mean(),
                    arm_nll=after[arm].mean(),
                    reference_nll=reference.mean(),
                    repeat0_loss_change=delta[0].mean(),
                    repeat1_loss_change=delta[1].mean(),
                    **interval(delta.mean(0), draws, np.mean),
                )
            )
    save("heldout_loss.csv", scores)


def compare_updates(updates):
    rows = []
    for repeat, record in enumerate(updates):
        for step, groups in record.items():
            for layer, geo in groups.items():
                for a, b in combinations(ARMS, 2):
                    rows.append(
                        dict(
                            repeat=repeat,
                            updates=int(step),
                            layer=layer,
                            arm_a=a,
                            arm_b=b,
                            arm_a_norm=geo["norm"][a],
                            arm_b_norm=geo["norm"][b],
                            cosine=geo["cosine"][f"{a}/{b}"],
                        )
                    )
    save("parameter_changes.csv", rows)


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.15), layout="constrained")
    for ax, measure, label, lines in (
        (
            axes[0],
            "cosine",
            "Gradient cosine",
            (
                ("fixed2/fixed5", "Fixed 2 vs. fixed 5"),
                ("fixed3/mixed", "Fixed 3 vs. mixed 2/5"),
            ),
        ),
        (
            axes[1],
            "norm_ratio",
            "Gradient norm ratio",
            (
                ("fixed5/fixed2", "Fixed 5 / fixed 2"),
                ("mixed/fixed3", "Mixed 2/5 / fixed 3"),
            ),
        ),
    ):
        for contrast, legend in lines:
            data = [
                r
                for r in rows
                if r["measure"] == measure
                and r["contrast"] == contrast
                and r["layer"] != "all"
            ]
            x = [int(r["layer"]) for r in data]
            (line,) = ax.plot(
                x, [r["estimate"] for r in data], "o-", ms=3.5, label=legend
            )
            ax.fill_between(
                x,
                [r["lo95"] for r in data],
                [r["hi95"] for r in data],
                alpha=0.15,
                color=line.get_color(),
            )
        ax.axhline(0 if measure == "cosine" else 1, color="0.55", linestyle=":", lw=1)
        ax.set(xlabel="Shared layer within one loop", ylabel=label, xticks=range(1, 13))
        ax.legend(frameon=False, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "shared_layer_gradients.pdf")
    plt.close(fig)


def main():
    def load(name):
        return json.loads((OUT / f"{name}.json").read_text())

    probes = [load(f"probe_{repeat}") for repeat in (0, 1)]
    runs = [{arm: load(f"{arm}_{repeat}") for arm in ARMS} for repeat in (0, 1)]
    train_ids = [set(sum(r["train_rows"], [])) for r in probes]
    assert not train_ids[0] & train_ids[1]
    base = runs[0]["fixed2"]["before"]
    for probe, run in zip(probes, runs, strict=True):
        assert probe["held_rows"] == probes[0]["held_rows"]
        for record in run.values():
            for field in (
                "manifest_sha256",
                "xllm_commit",
                "train_sha256",
                "test_sha256",
                "train_rows",
                "train_answer_tokens",
                "train_padded_positions",
                "held_rows",
                "held_answer_tokens",
            ):
                assert record[field] == probe[field], field
            for d in DEPTHS:
                np.testing.assert_allclose(
                    record["before"][str(d)], base[str(d)], atol=2e-5, rtol=2e-5
                )
        for p, mixed in zip(probe["records"], run["mixed"]["records"]):
            assert p["long_rows"] == mixed["long_rows"] and len(
                p["long_rows"]
            ) * 3 == len(probe["train_rows"][0])
        for arm in ARMS:
            np.testing.assert_allclose(
                probe["records"][0]["loss"][arm],
                run[arm]["records"][0]["loss"],
                atol=2e-6,
            )
            np.testing.assert_allclose(
                probe["records"][0]["geometry"]["all"]["norm"][arm],
                run[arm]["records"][0]["grad_norm"],
                rtol=2e-5,
            )
    rows = compare_gradients(probes)
    compare_losses(runs, base)
    compare_updates([load(f"updates_{repeat}") for repeat in (0, 1)])
    plot(rows)


if __name__ == "__main__":
    main()
