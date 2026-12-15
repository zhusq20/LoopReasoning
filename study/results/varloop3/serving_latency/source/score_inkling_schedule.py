"""Question-paired estimates of three-pass returns and next-token predictions."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "results/inkling_schedule"
MODELS = ("inkling-2-mini", "tml-d24-varloop-research")
SEEDS = (117, 519)


def load(path):
    return json.loads(path.read_text())


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metrics(rows):
    a = np.array(rows, dtype=float)
    assert a.shape == (64, 7) and a[0, 1] == 1 and a[-1, 1] == 0
    # Endpoints 34..63 inclusive. Each step in the path uses its own unnormalized length.
    x = a[33:63]
    lags = np.median(x[:, 2:] / x[:, :1], axis=0)
    net_path = x[:, 4] / (x[:, 2] + a[32:62, 2] + a[31:61, 2])
    assert np.all((net_path >= 0) & (net_path <= 1.0000000001))
    phase = [np.median(a[33 + i : 60 : 3, 1]) for i in range(3)]
    return {
        "step_over_state": lags[0],
        "lag3_over_state": lags[2],
        "lag3_over_lag1": np.median(x[:, 4] / x[:, 2]),
        "net_over_path": np.median(net_path),
        "closest3": int(lags[2] < min(lags[[0, 1, 3, 4]])),
        "closest_lag": int(lags.argmin() + 1) if sum(lags == lags.min()) == 1 else 0,
        "same_phase": phase[0],
        "next_phase": phase[1],
        "last_phase": phase[2],
    }


def answer_metrics(folder, label="released"):
    arr = load(folder / f"{label}_answers.json")["questions"]
    rows = []
    assert len(arr) == 64
    for qid, q in arr.items():
        gold = q["gold"]
        readout = [r for r in q["readout"] if r["pass"] >= 34]
        opts = np.array([r["four_option_probabilities"] for r in readout])
        tv = np.array([r["tv_lag1_lag3"] for r in readout])
        row = {"question": qid, "tv1": np.median(tv[:, 0]), "tv3": np.median(tv[:, 1])}
        choices = opts.argmax(axis=1)
        row["default_correct"] = int(
            np.argmax(
                next(
                    r["four_option_probabilities"]
                    for r in q["readout"]
                    if r["pass"] == 3
                )
            )
            == gold
        )
        row["different_choices"] = int(len(set(choices)) > 1)
        row["repeated_three_choices_with_switch"] = int(
            row["different_choices"] and np.array_equal(choices[3:], choices[:-3])
        )
        for i in (0, 1, 2):
            mask = np.array([r["pass"] % 3 == i for r in readout])
            assert mask.sum() == 10
            row[f"correct_phase{i}"] = (opts[mask].argmax(1) == gold).mean()
            row[f"pgold_phase{i}"] = opts[mask, gold].mean()
        rows.append(row)
    write(
        folder
        / (
            "answers_by_question.csv"
            if label == "released"
            else f"{label}_answers_by_question.csv"
        ),
        rows,
    )
    stats = {
        k: np.median([r[k] for r in rows])
        if k.startswith("tv")
        else np.mean([r[k] for r in rows])
        for k in rows[0]
        if k != "question"
    }
    stats["tv3_less_than_tv1"] = sum(r["tv3"] < r["tv1"] for r in rows)
    # Resample entire questions; the repeated reads of a question share the same correct answer.
    ix = np.random.default_rng(9882).integers(len(rows), size=(10000, len(rows)))
    diff = np.array([r["correct_phase0"] - r["correct_phase1"] for r in rows])
    stats["phase0_minus_phase1"] = diff.mean()
    stats["accuracy_gap_ci_low"], stats["accuracy_gap_ci_high"] = np.quantile(
        diff[ix].mean(axis=1), [0.025, 0.975]
    )
    return stats


def score(name):
    folder = OUT / name
    traces = {}
    rows = []
    summaries = []
    losses = []
    by_label = {}
    qids = [f"{task}-{i}" for task in ("arc", "gsm") for i in range(16)]
    base = load(folder / "baseline_three.json")
    alt = load(folder / "baseline_mixed.json")
    assert (
        base["parameters"] == alt["parameters"]
        and base["test_windows"] == alt["test_windows"]
    )
    assert base["pretrained_heldout_loss"] == alt["pretrained_heldout_loss"]
    for seed in SEEDS:
        three, mixed = [load(folder / f"{a}_{seed}.json") for a in ("three", "mixed")]
        assert (
            three["train_windows"] == mixed["train_windows"]
            and three["token_sha256"] == mixed["token_sha256"]
        )
        for result in (three, mixed):
            depths = [r[0] for r in result["depth_loss_gradnorm"]]
            assert len(depths) == 96 and sum(depths) == 288
            assert np.isfinite(result["depth_loss_gradnorm"]).all()
    for label in ["baseline"] + [
        f"{arm}_{seed}" for seed in SEEDS for arm in ("three", "mixed")
    ]:
        data = load(folder / f"trajectory_{label}.json")["questions"]
        assert set(data) == set(qids)
        traces[label] = np.median(
            [np.array(data[q], dtype=float)[:, 1] for q in qids], axis=0
        )
        by_label[label] = [metrics(data[q]) for q in qids]
        for q, vals in zip(qids, by_label[label], strict=True):
            rows.append(dict(training=label, question=q, **vals))
        summaries.append(
            dict(
                training=label,
                **{
                    k: (np.sum if k == "closest3" else np.median)(
                        [v[k] for v in by_label[label]]
                    )
                    for k in by_label[label][0]
                    if k != "closest_lag"
                },
            )
        )
        val = (
            base["pretrained_heldout_loss"]
            if label == "baseline"
            else load(folder / f"{label}.json")["heldout_loss"]
        )
        losses.append(
            dict(
                training=label,
                **{f"depth{d}": np.mean(val[str(d)]) for d in range(1, 6)},
            )
        )
    write(folder / "by_question.csv", rows)
    write(folder / "summary.csv", summaries)
    write(folder / "heldout_loss.csv", losses)
    # Resample entire paired questions, preserving both task sizes and alignment across schedules.
    rng = np.random.default_rng(8895)
    ix = np.column_stack(
        [rng.integers(16, size=(10000, 16)), 16 + rng.integers(16, size=(10000, 16))]
    )
    effects = []
    for seed in SEEDS:
        for key in (
            "net_over_path",
            "step_over_state",
            "lag3_over_state",
            "lag3_over_lag1",
        ):
            diff = np.array(
                [
                    m[key] - t[key]
                    for m, t in zip(
                        by_label[f"mixed_{seed}"],
                        by_label[f"three_{seed}"],
                        strict=True,
                    )
                ]
            )
            lo, hi = np.quantile(np.median(diff[ix], axis=1), [0.025, 0.975])
            effects.append(
                {
                    "seed": seed,
                    "measure": key,
                    "paired_median_mixed_minus_three": np.median(diff),
                    "ci_low": lo,
                    "ci_high": hi,
                    "num_increased": (diff > 0).sum(),
                    "num_decreased": (diff < 0).sum(),
                    "n_questions": len(diff),
                }
            )
    write(folder / "paired_effects.csv", effects)
    released = answer_metrics(folder)
    if name == MODELS[0] and all(
        (folder / f"{arm}_{seed}_answers.json").exists()
        for seed in SEEDS
        for arm in ("three", "mixed")
    ):
        write(
            folder / "trained_answers_summary.csv",
            [
                {"training": f"{arm}_{seed}", **answer_metrics(folder, f"{arm}_{seed}")}
                for seed in SEEDS
                for arm in ("three", "mixed")
            ],
        )
    return traces, released


def plot(results):
    mpl.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(
        1, len(results), figsize=(5.5 * len(results), 4.1), sharey=True, squeeze=False
    )
    for ax, (name, (curves, _)) in zip(axes[0], results.items(), strict=True):
        title = "从固定版开始" if name == MODELS[0] else "从可变版开始"
        for arm, color, marker, txt in [
            ("baseline", "#464950", ".", "续训前"),
            ("three", "#0072B2", "o", "固定三轮续训"),
            ("mixed", "#D55E00", "s", "一至五轮续训"),
        ]:
            group = [c[45:63] for k, c in curves.items() if k.startswith(arm)]
            ax.plot(
                range(46, 64),
                np.mean(group, axis=0),
                color=color,
                marker=marker,
                markersize=3.5,
                linestyle="--" if arm == "baseline" else "-",
                linewidth=1.5,
                label=txt,
            )
            if len(group) > 1:
                ax.fill_between(
                    range(46, 64),
                    np.min(group, axis=0),
                    np.max(group, axis=0),
                    color=color,
                    alpha=0.1,
                )
        ax.set(
            title=title, xlabel="读完题目后，循环计算的轮数", xticks=range(46, 64, 3)
        )
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.18)
    axes[0][0].set_ylabel("到各自第 64 轮的距离（第 1 轮为 1）")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(OUT / "schedule_curves.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", default=MODELS)
    args = parser.parse_args()
    results = {m: score(m) for m in args.models}
    write(
        OUT / "answers_summary.csv", [dict(model=k, **v[1]) for k, v in results.items()]
    )
    plot(results)
