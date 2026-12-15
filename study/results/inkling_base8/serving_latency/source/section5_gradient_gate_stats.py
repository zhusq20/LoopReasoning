"""Analyze matched examples, resampling complete trajectories for the intervals."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent / "results/section5_gradient_gate_correlations"
MODELS = (
    "ouro-1.4b",
    "ouro-2.6b",
    "huginn-0125",
    "parcae-770m",
    "dory1.0-4b-bf16",
    "inkling-2-mini",
    "tml-d24-varloop-research",
)
SHORT = (
    "Ouro 1.4B",
    "Ouro 2.6B",
    "Huginn",
    "Parcae",
    "Dory",
    "Inkling fixed",
    "Inkling variable",
)
CORPORA = ("wiki", "gsm")
REPLICATES = 2000
SEED = 337242
METRICS = ("direction_gap", "relative_delta", "strength_ratio", "strength")
STATE = ("motion", "last_position_motion", "late_motion", "late_lag3", "relative_tail")
GATE_TESTS = {
    "stop_logit": (
        "entropy",
        "loss",
        "next_gain",
        "best_gain",
        "next_motion",
        "top_change",
    ),
    "message_abs": (
        "message_share",
        "entropy",
        "loss",
        "next_gain",
        "motion",
        "next_motion",
        "router_turnover",
    ),
    "message_share": (
        "entropy",
        "loss",
        "next_gain",
        "motion",
        "next_motion",
        "router_turnover",
    ),
    "forget_signed": (
        "message_share",
        "entropy",
        "next_gain",
        "motion",
        "router_turnover",
    ),
    "attention_open": (
        "attention_saturated",
        "entropy",
        "loss",
        "next_gain",
        "next_motion",
    ),
    "attention_saturated": ("entropy", "loss", "next_gain", "next_motion"),
}


def read_model(model):
    with gzip.open(OUT / (model + ".json.gz"), "rt") as f:
        return json.load(f)


def centered_unit(x):
    x = x - x.mean(-1, keepdims=True)
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def rho(x, y, controls=()):
    """Give each round equal weight by ranking and centering its items separately."""
    x, y = [centered_unit(rankdata(v, axis=-1)) for v in (x, y)]
    if controls:
        c = np.stack([centered_unit(rankdata(z, axis=-1)) for z in controls], axis=-1)
        projection = np.linalg.pinv(c)
        x = x - (c @ (projection @ x[..., None])).squeeze(-1)
        y = y - (c @ (projection @ y[..., None])).squeeze(-1)
        x, y = map(centered_unit, (x, y))
    return (x * y).sum(-1).mean(-1)


def estimate(x, y, controls=(), pooled=False):
    """All arrays have shape [rounds, independent examples]."""
    arrays = [np.asarray(v, dtype=float) for v in (x, y, *controls)]
    assert all(a.shape == arrays[0].shape and np.isfinite(a).all() for a in arrays)
    n = arrays[0].shape[-1]

    def calculate(values):
        if pooled:
            values = [v.reshape(*v.shape[:-2], 1, -1) for v in values]
        return rho(*values[:2], values[2:])

    value = float(calculate(arrays))
    indices = np.random.default_rng(SEED).integers(0, n, size=(REPLICATES, n))
    replicates = []
    for block in np.array_split(indices, 10):
        replicates.append(calculate([a[:, block].transpose(1, 0, 2) for a in arrays]))
    lo, hi = np.percentile(np.concatenate(replicates), (2.5, 97.5))
    return dict(n=n, rounds=arrays[0].shape[0], rho=value, lo=float(lo), hi=float(hi))


def gradient_variables(records, pair):
    data = []
    for record in records:
        if pair not in record["gradients"]:
            continue
        grad = record["gradients"][pair]
        rounds = record["rounds"]
        a, b = grad["a"], grad["b"]
        left, right = rounds[a - 1], rounds[b - 1]
        lag = "lag3" if b - a == 3 else "step"
        tail = np.median([r["step"] for r in rounds[-3:]])
        data.append(
            dict(
                motion=right[lag],
                last_position_motion=right["last_" + lag],
                late_motion=tail,
                late_lag3=np.median([r["lag3"] for r in rounds[-3:]]),
                relative_tail=tail / max(1e-8, right["step"]),
                direction_gap=1 - grad["cosine"],
                relative_delta=grad["relative_delta"],
                strength_ratio=np.log(grad["norm_b"] / grad["norm_a"]),
                strength=np.log(grad["norm_b"]),
                nll=right["loss"],
                left_nll=left["loss"],
                length=np.log(record["prefix_pieces"]),
            )
        )
    return {k: np.array([[row[k] for row in data]]) for k in data[0]} if data else {}


def gradient_tests(records):
    for pair in ("anchor", "tail", "tail_lag3"):
        v = gradient_variables(records, pair)
        if not v:
            continue
        for x in STATE:
            for y in METRICS:
                yield dict(
                    pair=pair, x=x, y=y, adjustment="none", **estimate(v[x], v[y])
                )
                if x in ("motion", "late_motion") and y in (
                    "direction_gap",
                    "strength",
                ):
                    controls = [v["nll"], v["length"]]
                    yield dict(
                        pair=pair,
                        x=x,
                        y=y,
                        adjustment="rank_nll_length",
                        **estimate(v[x], v[y], controls),
                    )


def gated_rows(records, signal, first, last):
    values = []
    for k in range(first, last + 1):
        items = []
        for row in records:
            current, future = row["rounds"][k - 1], row["rounds"][k]
            endpoint = 4 if signal == "stop_logit" else last + 1
            items.append(
                {
                    **current,
                    **({"motion": current["step"]} if "step" in current else {}),
                    "next_gain": current["loss"] - future["loss"],
                    "best_gain": current["loss"]
                    - min(r["loss"] for r in row["rounds"][k - 1 : endpoint]),
                    "next_motion": future["step"],
                    "top_change": float(current["top"] != future["top"]),
                }
            )
        values.append(items)
    return {
        key: np.array([[row[key] for row in items] for items in values])
        for key in set.intersection(*(set(row) for items in values for row in items))
    }


def gate_tests(model, records):
    if model.startswith("ouro"):
        signals, first, last = ("stop_logit",), 1, 3
    elif model in ("tml-d24-varloop-research", "inkling-2-mini"):
        signals, first, last = ("message_abs", "message_share", "forget_signed"), 2, 12
    elif model.startswith("dory"):
        signals, first, last = ("attention_open", "attention_saturated"), 1, 12
    else:
        return
    for x in signals:
        v = gated_rows(records, x, first, last)
        for y in GATE_TESTS[x]:
            approaches = [("pooled", ()), ("within_round", ())]
            if y in (
                "next_gain",
                "best_gain",
                "motion",
                "next_motion",
                "router_turnover",
                "top_change",
            ):
                approaches.append(
                    ("within_round_nll_entropy", (v["loss"], v["entropy"]))
                )
            for adjustment, controls in approaches:
                yield dict(
                    x=x,
                    y=y,
                    adjustment=adjustment,
                    first=first,
                    last=last,
                    **estimate(v[x], v[y], controls, pooled=adjustment == "pooled"),
                )


def gradient_gate_tests(model, records):
    """Compare the gate before the deeper prediction with its paired gradient change."""
    if model.startswith("ouro"):
        signals, read = ("stop_logit",), 3
    elif model in MODELS[-2:]:
        signals, read = (
            ("message_abs", "message_share", "forget_signed", "router_turnover"),
            3,
        )
    elif model.startswith("dory"):
        signals, read = ("attention_open", "attention_saturated"), 2
    else:
        return
    v = gradient_variables(records, "anchor")
    rounds = [r["rounds"][read - 1] for r in records]
    loss, entropy = (
        np.array([[row[key] for row in rounds]]) for key in ("loss", "entropy")
    )
    for signal in signals:
        x = np.array([[row[signal] for row in rounds]])
        for metric in METRICS:
            for adjustment, controls in (
                ("none", ()),
                ("rank_nll_entropy", (loss, entropy)),
            ):
                yield dict(
                    x=signal,
                    y=metric,
                    adjustment=adjustment,
                    gate_round=read,
                    **estimate(x, v[metric], controls),
                )


def stop_holdout(model, main_gsm_ids):
    with gzip.open(OUT / (model + "-stop-holdout.json.gz"), "rt") as f:
        data = json.load(f)["data"]
    assert len(data["arc"]) == 128 and len(data["gsm_holdout"]) == 192
    assert not (set(main_gsm_ids) & {r["row"] for r in data["gsm_holdout"]})
    for corpus, records in data.items():
        values = {
            key: np.array([[r["rounds"][k][key] for r in records] for k in range(3)])
            for key in ("stop_logit", "loss", "entropy")
        }
        for endpoint in ("next", "final"):
            gain = values["loss"] - np.array(
                [
                    [
                        r["rounds"][k + 1 if endpoint == "next" else 3]["loss"]
                        for r in records
                    ]
                    for k in range(3)
                ]
            )
            controls = (values["entropy"], values["loss"])
            for signal, y, adjustment, x, covariates in (
                ("stop_logit", "entropy", "within_round", values["entropy"], ()),
                ("stop_logit", endpoint + "_gain", "within_round", gain, ()),
                (
                    "stop_logit",
                    endpoint + "_gain",
                    "within_round_nll_entropy",
                    gain,
                    controls,
                ),
                ("entropy", endpoint + "_gain", "within_round", gain, ()),
            ):
                if y == "entropy" and endpoint == "final":
                    continue
                yield dict(
                    model=model,
                    corpus=corpus,
                    statistic="rho",
                    policy=signal,
                    target=y,
                    adjustment=adjustment,
                    **estimate(values[signal], x, covariates),
                )

        n = len(records)
        indices = np.random.default_rng(SEED).integers(0, n, size=(REPLICATES, n))
        early_scores = (values["stop_logit"], -values["entropy"])
        regret = values["loss"] - np.array([r["rounds"][3]["loss"] for r in records])
        for measure, delta in (
            ("excess_nll", regret),
            (
                "accuracy_lost",
                np.array(
                    [
                        [
                            int(r["rounds"][3]["correct"])
                            - int(r["rounds"][k]["correct"])
                            for r in records
                        ]
                        for k in range(3)
                    ]
                )
                if corpus == "arc"
                else None,
            ),
        ):
            if delta is None:
                continue

            def policy(scores, d):
                selected = np.argsort(scores, axis=-1, kind="stable")[..., n // 2 :]
                return np.take_along_axis(d, selected, axis=-1).mean(axis=(-2, -1)) / 2

            actual = [policy(s, delta) for s in early_scores]
            actual.append(actual[0] - actual[1])
            resampled = [
                policy(
                    s[:, indices].transpose(1, 0, 2),
                    delta[:, indices].transpose(1, 0, 2),
                )
                for s in early_scores
            ]
            resampled.append(resampled[0] - resampled[1])
            for label, val, boot in zip(
                ("stop_gate", "entropy", "gate_minus_entropy"),
                actual,
                resampled,
                strict=True,
            ):
                lo, hi = np.percentile(boot, (2.5, 97.5))
                yield dict(
                    model=model,
                    corpus=corpus,
                    statistic=measure,
                    policy=label,
                    target="always_run_4",
                    value=val,
                    lo=lo,
                    hi=hi,
                    n=n,
                    rounds=3,
                )


def summary(records):
    for pair in ("anchor", "tail", "tail_lag3"):
        chosen = [row for row in records if pair in row["gradients"]]
        if not chosen:
            continue
        v = gradient_variables(chosen, pair)
        first = chosen[0]["gradients"][pair]
        a, b = first["a"], first["b"]
        idx = np.random.default_rng(SEED).integers(
            len(chosen), size=(REPLICATES, len(chosen))
        )
        within_one = v["motion"][0] < 0.01
        result = dict(
            pair=pair,
            a=a,
            b=b,
            n=len(chosen),
            motion=np.median(v["motion"]),
            direction_gap=np.median(v["direction_gap"]),
            relative_delta=np.median(v["relative_delta"]),
            late_lag3=np.median(v["late_lag3"]),
            late_motion=np.median(v["late_motion"]),
            below_one_percent=int(within_one.sum()),
            median_cos_below_one_percent=(
                np.median(1 - v["direction_gap"][0, within_one])
                if within_one.any()
                else ""
            ),
        )
        if pair == "tail_lag3":
            adjacent = gradient_variables(chosen, "tail")
            for var in ("motion", "direction_gap", "relative_delta"):
                delta = v[var][0] - adjacent[var][0]
                result[var + "_paired_delta"] = np.median(delta)
                result[var + "_delta_lo"], result[var + "_delta_hi"] = np.quantile(
                    np.median(delta[idx], axis=-1), (0.025, 0.975)
                )
        yield result


def dory_precision(model):
    with gzip.open(OUT / "dory1.0-4b-bf16-fp32.json.gz", "rt") as f:
        fp32 = json.load(f)
    if not fp32["complete"]:
        return
    for corpus in CORPORA:
        rows32 = fp32["data"][corpus]
        rows16 = model["data"][corpus][: len(rows32)]
        assert len(rows32) == 32 and [r["row"] for r in rows32] == [
            r["row"] for r in rows16
        ]
        a, b = (gradient_variables(r, "tail") for r in (rows16, rows32))
        for key in ("motion", "direction_gap", "relative_delta"):
            a_val, b_val = a[key][0], b[key][0]
            delta = b_val - a_val
            idx = np.random.default_rng(SEED).integers(
                len(rows32), size=(REPLICATES, len(rows32))
            )
            lo, hi = np.quantile(np.median(delta[idx], axis=-1), (0.025, 0.975))
            yield dict(
                corpus=corpus,
                metric=key,
                n=len(rows32),
                bf16=float(np.median(a_val)),
                fp32=float(np.median(b_val)),
                paired_delta=float(np.median(delta)),
                lo=lo,
                hi=hi,
            )
        for dtype, v in (("bf16", a), ("fp32", b)):
            yield dict(
                corpus=corpus,
                metric="motion_vs_direction",
                precision=dtype,
                **estimate(v["motion"], v["direction_gap"]),
            )


def write_csv(name, data):
    fields = list(dict.fromkeys(k for row in data for k in row))
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def plot(gradients, gates):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#303946",
            "xtick.color": "#303946",
            "ytick.color": "#303946",
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.6))
    colors = {"wiki": "#127963", "gsm": "#883b70"}
    for ax, pair, title in (
        (axes[0, 0], "anchor", "A   Around the usual loop count"),
        (axes[0, 1], "tail", "B   At late loop counts"),
    ):
        for j, model in enumerate(MODELS):
            for corpus, offset in zip(CORPORA, (-0.14, 0.14)):
                test = next(
                    (
                        r
                        for r in gradients
                        if r["model"] == model
                        and r["corpus"] == corpus
                        and r["pair"] == pair
                        and r["x"] == "motion"
                        and r["y"] == "direction_gap"
                        and r["adjustment"] == "none"
                    ),
                    None,
                )
                if test is None:
                    continue
                y = j + offset
                ax.hlines(
                    y, test["lo"], test["hi"], lw=1.7, color=colors[corpus], alpha=0.7
                )
                ax.plot(test["rho"], y, "o", color=colors[corpus], ms=5)
        ax.set(
            yticks=range(7),
            yticklabels=SHORT,
            ylim=(6.65, -0.65),
            xlim=(-1, 1),
            xlabel="Spearman ρ · state motion vs. gradient direction change",
            title=title,
        )
        ax.axvline(0, color="#9aa4b3", lw=0.8, zorder=0)
    for ax, panel, tests, title in (
        (
            axes[1, 0],
            "ouro",
            (
                ("stop_logit", "entropy", "Uncertainty"),
                ("stop_logit", "next_gain", "Next-round gain"),
                ("stop_logit", "next_motion", "Next-round motion"),
            ),
            "C   Ouro · higher stop score",
        ),
        (
            axes[1, 1],
            "ink",
            (
                ("message_abs", "message_share", "Message contribution"),
                ("message_share", "next_gain", "Next-round gain"),
                ("message_share", "next_motion", "Next-round motion"),
            ),
            "D   Inkling · incoming message gates",
        ),
    ):
        selected = MODELS[:2] if panel == "ouro" else MODELS[-2:]
        for j, (x, y, _) in enumerate(tests):
            for mi, model in enumerate(selected):
                for ci, corpus in enumerate(CORPORA):
                    row = next(
                        (
                            r
                            for r in gates
                            if r["model"] == model
                            and r["corpus"] == corpus
                            and r["x"] == x
                            and r["y"] == y
                            and r["adjustment"] == "within_round"
                        ),
                        None,
                    )
                    if row is None:
                        continue
                    v = j + (mi * 2 + ci - 1.5) * 0.15
                    ax.hlines(
                        v, row["lo"], row["hi"], color=colors[corpus], lw=1.6, alpha=0.7
                    )
                    ax.plot(
                        row["rho"],
                        v,
                        "o" if mi == 0 else "s",
                        color=colors[corpus],
                        ms=4.5,
                    )
        ax.set(
            yticks=range(3),
            yticklabels=[t[2] for t in tests],
            ylim=(2.6, -0.6),
            xlim=(-1, 1),
            xlabel="Spearman ρ within each round",
            title=title,
        )
        ax.axvline(0, color="#9aa4b3", lw=0.8, zorder=0)
    fig.suptitle(
        "Loop state motion, gradient direction and gate signals",
        weight="bold",
        fontsize=16,
    )
    handles = [
        Line2D([0], [0], marker="o", color=color, label=label, lw=0)
        for color, label in zip(colors.values(), ("WikiText", "GSM8K"))
    ]
    handles += [
        Line2D([0], [0], marker=m, color="#303946", label=label, lw=0)
        for m, label in (("o", "C: 1.4B / D: fixed"), ("s", "C: 2.6B / D: variable"))
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.057),
    )
    fig.text(
        0.5,
        0.025,
        "95% bootstrap intervals by example. State and target are measured on the same fixed text.",
        ha="center",
        color="#536172",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.11, 1, 0.94), h_pad=2.2, w_pad=2.7)
    fig.savefig(OUT / "correlations.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUT / "correlations.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_checks(metrics, precision):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.1, 3.8))
    colors = {"wiki": "#127963", "gsm": "#883b70"}
    for domain, offset in zip(CORPORA, (-0.12, 0.12)):
        label = "WikiText" if domain == "wiki" else "GSM8K"
        for j, key in enumerate(("motion", "relative_delta")):
            dory = next(
                r for r in precision if r["corpus"] == domain and r["metric"] == key
            )
            axes[0].plot(
                [j + offset - 0.025, j + offset + 0.025],
                [100 * dory["bf16"], 100 * dory["fp32"]],
                color=colors[domain],
                alpha=0.35,
                zorder=0,
            )
            axes[0].scatter(
                j + offset - 0.025,
                100 * dory["bf16"],
                color=colors[domain],
                marker="o",
                label=label if j == 0 else None,
            )
            axes[0].scatter(
                j + offset + 0.025,
                100 * dory["fp32"],
                edgecolor=colors[domain],
                facecolor="white",
                marker="o",
            )
            ink = {
                r["pair"]: r
                for r in metrics
                if r["corpus"] == domain and r["model"] == MODELS[-2]
            }
            axes[1].plot(
                [j + offset - 0.025, j + offset + 0.025],
                [100 * ink[k][key] for k in ("tail", "tail_lag3")],
                color=colors[domain],
                alpha=0.35,
                zorder=0,
            )
            axes[1].scatter(
                j + offset - 0.025,
                100 * ink["tail"][key],
                color=colors[domain],
                marker="o",
            )
            axes[1].scatter(
                j + offset + 0.025,
                100 * ink["tail_lag3"][key],
                edgecolor=colors[domain],
                facecolor="white",
                marker="o",
            )
    for ax in axes:
        ax.set(
            xticks=[0, 1],
            xticklabels=["State displacement", "Gradient vector difference"],
            xlim=(-0.39, 1.39),
            ylabel="Median relative change (%)",
        )
        ax.grid(axis="y", alpha=0.22)
    axes[0].set(yscale="log", title="Dory, rounds 15 and 16")
    axes[1].set(
        title="Fixed Inkling, two comparisons ending at round 18", ylim=(0, 115)
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.09),
    )
    fig.text(
        0.26,
        0.035,
        "Filled: BF16     Open: FP32",
        ha="center",
        color="#536172",
        fontsize=9,
    )
    fig.text(
        0.75,
        0.035,
        "Filled: 17 → 18     Open: 15 → 18",
        ha="center",
        color="#536172",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.18, 1, 1), w_pad=2.8)
    fig.savefig(OUT / "phase_and_precision.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    gradients, gates, metrics, holdout, cross, precision = [], [], [], [], [], []
    ids = {}
    for name in MODELS:
        if args.allow_partial and not (OUT / (name + ".json.gz")).is_file():
            continue
        model = read_model(name)
        assert args.allow_partial or model["complete"], name
        for corpus, records in model["data"].items():
            if len(records) < 8:
                continue
            keys = [r["row"] for r in records]
            assert len(keys) == len(set(keys)), (name, corpus)
            if not args.allow_partial:
                assert len(keys) == {"wiki": 48, "gsm": 64}[corpus], (name, corpus)
                assert corpus not in ids or keys == ids[corpus], (name, corpus)
                ids[corpus] = keys
            for destination, values in (
                (gradients, gradient_tests(records)),
                (gates, gate_tests(name, records)),
                (metrics, summary(records)),
                (cross, gradient_gate_tests(name, records)),
            ):
                destination.extend(
                    dict(model=name, corpus=corpus, **row) for row in values
                )
        if (
            name.startswith("ouro")
            and (OUT / (name + "-stop-holdout.json.gz")).is_file()
        ):
            holdout.extend(
                stop_holdout(name, [r["row"] for r in model["data"].get("gsm", [])])
            )
        if name.startswith("dory") and (OUT / "dory1.0-4b-bf16-fp32.json.gz").is_file():
            precision = list(dory_precision(model))
            if precision:
                write_csv("dory_precision.csv", precision)
    write_csv("gradient_correlations.csv", gradients)
    write_csv("gate_correlations.csv", gates)
    write_csv("gate_gradient_correlations.csv", cross)
    write_csv("gradient_summary.csv", metrics)
    if holdout:
        write_csv("ouro_stop_holdout.csv", holdout)
    plot(gradients, gates)
    if not args.allow_partial and precision:
        plot_checks(metrics, precision)


if __name__ == "__main__":
    main()
