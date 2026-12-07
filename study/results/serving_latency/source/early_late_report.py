"""Summarize generation, probe transitions, controls, precision and publication figures."""

import argparse
import csv
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from score_early_late import ROOT, interval, load, table

MODELS = ("ouro", "d112")
TARGETS = ("evidence1", "evidence2", "intermediate", "answer")
COLORS = ("#155f8a", "#cd681e", "#30825a", "#9a4c85")


def inputs(split):
    return list(map(json.loads, (ROOT / "inputs" / (split + ".jsonl")).open()))


def calibration():
    pilot = inputs("pilot")
    result = []
    for model in MODELS:
        data = load(ROOT / "pilot" / model / "audit", pilot)
        for arm in data[0]["audit"]["runs"]:
            runs = [r["audit"]["runs"][arm] for r in data]
            pieces = [b for r in runs for b in r["token_argmax_equal"]]
            write = [r["actual_write"] for r in runs]
            result.append(
                dict(
                    model=model,
                    condition=arm,
                    n=len(runs),
                    gold_tokens=len(pieces),
                    top1_matches=sum(pieces),
                    prompt_min=min(len(r["prompt_ids"]) for r in data),
                    prompt_max=max(len(r["prompt_ids"]) for r in data),
                    native_logits_max_error=max(
                        r["native_max_logit_error"] for r in data
                    ),
                    zero_full_max=max(
                        (
                            r["zero_full_logit_error"]
                            for r in runs
                            if r["zero_full_logit_error"] is not None
                        ),
                        default=None,
                    ),
                    score_mae=np.mean([abs(r["full_S"] - r["cached_S"]) for r in runs]),
                    gold_piece_max_error=max(r["max_gold_logprob_diff"] for r in runs),
                    audit_seconds_median=np.median([r["seconds"] for r in data]),
                    peak_GiB=max(r["peak_bytes"] for r in data) / 2**30,
                    nonzero_writes=sum(v > 0 for v in write),
                )
            )
    table(ROOT / "summary" / "pilot.csv", result)
    sets = {k: inputs(k) for k in ("eval", "train", "validation", "pilot")}
    exclusions = []
    from early_late_inputs import blockers

    for i, (a, aa) in enumerate(sets.items()):
        left = set().union(*(blockers(r) for r in aa if r["dataset"] != "GSM8K"))
        for b, bb in list(sets.items())[i + 1 :]:
            right = set().union(*(blockers(r) for r in bb if r["dataset"] != "GSM8K"))
            overlap = Counter(k for k, t in left & right)
            assert not overlap
            exclusions.append(
                dict(
                    split_a=a,
                    split_b=b,
                    questions=overlap["question"],
                    bridges=overlap["bridge"],
                    support_titles=overlap["title"],
                )
            )
    table(ROOT / "summary" / "overlap.csv", exclusions)


def transitions(a, b, earlier):
    return dict(
        fixed=int((~a & b).sum()),
        lost=int((a & ~b).sum()),
        remained_correct=int((a & b).sum()),
        previously_wrong=int((~a).sum()),
        previously_correct=int(a.sum()),
        first_correct=int((~earlier & b).sum()),
        recovered=int((earlier & ~a & b).sum()),
    )


def behavior(ds):
    src = [r for r in inputs("eval") if r["dataset"] == ds]
    rows, changes, flips = [], [], []
    for m in MODELS:
        arr = load(ROOT / "eval" / m / "answers", src)
        depths = (28, 56, 84, 112) if m == "ouro" else (112,)
        history = np.zeros(len(src), bool)
        previous = None
        for d in depths:
            arm = f"depth_{d}"
            replies = [r["answers"][arm] for r in arr]
            correct = np.array([r["em"] for r in replies])
            rows.append(
                dict(
                    model=m,
                    depth=d,
                    n=len(src),
                    em_count=int(correct.sum()),
                    em=correct.mean(),
                    f1=np.mean([r["f1"] for r in replies]) if ds != "GSM8K" else "",
                    limit=sum(r["stop"] == "limit" for r in replies),
                    eos=sum(r["stop"] == "eos" for r in replies),
                    newline=sum(r["stop"] == "newline" for r in replies),
                )
            )
            if previous is not None:
                changes.append(
                    dict(
                        model=m,
                        before=d - 28,
                        after=d,
                        n=len(src),
                        **transitions(previous, correct, history),
                    )
                )
            previous = correct
            history |= correct
        micro = [r for r in arr if len(r["answers"]) > len(depths)]
        if micro:
            for arm in [a for a in micro[0]["answers"] if not a.startswith("depth_")]:
                a = np.array([r["answers"]["depth_112"]["em"] for r in micro])
                b = np.array([r["answers"][arm]["em"] for r in micro])
                flips.append(
                    dict(
                        model=m,
                        condition=arm,
                        n=len(a),
                        became_correct=int((~a & b).sum()),
                        became_wrong=int((a & ~b).sum()),
                        prior_correct=int(a.sum()),
                        prior_wrong=int((~a).sum()),
                        capped=sum(r["answers"][arm]["stop"] == "limit" for r in micro),
                    )
                )
    dest = ROOT / "summary" / ds
    table(dest / "answers.csv", rows)
    table(dest / "answer_transitions.csv", changes)
    if flips:
        table(dest / "answer_interventions.csv", flips)


def round_end_layers(model, record):
    rounds = len(record["movement"])
    if model in ("ouro", "d112", "d28"):
        return [v["depth"] for v in record["movement"]]
    physical = record["physical"]
    resets = [i for i in range(1, len(physical)) if physical[i] <= physical[i - 1]]
    assert len(resets) == rounds - 1
    first = resets[0]
    width = physical[first - 1] - physical[first] + 1
    ends = [first + k * width for k in range(rounds)]
    assert ends[:-1] == resets and ends[-1] <= len(physical)
    return ends


def probes(ds, models=MODELS, stem="readout"):
    src = {r["id"]: r for r in inputs("eval") if r["dataset"] == ds}
    rows = []
    curves = []
    for m in models:
        pp = ROOT / "probes" / m
        ends = round_end_layers(
            m, load(ROOT / "eval" / m / "trace", [next(iter(src.values()))])[0]
        )

        def fetch(k, arm):
            return np.load(pp / f"{k}_{arm}.npz")

        both = set(fetch("intermediate", "trained_normal")["ids"]) & set(
            fetch("answer", "trained_normal")["ids"]
        )
        for target in TARGETS:
            for fp in sorted(pp.glob(target + "_*.npz")):
                arm = fp.stem[len(target) + 1 :]
                v = np.load(fp)
                for subset in (
                    ["eligible", "both"]
                    if target in ("intermediate", "answer")
                    else ["eligible"]
                ):
                    ids = v["ids"]
                    ix = [
                        i
                        for i, id in enumerate(ids)
                        if id in src and (subset != "both" or id in both)
                    ]
                    if not ix:
                        continue
                    g = v["labels"][ix]
                    z = v["scores"][:, ix, :]
                    pred = z.argmax(-1)
                    correct = pred == g
                    groups = [src[ids[i]]["group"] for i in ix]
                    for layer_idx in range(z.shape[0]):
                        curves.append(
                            dict(
                                model=m,
                                target=target,
                                condition=arm,
                                subset=subset,
                                depth=layer_idx + 1,
                                n=len(g),
                                correct=int(correct[layer_idx].sum()),
                                accuracy=correct[layer_idx].mean(),
                            )
                        )
                    steps = (
                        [("single", ends[0], ends[1])]
                        if len(ends) == 2
                        else [("early", ends[0], ends[1]), ("late", ends[-2], ends[-1])]
                    )
                    for label, ear, lat in steps:
                        before, after = correct[ear - 1], correct[lat - 1]
                        diff = after.astype(int) - before
                        rows.append(
                            dict(
                                model=m,
                                target=target,
                                condition=arm,
                                subset=subset,
                                step=label,
                                from_layer=ear,
                                to_layer=lat,
                                fixed=int((~before & after).sum()),
                                lost=int((before & ~after).sum()),
                                before_correct=int(before.sum()),
                                before_wrong=int((~before).sum()),
                                **interval(diff, groups),
                            )
                        )
    dest = ROOT / "summary" / ds
    table(dest / (stem + "_curves.csv"), curves)
    table(dest / (stem + "_changes.csv"), rows)


def figures(ds):
    dest = ROOT / "summary" / ds
    curves = list(csv.DictReader((dest / "layers.csv").open()))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
    mv = {
        m: np.array(
            [
                np.array([float(row[k]) for k in ("layer_step", "entropy")])
                for row in curves
                if row["model"] == m
            ]
        )
        for m in MODELS
    }
    x = np.arange(1, 29)
    xx = np.arange(1, 113)
    for i, ax in enumerate(axes.flat):
        ax.plot(
            x,
            mv["ouro"][i * 28 : i * 28 + 28, 1],
            lw=2,
            color=COLORS[0],
            label=f"Ouro round {i + 1}",
        )
        ax.plot(
            x,
            mv["d112"][i * 28 : i * 28 + 28, 1],
            lw=1.6,
            color=COLORS[1],
            label=f"D112 layers {i * 28 + 1}–{(i + 1) * 28}",
        )
        ax.plot(
            x,
            np.interp(np.linspace(1, 112, 28), xx, mv["d112"][:, 1]),
            "--",
            lw=1.4,
            color="#474b53",
            label="D112 layers 1–112 (rescaled)",
        )
        ax.set(
            xlabel="Physical layer within round",
            ylabel="Normalized attention entropy",
            ylim=(0, 1),
        )
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(ds + " · Mean over visible prompt positions and attention heads")
    fig.savefig(dest / "attention.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.2), layout="constrained")
    for i, m in enumerate(MODELS):
        axes[0].plot(
            xx,
            mv[m][:, 0],
            color=COLORS[i],
            label=m.upper() if m == "d112" else "IFM Ouro",
        )
        src = [r for r in inputs("eval") if r["dataset"] == ds]
        data = load(ROOT / "eval" / m / "trace", src)
        for k, style in (("before", "--"), ("absolute", "-")):
            ys = np.median([[v[k] for v in r["movement"]] for r in data], axis=0)
            axes[1].plot(
                [28, 56, 84, 112],
                ys,
                style,
                marker="o",
                color=COLORS[i],
                label=f"{m} · "
                + ("state before segment" if k == "before" else "net segment step"),
            )
    for ax in axes:
        ax.set(xlabel="Executed layer", yscale="log")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Mean layer displacement")
    axes[1].set_ylabel("Median L2 norm")
    fig.savefig(dest / "movement.png", dpi=160)
    plt.close(fig)
    q = dest / "readout_curves.csv"
    if not q.exists():
        return
    rr = list(csv.DictReader(q.open()))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True, layout="constrained")
    for ax, m in zip(axes, MODELS):
        for target, color in zip(TARGETS, COLORS):
            subset = "both" if target in ("intermediate", "answer") else "eligible"
            pp = [
                r
                for r in rr
                if r["model"] == m
                and r["condition"] == "trained_normal"
                and r["target"] == target
                and r["subset"] == subset
            ]
            ax.plot(
                [int(r["depth"]) for r in pp],
                [float(r["accuracy"]) * 100 for r in pp],
                label=f"{target} (n={pp[0]['n']})",
                color=color,
            )
        ax.axhline(25, color="grey", ls=":", lw=1)
        ax.set(title=m, xlabel="Executed layer", xticks=[1, 28, 56, 84, 112])
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Held-out four-choice accuracy (%)")
    fig.savefig(dest / "information.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["calibration", "probes", "answers", "figures"])
    p.add_argument("dataset", nargs="?", default="2Wiki")
    a = p.parse_args()
    if a.part == "calibration":
        calibration()
    else:
        {"probes": probes, "answers": behavior, "figures": figures}[a.part](a.dataset)
