"""Summarize state movement per prompt and bootstrap paired prompt differences."""

import csv
import json
from pathlib import Path
from paper_depths import VAR_LOOPS

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = Path(__file__).parent / "results/real_loop_paths"
ORIGINAL = {
    "ouro-1.4b": 4,
    "ouro-2.6b": 4,
    "huginn-0125": 32,
    "inkling-2-mini": 3,
    "tml-d24-varloop-research": VAR_LOOPS,
}
PAIRS = [
    ("ifm-ouro", "ifm-ouro-raw-injection"),
    ("ifm-middle", "ifm-middle-prelude-injection"),
    ("ifm-middle-prelude-injection", "ifm-huginn"),
    ("inkling-2-mini", "tml-d24-varloop-research"),
]


def late(row, k=0):
    return np.mean([row["movement"][str(i)][k] for i in range(29, 33)])


def compare(groups, left, right):
    a, b = groups[left], groups[right]
    assert set(a) == set(b)
    ids = sorted(a)
    delta = np.array([100 * (late(b[i]) - late(a[i])) for i in ids])
    rng = np.random.default_rng(4117)
    samples = []
    for task in ("arc", "gsm"):
        ix = [j for j, i in enumerate(ids) if i.startswith(task + "-")]
        samples.append(rng.choice(ix, (5000, len(ix)), replace=True))
    interval = np.quantile(np.median(delta[np.concatenate(samples, axis=1)], axis=1), [0.025, 0.975])
    return dict(
        left="/".join(left),
        right="/".join(right),
        n=len(ids),
        right_smaller=int(sum(delta < 0)),
        median_change_pp=np.median(delta),
        low_pp=interval[0],
        high_pp=interval[1],
    )


def summarize(model, arm, group, R, subset):
    rows = [v for k, v in group.items() if subset == "all" or k.startswith(subset + "-")]
    med = lambda f: float(np.median([f(r) for r in rows]))
    moved = lambda r, d, k: r["movement"][str(d)][k]
    letters = [r for r in rows if r["gold"] is not None and len(r["letter_ids"]) == 4]
    arc_correct = lambda d: sum(
        np.argmax(r["readout"][str(d)]["letters_logp"]) == r["gold"] for r in letters
    )
    return dict(
        model=model,
        arm=arm,
        subset=subset,
        n=len(rows),
        reference_depth=R,
        ref_move_pct=100 * med(lambda r: moved(r, R, 0)),
        late_move_pct=100 * med(late),
        stable_4=sum(all(moved(r, d, 0) < 0.05 for d in range(29, 33)) for r in rows),
        final_step_relative_first_pct=100 * med(lambda r: moved(r, 32, 1)),
        final_norm_over_first=med(lambda r: moved(r, 32, 2)),
        late_direction_pct=100 * med(lambda r: late(r, 3)),
        net_24to32_pct=100 * med(lambda r: moved(r, 32, 4)),
        top_changed=sum(
            r["readout"][str(d)]["top"] != r["readout"][str(d - 1)]["top"]
            for r in rows
            for d in range(29, 33)
        ),
        top_comparisons=4 * len(rows),
        arc_scored=len(letters),
        arc_correct_reference=arc_correct(R),
        arc_correct_32=arc_correct(32),
    )


def write_csv(name, rows):
    with (BASE / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def plot(groups):
    font = next(f for f in font_manager.findSystemFonts() if "NotoSansCJK-Regular" in f)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    panels = [
        ("全网络循环 · 64 题", "ifm-ouro", "ifm-ouro-raw-injection"),
        ("中间层循环 · 64 题", "ifm-middle", "ifm-middle-prelude-injection"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.3, 4.3), layout="constrained")

    def line(ax, m, arm, label, color, style="-"):
        depths = range(2, 33)
        med = [
            100 * np.median([r["movement"][str(d)][0] for r in groups[m, arm].values()]) for d in depths
        ]
        ax.plot(depths, med, label=label, color=color, linestyle=style, linewidth=2)

    for ax, (title, plain, inj) in zip(axes, panels):
        line(ax, plain, "native", "训练时只传上一轮", "#3c62a1")
        line(ax, inj, "native", "训练时加入原文并衰减旧状态", "#ce6431")
        line(ax, inj, "no_input", "同一份权重，移除原文项", "#42816b", "--")
        line(ax, inj, "no_decay", "同一份权重，取消旧状态衰减", "#875692", ":")
        R = 4 if plain == "ifm-ouro" else 8
        ax.axvline(R, color="#999999", ls=":", lw=1)
        ax.set_title(title, loc="left")
    for m, color, label in [
        ("inkling-2-mini", "#ce6431", "Inkling 固定版"),
        ("tml-d24-varloop-research", "#875692", "Inkling 变轮版"),
        ("ouro-1.4b", "#3c62a1", "Ouro-1.4B"),
        ("ouro-2.6b", "#4c9fa9", "Ouro-2.6B"),
        ("huginn-0125", "#42816b", "Huginn-0125"),
    ]:
        line(axes[2], m, "native", label, color)
    axes[2].set_title("原发布权重正常运行 · 32 题", loc="left")
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlabel("刚完成的循环轮数")
        ax.set_xlim(1, 33)
        ax.set_xticks([2, 4, 8, 16, 24, 32])
        ax.grid(axis="y", alpha=0.22)
        ax.legend(fontsize=8, frameon=False)
        ax.set_ylabel("整段题文相邻两轮的位移（%，题目中位数）")
    fig.savefig(BASE / "paths.png", dpi=170)
    plt.close(fig)


def long_summary():
    table = []
    for path in sorted((BASE / "long").glob("*.json")):
        obj = json.loads(path.read_text())
        assert obj["metadata"]["native_max_logit_error"] == 0 and len(obj["rows"]) == 64
        for last in (32, 64, 96):
            cols = [
                "lag1_pct",
                "lag2_pct",
                "lag4_pct",
                "lag8_pct",
                "norm_over_first",
                "step_over_first_pct",
                "adjacent_step_cosine",
            ]
            vals = np.array(
                [[r["movement"][str(i)] for i in range(last - 3, last + 1)] for r in obj["rows"]]
            )
            med = np.median(vals.mean(axis=1), axis=0) * [100, 100, 100, 100, 1, 100, 1]
            table.append(
                dict(
                    model=path.stem,
                    end_round=last,
                    n=len(obj["rows"]),
                    **dict(zip(cols, med, strict=True))
                )
            )
    if table:
        write_csv("long.csv", table)


def precision_summary():
    table = []
    for path in sorted((BASE / "fp32").glob("*.json")):
        obj = json.loads(path.read_text())
        assert len(obj["rows"]) == 16 and obj["metadata"]["native_max_logit_error"] == 0
        native = json.loads((BASE / "long" / path.name).read_text())
        reference = {r["id"]: r for r in native["rows"]}
        for last in (32, 96):
            rows = obj["rows"]

            def metric(r):
                return 100 * np.mean([r["movement"][str(i)][0] for i in range(last - 3, last + 1)])

            pairs = [(metric(reference[r["id"]]), metric(r)) for r in rows]
            a, b = np.median(pairs, axis=0)
            table.append(dict(model=path.stem, end_round=last, n=len(rows), bf16_pct=a, fp32_pct=b))
    if table:
        write_csv("precision.csv", table)


def score_continuations():
    runs = {}
    records = []
    effects = []
    for p in sorted((BASE / "continuation").glob("*.json")):
        o = json.loads(p.read_text())
        key = (o["model"], o["corpus"], o["disjoint_sample"])
        ids = sorted(o["after"])
        assert len(ids) == 64 and len(o["loss_gradnorm"]) == o["steps"]
        baseline = np.array([o["baseline"][i] for i in ids]) * 100
        after = np.array([o["after"][i] for i in ids]) * 100
        change = after - baseline
        runs[key] = (after, o["window_sha256"])
        records.append(
            dict(
                model=key[0],
                corpus=key[1],
                sample=key[2],
                n=len(ids),
                training_targets=o["steps"] * o["targets_per_step"],
                baseline_pct=np.median(baseline),
                after_pct=np.median(after),
                paired_change_pp=np.median(change),
            )
        )
    for rep in (0, 1):
        models = ("middle", "middle-prelude-injection")
        if not all((m, d, rep) in runs for m in models for d in ("math", "wiki")):
            continue
        for d in ("math", "wiki"):
            assert runs[models[0], d, rep][1] == runs[models[1], d, rep][1]
        delta = [runs[m, "math", rep][0] - runs[m, "wiki", rep][0] for m in models]
        for m, v in zip((*models, "interaction"), [*delta, delta[1] - delta[0]], strict=True):
            effects.append(
                dict(
                    sample=rep,
                    comparison=m,
                    math_minus_wiki_pp=np.median(v),
                    median_absolute_pp=np.median(abs(v)),
                    positive_count=int((v > 0).sum()),
                    n=len(v),
                )
            )
    within_domain = []
    for model in ("middle", "middle-prelude-injection"):
        for domain in ("math", "wiki"):
            if all((model, domain, r) in runs for r in (0, 1)):
                a, ah = runs[model, domain, 0]
                b, bh = runs[model, domain, 1]
                assert ah != bh
                within_domain.append(
                    dict(
                        model=model,
                        domain=domain,
                        median_abs_pp=np.median(abs(b - a)),
                        median_signed_pp=np.median(b - a),
                    )
                )
    if within_domain:
        write_csv("within_corpus.csv", within_domain)
    replays = []
    for p in sorted((BASE / "continuation/replay").glob("*.json")):
        replay = json.loads(p.read_text())
        orig = json.loads((p.parent.parent / p.name).read_text())
        assert replay["window_sha256"] == orig["window_sha256"]
        diff = np.array([abs(replay["after"][i] - v) * 100 for i, v in orig["after"].items()])
        replays.append(
            dict(
                model=orig["model"],
                corpus=orig["corpus"],
                sample=orig["disjoint_sample"],
                max_abs_pp=diff.max(),
                median_abs_pp=np.median(diff),
            )
        )
    if replays:
        write_csv("replay.csv", replays)
    if records:
        write_csv("continuation.csv", records)
    if effects:
        write_csv("corpus_effects.csv", effects)


def main():
    long_summary()
    precision_summary()
    score_continuations()
    groups, summary, pairs = {}, [], []
    for path in sorted(BASE.glob("*.json")):
        obj = json.loads(path.read_text())
        if isinstance(obj, dict):
            rows = obj["rows"]
            R = obj["metadata"]["native_depth"]
            assert obj["metadata"]["native_max_logit_error"] == 0
        else:
            rows = obj
            R = ORIGINAL[path.stem]
        n = 64 if path.stem.startswith("ifm-") else 32
        for arm in dict.fromkeys(r["arm"] for r in rows):
            group = {r["id"]: r for r in rows if r["arm"] == arm}
            assert len(group) == n and all(len(r["movement"]) == 31 for r in group.values())
            groups[path.stem, arm] = group
            for subset in ("all", "arc", "gsm"):
                summary.append(summarize(path.stem, arm, group, R, subset))
            if arm != "native":
                pairs.append(compare(groups, (path.stem, "native"), (path.stem, arm)))
        if "scrambled10" in {r["arm"] for r in rows}:
            for strength in ["10", "100"]:
                pairs.append(
                    compare(groups, (path.stem, "scrambled" + strength), (path.stem, "text" + strength))
                )
    for a, b in PAIRS:
        if (a, "native") in groups and (b, "native") in groups:
            pairs.append(compare(groups, (a, "native"), (b, "native")))
    write_csv("summary.csv", summary)
    write_csv("paired.csv", pairs)
    if all((m, "native") in groups for m in list(ORIGINAL) + [f for p in PAIRS[:3] for f in p]):
        plot(groups)


if __name__ == "__main__":
    main()
