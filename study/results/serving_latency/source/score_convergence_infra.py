"""Question-paired latency intervals and checkpoint-level convergence comparisons."""

import itertools
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = RES / "convergence_infra"
NAMES = {
    "dory1.0-4b-bf16": "Dory-4B",
    "parcae-770m": "Parcae-770M",
    "huginn-0125": "Huginn",
    "ouro-1.4b": "Ouro-1.4B",
    "ouro-2.6b": "Ouro-2.6B",
    "tml-d24-varloop-research": "Inkling 可变版",
    "inkling-2-mini": "Inkling 固定版",
}
PLOTNAMES = {
    **NAMES,
    "tml-d24-varloop-research": "Inkling variable",
    "inkling-2-mini": "Inkling fixed",
}
FAMILY = {
    m: (
        "Inkling"
        if m.startswith(("tml", "inkling"))
        else "Ouro" if m.startswith("ouro") else label
    )
    for m, label in NAMES.items()
}


def read(filename):
    return [json.loads(s) for s in (OUT / filename).read_text().splitlines()]


def band(x, y, ix):
    return np.quantile(
        np.asarray(x)[ix].sum(1) / np.asarray(y)[ix].sum(1), [0.025, 0.975]
    )


def summarize(name, rows, tag):
    n = len(rows)
    ix = np.random.default_rng(1203).integers(n, size=(5000, n))
    R, d = rows[0]["depth"], rows[0]["draft_depth"]
    vals = dict(model=name, setting=tag, n=n, R=R, d=d)
    for mode in ("ar", "spec"):
        for k in ("seconds", "prefill_s", "decode_s"):
            vals[mode + "_" + k] = np.mean([r[mode][k] for r in rows])
        vals[mode + "_eos"] = sum(r[mode]["eos_seen"] for r in rows)
    for x in rows:
        assert x["model"] == name and x["depth"] == R and x["draft_depth"] == d
        for mode in ("ar", "spec"):
            assert len(x[mode]["tokens"]) == 24
        assert x["spec"]["accepted"] <= x["spec"]["proposed"]
        assert all(
            s["positions"] == 23 and sum(s["match_by_position"]) == s["matches"]
            for s in x["shared"].values()
        )
    for key, label in [("seconds", "speed"), ("decode_s", "decode_speed")]:
        a, b = ([r[arm][key] for r in rows] for arm in ["ar", "spec"])
        vals[label] = sum(a) / sum(b)
        vals[label + "_lo"], vals[label + "_hi"] = band(a, b, ix)
    hits = np.array([r["spec"]["accepted"] for r in rows])
    tries = np.array([r["spec"]["proposed"] for r in rows])
    vals.update(
        hits=hits.sum(),
        proposed=tries.sum(),
        accept=100 * hits.sum() / tries.sum(),
        identical=sum(r["ar"]["tokens"] == r["spec"]["tokens"] for r in rows),
    )
    vals["accept_lo"], vals["accept_hi"] = 100 * band(hits, tries, ix)
    for k, lab in [(1, "first"), (d, "half"), (R, "last")]:
        a = np.array([r["shared"][str(k)]["matches"] / 23 for r in rows]) * 100
        vals["kv_" + lab] = a.mean()
        vals["kv_" + lab + "_lo"], vals["kv_" + lab + "_hi"] = np.quantile(
            a[ix].mean(1), [0.025, 0.975]
        )
    return vals


def complete_answers():
    old = json.loads((RES / "kv_rounds/protocol.json").read_text())["ids"]
    subsets = []
    for name in NAMES:
        if name == "huginn-0125":
            rows = read("huginn_answers0.jsonl") + read("huginn_answers1.jsonl")
            assert len(rows) == 128 and {r["id"] for r in rows} == set(old)
            for r in rows:
                for a in r["arms"]:
                    subsets.append(
                        dict(
                            model=name,
                            id=r["id"],
                            source=a["source"],
                            correct=int(a["correct"]),
                        )
                    )
        else:
            path = RES / "kv_rounds"
            if name != "ouro-2.6b":
                path = path / name
            src = pd.read_csv(path / "item_scores.csv")
            assert set(src.id) == set(old)
            subsets.extend(
                src.assign(model=name)[["model", "id", "source", "correct"]].to_dict(
                    "records"
                )
            )
    result = []
    for model, g in pd.DataFrame(subsets).groupby("model"):
        w = g.pivot(index="id", columns="source", values="correct").sort_index()
        assert len(w) == 128 and not w.isna().any().any()
        for source in w.columns:
            a, b = w[0], w[source]
            delta = (b - a).to_numpy()
            ix = np.random.default_rng(1203).integers(128, size=(5000, 128))
            lo, hi = 100 * np.quantile(delta[ix].mean(1), [0.025, 0.975])
            result.append(
                dict(
                    model=model,
                    source=source,
                    full_correct=a.sum(),
                    correct=b.sum(),
                    fixes=(delta == 1).sum(),
                    harms=(delta == -1).sum(),
                    delta=100 * delta.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    out = pd.DataFrame(result)
    out.to_csv(OUT / "complete_answers.csv", index=False)
    return out


def rho(x, y):
    return float(spearmanr(x, y).statistic)


def rank_test(x, y):
    u = rankdata(x)
    v = rankdata(y)
    u -= u.mean()
    v -= v.mean()
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    if norm == 0:
        return np.nan, np.nan
    value = np.dot(u, v) / norm
    all_r = np.dot(np.array(list(itertools.permutations(v))), u) / norm
    return value, np.mean(np.abs(all_r) >= abs(value) - 1e-12)


def support_measures(model, ids, sol_ids):
    physical = read("compact_" + model + ".jsonl")
    assert [x["id"] for x in physical] == ids
    assert all(
        len(x["full"]["agreement"]) == 23 and all(x["full"]["agreement"])
        for x in physical
    )
    assert all(x["reference_matches"] == 23 for x in physical)
    ix = np.random.default_rng(1203).integers(32, size=(5000, 32))
    t = np.array([r["full"]["time"] for r in physical])
    u = np.array([r["compact"]["time"] for r in physical])
    lo, hi = band(t, u, ix)
    v = dict(
        compact_speed=t.sum() / u.sum(),
        compact_lo=lo,
        compact_hi=hi,
        full_kv_mib=np.mean([r["full"]["kv_bytes"] for r in physical]) / 2**20,
        compact_kv_mib=np.mean([r["compact"]["kv_bytes"] for r in physical]) / 2**20,
        full_kv_s=t.mean(),
        compact_kv_s=u.mean(),
    )
    assert v["compact_kv_mib"] < v["full_kv_mib"]
    v["kv_savings_factor"] = v["full_kv_mib"] / v["compact_kv_mib"]
    long = []
    for f in sorted(OUT.glob("solutions_" + model + "_*.jsonl")):
        long.extend(read(f.name))
    assert len(long) == 16 and {r["id"] for r in long} == set(sol_ids)
    long.sort(key=lambda x: x["id"])
    ix = np.random.default_rng(1203).integers(16, size=(5000, 16))
    t = np.array([r["ar"]["seconds"] for r in long])
    u = np.array([r["spec"]["seconds"] for r in long])
    lo, hi = band(t, u, ix)
    v.update(
        long_speed=t.sum() / u.sum(),
        long_lo=lo,
        long_hi=hi,
        long_ar_s=t.mean(),
        long_spec_s=u.mean(),
        long_identical=sum(r["ar"]["tokens"] == r["spec"]["tokens"] for r in long),
    )
    for arm in ["ar", "spec"]:
        v["long_" + arm + "_correct"] = sum(r[arm]["correct"] for r in long)
        v["long_" + arm + "_cap"] = sum(r[arm]["reason"] == "limit" for r in long)
        v["long_" + arm + "_tokens"] = sum(len(r[arm]["tokens"]) for r in long)
    v["long_accept"] = (
        100
        * sum(r["spec"]["accepted"] for r in long)
        / sum(r["spec"]["proposed"] for r in long)
    )
    return v


def associations(both):
    rows = []
    design = {
        "native": [
            "kv_first",
            "kv_half",
            "kv_last",
            "quality_delta",
            "compact_speed",
            "kv_savings_factor",
            "long_speed",
            "native_first16_accept",
            "accept",
            "speed",
            "decode_speed",
        ],
        "two-pass": ["kv_half", "accept", "speed", "decode_speed"],
    }
    for setting, measures in design.items():
        data = both[both.setting == setting].copy()
        for pred in ["residual64", "residual_d", "residual_R"] + (
            ["local_move", "local_kv"] if setting == "native" else []
        ):
            for y in measures:
                val, p = rank_test(-data[pred], data[y])
                fam = data.groupby("family")[[pred, y]].mean()
                fam_r, fam_p = rank_test(-fam[pred], fam[y])
                leave = [
                    rho(-g[pred], g[y])
                    for f in fam.index
                    if len(g := data[data.family != f]) >= 3
                ]
                rows.append(
                    dict(
                        setting=setting,
                        predictor=pred,
                        measure=y,
                        rho=val,
                        exact_p=p,
                        five_family_rho=fam_r,
                        five_family_p=fam_p,
                        min_leave_family=min(leave),
                        max_leave_family=max(leave),
                    )
                )
    return pd.DataFrame(rows)


def figure(s, two):
    s = s.sort_values("residual64")
    two = two.set_index("model").loc[s.model]
    y = np.arange(len(s))
    fig, axs = plt.subplots(
        1, 4, figsize=(11.3, 3.65), layout="constrained", sharey=True
    )
    for ax in axs:
        ax.grid(axis="x", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    blue = "#1b647b"
    green = "#278775"
    red = "#aa5140"
    axs[0].scatter(s.residual64, y, c=blue, zorder=3)
    axs[0].set_xscale("log")
    axs[0].set_yticks(y, [PLOTNAMES[m] for m in s.model])
    axs[0].invert_yaxis()
    axs[0].set(xlabel="Step 64 → 65 (% of state norm)", title="Late state movement")
    for ax, (key, title, xlab) in zip(
        axs[1:],
        [
            ("kv_half", "Shared KV", "Same next token (%)"),
            ("accept", "Shallow proposals", "Accepted (%)"),
            ("speed", "Request speed", "AR time / speculative time"),
        ],
    ):
        values = s[key].to_numpy()
        ax.errorbar(
            values,
            y,
            xerr=[values - s[key + "_lo"], s[key + "_hi"] - values],
            fmt="o",
            color=blue,
            capsize=2,
        )
        ax.set(title=title, xlabel=xlab)
        if key == "speed":
            ax.axvline(1, color=red, lw=1, ls="--")
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"convergence_infra.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(8.9, 3.6), sharey=True, layout="constrained")
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
    axs[0].errorbar(
        s.quality_delta,
        y,
        xerr=[s.quality_delta - s.quality_lo, s.quality_hi - s.quality_delta],
        fmt="o",
        color=green,
        capsize=2,
    )
    axs[0].axvline(0, color="#555", lw=0.9)
    axs[0].set(
        xlabel="Accuracy change (percentage points)",
        title="Shared KV · 128 full solutions",
    )
    axs[0].set_yticks(y, [PLOTNAMES[m] for m in s.model])
    axs[0].invert_yaxis()
    for yy, (_, row) in enumerate(s.iterrows()):
        ax = axs[1]
        ax.plot(
            [row.native_first16_speed, two.loc[row.model, "speed"]],
            [yy, yy],
            color="#b5bcc0",
            zorder=1,
        )
    axs[1].scatter(
        s.native_first16_speed,
        y,
        c=blue,
        label="Native depths (same 16 questions)",
        zorder=2,
    )
    axs[1].scatter(
        two.speed,
        y,
        marker="s",
        facecolors="white",
        edgecolors=red,
        label="All at 1 → 2 (16 questions)",
        zorder=3,
    )
    axs[1].axvline(1, color="#555", ls="--", lw=0.9)
    axs[1].set(
        xlabel="AR time / speculative time", title="Shallow drafting · matched depth"
    )
    axs[1].legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.16), frameon=False, fontsize=8
    )
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"convergence_controls.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def physical_figure(s):
    s = s.sort_values("residual64")
    y = np.arange(len(s))
    fig, axs = plt.subplots(
        1, 3, figsize=(10.6, 3.5), sharey=True, layout="constrained"
    )
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
    ax = axs[0]
    for yy, (_, v) in enumerate(s.iterrows()):
        ax.plot([v.compact_kv_mib, v.full_kv_mib], [yy, yy], color="#bac1c5", zorder=1)
    ax.scatter(s.full_kv_mib, y, label="Full", color="#54697a", zorder=2)
    ax.scatter(
        s.compact_kv_mib,
        y,
        label="Shared",
        marker="s",
        facecolors="none",
        edgecolors="#b54f33",
        zorder=3,
    )
    ax.set_xscale("log")
    ax.set_xticks([60, 100, 200, 400, 800], ["60", "100", "200", "400", "800"])
    ax.set_title("Resident attention KV")
    ax.set_xlabel("MiB, input + 23 generated positions")
    ax.set_yticks(y, [PLOTNAMES[m] for m in s.model])
    ax.invert_yaxis()
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    for ax, key, lo, hi, title, xlab in [
        (
            axs[1],
            "compact_speed",
            "compact_lo",
            "compact_hi",
            "KV sharing alone",
            "Full time / shared time · fixed text",
        ),
        (
            axs[2],
            "long_speed",
            "long_lo",
            "long_hi",
            "Shallow drafting alone",
            "AR time / speculative time · solutions",
        ),
    ]:
        vals = s[key]
        ax.errorbar(
            vals,
            y,
            xerr=[vals - s[lo], s[hi] - vals],
            fmt="o",
            color="#1b647b",
            capsize=2,
        )
        ax.axvline(1, color="#ad513b", ls="--", lw=1)
        ax.set(title=title, xlabel=xlab)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"convergence_cost.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    protocol = json.loads((OUT / "protocol.json").read_text())
    native = protocol["target_depth"]
    residual = pd.read_csv(RES / "loop64_fixed_point/persistence.csv").set_index(
        "model"
    )
    old = json.loads((RES / "kv_rounds/protocol.json").read_text())["ids"]
    data = (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ids = random.Random(12032026).sample(
        [i for i in range(len(data)) if i not in old], 32
    )
    sol_ids = random.Random(12042026).sample(
        [i for i in range(len(data)) if i not in set(old + ids)], 16
    )
    answers = complete_answers()
    sub = []
    qdiags = []
    for model, R in native.items():
        raw = read(model + ".jsonl")
        two = raw[:16] if R == 2 else read("matched_" + model + ".jsonl")
        if [r["id"] for r in raw] != ids or [r["id"] for r in two] != ids[:16]:
            raise ValueError(model)
        assert [r["prompt_sha"] for r in two] == [r["prompt_sha"] for r in raw[:16]]
        g = pd.read_csv(OUT / ("geometry_" + model + ".csv"))
        assert (
            not g.duplicated(["id", "position"]).any()
            and set(g.id) == set(ids)
            and g.groupby("id").size().eq(23).all()
        )
        qstats = g.groupby("id").agg(
            state=("state_d_to_R", "median"), kv=("kv_rel", "median")
        )
        for i, group in g.groupby("id"):
            agree = group.deep_top == group.shallow_top
            qstats.loc[i, "same_draft"] = agree.mean()
            ordered = group.sort_values(["state_d_to_R", "position"])
            # Six smallest/largest movements out of the 23 generated input positions.
            by_move = (ordered.deep_top == ordered.shallow_top).to_numpy()
            qstats.loc[i, "low_move_same"] = by_move[:6].mean()
            qstats.loc[i, "high_move_same"] = by_move[-6:].mean()
            qstats.loc[i, "same_full_replay"] = np.mean(
                group.deep_top == group.incremental_top
            )
        qdiags.extend(qstats.reset_index().assign(model=model).to_dict("records"))
        for mode, rr in [("native", raw), ("two-pass", two)]:
            v = summarize(model, rr, mode)
            d = v["d"]
            v["family"] = FAMILY[model]
            p = residual.loc[model]
            v["residual64"] = p.median_step_64_to_65_pct
            v["stable"] = p.prompts_all_64_steps_below_1pct
            cur = []
            for path in sorted(
                (RES / "loop128_distance/prompts").glob(model + "_*.csv")
            ):
                track = pd.read_csv(path).set_index("pass")
                cur.append(
                    [
                        100
                        * track.loc[k + 1, "distance_from_previous"]
                        / track.loc[k, "state_norm"]
                        for k in (d, v["R"])
                    ]
                )
            assert len(cur) == 16
            v["residual_d"], v["residual_R"] = np.median(cur, axis=0)
            if mode == "native":
                v.update(support_measures(model, ids, sol_ids))
                v["native_first16_accept"] = 100 * sum(
                    r["spec"]["accepted"] for r in raw[:16]
                ) / sum(r["spec"]["proposed"] for r in raw[:16])
                v["native_first16_speed"] = sum(
                    r["ar"]["seconds"] for r in raw[:16]
                ) / sum(r["spec"]["seconds"] for r in raw[:16])
                v.update(
                    local_move=qstats.state.median(),
                    local_kv=qstats.kv.median(),
                    low_move_same=100 * qstats.low_move_same.mean(),
                    high_move_same=100 * qstats.high_move_same.mean(),
                    dense_check=100 * qstats.same_full_replay.mean(),
                    fixed_prefix_draft=100 * qstats.same_draft.mean(),
                    full_kib=g.full_kv_bytes.iloc[0] / 1024,
                    shared_kib=g.shared_kv_bytes.iloc[0] / 1024,
                )
                measured_saving = (v["full_kv_mib"] - v["compact_kv_mib"]) * 1024
                expected_saving = 23 * (v["full_kib"] - v["shared_kib"])
                assert np.isclose(measured_saving, expected_saving), (
                    model,
                    measured_saving,
                    expected_saving,
                )
                z = answers[(answers.model == model) & (answers.source == d)].iloc[0]
                v.update(
                    quality_delta=z.delta,
                    quality_lo=z.lo,
                    quality_hi=z.hi,
                    baseline_correct=z.full_correct,
                    shared_correct=z.correct,
                    fix=z.fixes,
                    harm=z.harms,
                )
            sub.append(v)
    both = pd.DataFrame(sub)
    both.to_csv(OUT / "summary.csv", index=False, float_format="%.8g")
    pd.DataFrame(qdiags).to_csv(
        OUT / "geometry_by_question.csv", index=False, float_format="%.8g"
    )
    associations(both).to_csv(OUT / "rank_tests.csv", index=False, float_format="%.8g")
    figure(both[both.setting == "native"], both[both.setting == "two-pass"])
    physical_figure(both[both.setting == "native"])


if __name__ == "__main__":
    main()
