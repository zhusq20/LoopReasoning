"""Compare formal skip effects on the same clean reference units in all ten checkpoints."""

import argparse
import gzip
import hashlib
import io
import json
import sqlite3
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

from section5_grid_later_text import collect_text, summarize
from section5_grid_stats import OUT, NATIVE
from section5_grid_summary import decompose, interval, resamples, unit_labels

PLAIN = ("SmolLM2-1.7B", "Qwen3-1.7B-Base", "Qwen3-4B-Base")
MODELS = (*NATIVE, *PLAIN)
SOURCE_LIMIT = {"GSM8K": 2048, "WikiText": 2048, "2Wiki": 1024, "MuSiQue": 1024}


def write_comparison(dest, parts, diffs):
    layers = (
        parts[parts.first_round == 1].pivot(
            index="model", columns="component", values="value"
        )
        * 100
    )
    refs = layers.loc[list(PLAIN)]
    repeat = parts[
        (parts.first_round == 2) & (parts.component == "interaction")
    ].set_index("model")
    n = parts.iloc[0]
    lines = [
        "# 同一批原文上的逐轮逐层跳过",
        "",
        f"十份权重共同完成了 {int(n.common_texts):,} 条正式跳过文字。其中 {int(n.texts):,} 条含有十份权重都能评分的单元，共 {int(n.clean_units):,} 个。单元是原文中的词、数或标点。模型读题面或已有正文，预测原文接下来的 token（模型一次处理的文字片段，可短至一个数字或一个词的一部分）。各轮都读原文，每次只让指定的一次层执行保留原输入，再从末轮预测计算原文的损失。每个单元的损失是其所含各 token 的负对数概率之和。先对每条文字中的共同单元取平均，再让各条文字等权。",
        "",
        "表中前三列表示所有格子平均损失增量的差异有多少可归于层号、轮次和两者的交互，分母是该模型格子间的总平方差。交互大说明一个层的跳过代价如何随轮次变化，与其他层不同。普通模型顺序切成四段，层号指段内位置。末列在去掉首轮或首段后重新计算分母。Dory 只有两轮，去掉首轮后无法计算交互。",
        "",
        "| 权重 | 层号（%） | 轮次或深度段（%） | 交互（%） | 去掉首轮或首段后的交互（%） |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in MODELS:
        row = layers.loc[name]
        later = (
            f"{100 * repeat.loc[name, 'value']:.1f}" if name in repeat.index else "—"
        )
        lines.append(
            f"| {name} | {row.layer:.1f} | {row.loop:.1f} | {row.interaction:.1f} | {later} |"
        )
    comparisons = diffs[(diffs.first_round == 1) & (diffs.component == "interaction")]
    lines += [
        "",
        f"三份普通 LLM 的交互占 {refs.interaction.min():.1f}% 至 {refs.interaction.max():.1f}%。下表把每份循环模型的交互份额减去每份普通模型的交互份额，单位为百分点。括号内是对共同文字配对重抽 2,000 次的 95% 区间。区间只反映文字抽样的不确定性。",
        "",
        "| 循环模型 | 相对 SmolLM2-1.7B | 相对 Qwen3-1.7B-Base | 相对 Qwen3-4B-Base |",
        "|---|---:|---:|---:|",
    ]
    for name in NATIVE:
        compared = comparisons[comparisons.model == name].set_index("reference")
        cells = [
            f"{r.value:+.1f}（{r.low:+.1f} 至 {r.high:+.1f}）"
            for r in compared.loc[list(PLAIN)].itertuples()
        ]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines += [
        "",
        "份额衡量分工的形状。要看一次跳过实际使原文更难预测多少，可以查看各轮按层平均的损失增量，单位为 nat。三份普通 LLM 与循环模型的训练语料、训练方法和规模有所不同，比较只能描述这些权重的差异。",
        "",
        "[各轮损失增量与区间](matched_round_loss_nat.csv) · [三项份额与区间](matched_role_shares.csv) · [与三份普通模型的全部配对差值与区间](matched_role_differences_pp.csv)",
    ]
    (dest / "matched_roles_zh.md").write_text("\n".join(lines) + "\n")


def open_completed(root, name, stack, corpus_sha):
    p = root / (name + ".db")
    with p.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    assert (root / (p.name + ".sha256")).read_text().split() == [
        digest.hexdigest(),
        p.name,
    ]
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    stack.callback(con.close)
    meta = json.loads(con.execute("SELECT payload FROM metadata").fetchone()[0])
    assert (
        meta["mode"] == "skip"
        and meta["model"] == name
        and meta["corpus"] == corpus_sha
    )
    assert not any(
        meta.get(k) for k in ("pilot", "fp32", "alternate", "delta", "audit_texts")
    )
    timing = json.loads((OUT / "checks" / (name + "-timing.json")).read_text())
    assert all(meta[k] == timing[k] for k in ("skip_fraction", "split_fraction"))
    core = [
        (r, layer)
        for stage, r, _, layer in meta["grid"]
        if stage in ("loop", "segment")
    ]
    count = NATIVE.get(name, 4)
    width = len(core) // count
    assert core == [
        (r, layer) for r in range(1, count + 1) for layer in range(1, width + 1)
    ]
    expected = {
        (s, i)
        for s, limit in SOURCE_LIMIT.items()
        for i in range(int(limit * meta["skip_fraction"]))
    }
    keys = set(con.execute("SELECT dataset,idx FROM records"))
    assert expected == keys
    return con, meta, keys


def run(root, dest, draws=2000, *, names=MODELS, loader=open_completed, write_notes=True, references=PLAIN):
    grids = {}
    means = {name: [] for name in names}
    later_means = {name: [] for name in names}
    later_grids = {}
    planned, used = Counter(), Counter()
    later_units = 0
    with gzip.open(OUT / "corpus/texts.jsonl.gz", "rt") as src:
        back_masks = {
            (row["dataset"], row["index"]): unit_labels(row)[1]
            for line in src
            if (row := json.loads(line))["split_skip"]
        }
    common_units = 0
    with ExitStack() as stack:
        sha = json.loads((OUT / "corpus/manifest.json").read_text())["sha256"]
        models = {name: loader(root, name, stack, sha) for name in names}
        keys = sorted(set.intersection(*(v[2] for v in models.values())))
        for ds, idx in keys:
            per_model = {}
            front = {}
            for name, (con, meta, _) in models.items():
                grid = meta["grid"]
                core = np.array([g[0] in ("loop", "segment") for g in grid])
                grids[name] = len({g[1] for g in grid if g[0] in ("loop", "segment")})
                (blob,) = con.execute(
                    "SELECT payload FROM records WHERE dataset=? AND idx=?", (ds, idx)
                ).fetchone()
                with np.load(io.BytesIO(blob)) as data:
                    ids, effects = data["unit_ids"], data["all"]
                    assert np.all(ids[1:] > ids[:-1])
                    width = int(core.sum()) // grids[name]
                    assert effects.shape == (len(grid) + width, len(ids))
                    assert np.isfinite(effects).all()
                    for arm in ("front", "back"):
                        required = (
                            idx
                            < SOURCE_LIMIT[ds]
                            * meta["skip_fraction"]
                            * meta["split_fraction"]
                        )
                        assert (arm in data) == required
                        if required:
                            assert (
                                data[arm].shape == (len(grid), len(ids))
                                and np.isfinite(data[arm]).all()
                            )
                    if required:
                        front[name] = (ids, data["front"][core])
                        later_grids[name] = grid
                    per_model[name] = (ids, effects[: len(grid)][core])
            if len(front) == len(names):
                planned[ds] += 1
                n_units = collect_text(front, back_masks[ds, idx], later_means)
                later_units += n_units
                if n_units:
                    used[ds] += 1
            common = set.intersection(*(set(ids) for ids, _ in per_model.values()))
            if not common:
                continue
            common_units += len(common)
            selected = sorted(common)
            for name, (ids, v) in per_model.items():
                means[name].append(v[:, np.searchsorted(ids, selected)].mean(1))
    parts, diffs, boot_shares, rounds = [], [], {}, []
    for name, vals in means.items():
        # Identical text order, weights, and random seed for every model.
        sample = np.stack(list(resamples(np.stack(vals), draws))).reshape(
            draws + 1, grids[name], -1
        )
        # Keep the size and sign of the intervention in the original loss units.
        # For ordinary models each row is one of the four consecutive segments.
        for r, effect in enumerate(sample.mean(axis=2).T, start=1):
            rounds.append(
                dict(
                    model=name, round_or_segment=r, texts=len(vals), **interval(effect)
                )
            )
        for start in (0, 1):
            if sample.shape[1] - start < 2:
                continue
            arr = decompose(sample[:, start:])
            boot_shares[name, start] = arr
            for j, k in enumerate(("layer", "loop", "interaction")):
                parts.append(
                    dict(
                        model=name,
                        first_round=start + 1,
                        component=k,
                        texts=len(vals),
                        common_texts=len(keys),
                        clean_units=common_units,
                        **interval(arr[:, j]),
                    )
                )
    for (name, first), v in boot_shares.items():
        if name in references:
            continue
        for ref in references:
            if ref not in names:
                continue
            for j, k in enumerate(("layer", "loop", "interaction")):
                diffs.append(
                    dict(
                        model=name,
                        reference=ref,
                        first_round=first + 1,
                        component=k,
                        **interval(100 * (v[:, j] - boot_shares[ref, first][:, j])),
                    )
                )
    dest.mkdir(exist_ok=True, parents=True)
    parts = pd.DataFrame(parts)
    diffs = pd.DataFrame(diffs)
    parts.to_csv(dest / "matched_role_shares.csv", index=False)
    diffs.to_csv(dest / "matched_role_differences_pp.csv", index=False)
    pd.DataFrame(rounds).to_csv(dest / "matched_round_loss_nat.csv", index=False)
    assert planned == {
        ds: int(
            min(
                limit * meta["skip_fraction"] * meta["split_fraction"]
                for _, meta, _ in models.values()
            )
        )
        for ds, limit in SOURCE_LIMIT.items()
    }
    summarize(dest, later_means, later_grids, planned, used, later_units, draws, PLAIN, write_notes=write_notes)
    if write_notes:
        write_comparison(dest, parts, diffs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    p.add_argument("--out", type=Path, default=OUT / "summary")
    a = p.parse_args()
    run(a.archives, a.out)
