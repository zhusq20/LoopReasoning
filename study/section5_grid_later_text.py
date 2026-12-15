"""Measure how skipping the front of a text changes predictions on the back."""

from pathlib import Path

import numpy as np
import pandas as pd

from section5_grid_summary import interval, resamples


def collect_text(effects, back, means):
    """Take the same later-text units in every model before averaging by text."""
    common = np.flatnonzero(back)
    for ids, _ in effects.values():
        common = np.intersect1d(common, ids, assume_unique=True)
    if len(common):
        for name, (ids, grid) in effects.items():
            means[name].append(grid[:, np.searchsorted(ids, common)].mean(axis=1))
    return len(common)


def summarize(dest: Path, means, grids, source_texts, used, units, draws, plain, *, write_notes=True):
    cells, counts = [], []
    for name, rows in means.items():
        core = [g for g in grids[name] if g[0] in ("loop", "segment")]
        rounds = core[-1][1]
        sample = np.stack(list(resamples(np.stack(rows), draws))).reshape(
            draws + 1, rounds, -1
        )
        width = sample.shape[2]
        physical = np.array([g[2] + 1 for g in core]).reshape(rounds, width)
        if name not in plain:
            assert np.all(physical == physical[0])
        for layer in range(width):
            for r in range(rounds):
                v = sample[:, r, layer]
                diff = interval(v - sample[:, 0, layer])
                adj = interval(v - sample[:, max(0, r - 1), layer])
                cells.append(
                    dict(
                        model=name,
                        round_or_segment=r + 1,
                        layer_in_round=layer + 1,
                        physical_layer=physical[r, layer],
                        texts=len(rows),
                        later_units=units,
                        **interval(v),
                        difference_from_first=diff["value"],
                        difference_from_first_low=diff["low"],
                        difference_from_first_high=diff["high"],
                        difference_from_previous=adj["value"],
                        difference_from_previous_low=adj["low"],
                        difference_from_previous_high=adj["high"],
                    )
                )
        change = sample[:, -1] - sample[:, 0]
        ci = np.percentile(change[1:], [2.5, 97.5], axis=0)
        peaks = np.argmax(sample[0], axis=0) + 1
        avg = sample.mean(axis=2)
        delta = interval(avg[:, -1] - avg[:, 0])
        counts.append(
            dict(
                model=name,
                rounds=rounds,
                layers=width,
                first=avg[0, 0],
                last=avg[0, -1],
                difference=delta["value"],
                low=delta["low"],
                high=delta["high"],
                peak_first=int(sum(peaks == 1)),
                peak_between=int(sum((peaks > 1) & (peaks < rounds))),
                peak_last=int(sum(peaks == rounds)),
                increased=int(sum(ci[0] > 0)),
                decreased=int(sum(ci[1] < 0)),
                unresolved=int(sum((ci[0] <= 0) & (ci[1] >= 0))),
            )
        )
    table = pd.DataFrame(cells)
    table.to_csv(dest / "later_text_by_layer_round.csv", index=False)
    pd.DataFrame(counts).to_csv(dest / "later_text_models.csv", index=False)
    if not write_notes:
        return
    lines = [
        "# 在不同轮次跳过同一层，对后文预测有什么影响？",
        "",
        "模型读到题面或原文前缀后，预测参考文字中实际出现的下一个 token（模型一次处理的文字片段，可以短至一个数字或一个词的一部分）。每次只在前段跳过指定轮次的一层，后段的每一层都照常执行。各轮沿用同一段原文，按原文的概率计分，全程不抽词。下面比较干预后与正常运行时的后段损失之差。正值表示原文变得更难预测，负值表示更容易。",
        "",
        f"十个模型共有 {sum(source_texts.values()):,} 条做过前段跳过的文字，其中 {sum(used.values()):,} 条有十者均可评分的后段单元，共 {units:,} 个。每个单元是一个词、数或标点，其损失是内部各 token 的负对数概率之和。先在每条文字内按共同单元取平均，再让各条文字等权。各语料入选条数为 "
        + "、".join(f"{k} {used[k]}/{v}" for k, v in sorted(source_texts.items()))
        + "（有共同后段单元／做过前段跳过）。",
        "",
        "循环模型各轮复用同一组参数层，仅统计共享层。普通 LLM 按实际深度等分为四段，各段相同位置对应不同参数层。表中首末轮的损失增量均按层等权，末减首的 95% 区间用相同的整条文字配对重抽 2,000 次。单位为 nat／原文单元。",
        "",
        "| 模型 | 轮或段 × 层数 | 首轮或段 | 末轮或段 | 末减首（95% 区间） | 峰值层数（首／中／末） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in counts:
        lines.append(
            "| {model} | {rounds} × {layers} | {first:+.4f} | {last:+.4f} | {difference:+.4f}（{low:+.4f} 至 {high:+.4f}） | {peak_first}/{peak_between}/{peak_last} |".format(
                **row
            )
        )
    lines += [
        "",
        "峰值按同一轮内层号逐层计算，取后段损失增量最大的轮次，并列时取最早轮次。层数描述这批文本上的峰值分布。下面固定看各模型共享区或每段的第一层，列出同一位置随轮次的实际变化；32 轮模型节选首、次、中、末轮。普通模型列出的各段第一层具有不同参数。",
        "",
        "| 模型 | 对照的轮次或段号 | 第一层的后段损失增量（nat／单元） |",
        "|---|---|---|",
    ]
    for row in counts:
        sel = table[(table.model == row["model"]) & (table.layer_in_round == 1)]
        if len(sel) > 8:
            sel = sel[sel.round_or_segment.isin([1, 2, (len(sel) + 1) // 2, len(sel)])]
        lines.append(
            "| "
            + " | ".join(
                [
                    row["model"],
                    "、".join(map(str, sel.round_or_segment)),
                    " → ".join(f"{v:+.4f}" for v in sel.value),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "逐层表给出每格的带符号损失增量、相对首轮和相对上一轮的配对差，以及各自的 95% 区间。逐格区间只反映文本抽样的不确定性，未作多重比较校正。",
        "",
        "[完整逐轮逐层结果](later_text_by_layer_round.csv) · [十个模型的汇总](later_text_models.csv)",
    ]
    (dest / "later_text_zh.md").write_text("\n".join(lines) + "\n")
