"""Render verified model summaries as each complete stage becomes available."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results/section5_grid"


def report():
    progress = pd.read_csv(ROOT / "progress.csv")
    lines = [
        "# 第五节正式测量结果",
        "",
        "模型读题面和已有参考文字，预测参考文字中实际出现的下一个片段。全篇逐位置评分，不采样生成。下表每份权重都使用全部 20,965 条文字。将每层的新表示减去原表示，所得向量与原表示的余弦代表该层的写入方向。每条文字先对位置平均，再让文字等权。",
        "",
        "| 权重 | 层执行总数 | 写入由负转正的执行序号 | 轮内层号解释的写入方向差异（95% 区间） |",
        "|---|---:|---|---:|",
    ]
    for name in progress.model:
        folder = ROOT / "summary" / name
        if not (folder / "transition.csv").exists():
            continue
        s = pd.read_csv(folder / "shares.csv")
        t = pd.read_csv(folder / "transition.csv")
        s = s[
            (s.measure == "write_cos")
            & (s.subset == "all")
            & (s.scope == "all")
            & (s.scale == "native")
            & (s.component == "layer")
        ]
        if len(s) != 1 or s.iloc[0].texts != 20965:
            continue
        s = s.iloc[0]
        q = t[
            (t.measure == "write_cos")
            & (t.subset == "all")
            & t.statistic.str.startswith("crossing_")
        ]
        c = pd.read_csv(folder / "cells.csv")
        n = len(c[(c.measure == "write_cos") & (c.subset == "all")])
        pos = "、".join(str(round(p * n)) for p in q.value) if len(q) else "无"
        lines.append(
            f"| {name} | {n} | {pos} | {100 * s.value:.1f}%（{100 * s.low:.1f}%–{100 * s.high:.1f}%） |"
        )
    lines += [
        "",
        "普通 LLM 按执行顺序切为四个等长段，层号是段内层号。循环模型的份额只在共享层内计算。转正序号包括循环前后的层。95% 区间按整条文字配对重抽 2,000 次。逐格均值与分界点在各模型的统计表内。",
        "",
        "## 跳过对后文的影响",
        "",
        "只在前段执行指定层时跳过它，后段照常预测。下表取每格造成的后段损失增加，负值按零计，报告沿执行顺序累积达到总量 90% 的位置。逐格全位置跳过也单列后段得分，因而三种条件可以配对比较。",
    ]
    nskip = 0
    for name in progress.model:
        folder = ROOT / "summary" / name
        if not (folder / "columns.csv").exists():
            continue
        t = pd.read_csv(folder / "transition.csv")
        q = t[
            (t.subset == "scored")
            & (t.measure == "skip_front")
            & (t.statistic == "cumulative_0.90")
        ]
        if len(q) != 1:
            continue
        r = q.iloc[0]
        if not nskip:
            lines += [
                "",
                "| 权重 | 拆分跳过文字数 | 达到 90% 的相对执行深度（95% 区间） |",
                "|---|---:|---:|",
            ]
        lines.append(
            f"| {name} | {r.texts} | {r.value:.3f}（{r.low:.3f}–{r.high:.3f}） |"
        )
        nskip += 1
    if not nskip:
        lines += [
            "",
            "正式跳过子集仍在计算。[逐模型已完成文字数及目标数](progress.csv)",
        ]
    if (ROOT / "summary/later_text_zh.md").exists():
        lines += ["", "[十个模型在同一批后段文字上的逐轮逐层对照](summary/later_text_zh.md)"]
    if (ROOT / "figures/section5_depth.pdf").exists():
        lines += [
            "",
            "[轮内与轮间分工主图](figures/section5_grid.pdf) · [前后段跳过辅图](figures/section5_depth.pdf)",
        ]
    if (ROOT / "summary/agreement.csv").exists():
        lines += [
            "",
            "[逐层曲线比较](summary/profiles.csv) · [共同可评分单元上的模型间一致性](summary/agreement.csv)",
        ]
    lines += ["", "[语料、测量定义与复算方法](README.md) · [逐模型完整表格](summary)"]
    dst = ROOT / "RESULTS_zh.md"
    body = "\n".join(lines) + "\n"
    if not dst.exists() or dst.read_text() != body:
        temp = dst.with_suffix(".tmp")
        temp.write_text(body)
        temp.replace(dst)


if __name__ == "__main__":
    report()
