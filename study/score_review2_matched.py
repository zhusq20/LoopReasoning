"""Compare complete-number probabilities on the question and all matched donors."""

import gzip
import json
import math

import pandas as pd

from score_review2 import (
    LABELS,
    bootstrap,
    interval,
    math_questions,
    read_run,
    save,
    table,
)
from score_review2_pass_c import ROOT, groups, load


def cases(name):
    questions = math_questions()
    strata = groups(questions)
    beam = load(ROOT / f"{name}.jsonl.gz")
    greedy = read_run(name, "greedy")
    with gzip.open(ROOT / "matched" / f"{name}.json.gz", "rt") as f:
        logs = json.load(f)
    with gzip.open(ROOT / "depth" / f"{name}.json.gz", "rt") as f:
        depth = json.load(f)
    assert beam.keys() == logs.keys() == depth.keys() == questions.keys()
    for k, (_, gold, _, _) in questions.items():
        probabilities = {num: math.exp(v) for num, v in logs[k].items()}
        assert 0 < sum(probabilities.values()) <= 1 + 1e-6
        final = greedy[k][len(depth[k][gold]) - 1]
        answer = final["answer"] if final["how"] == "done" else None
        donors = [j for j in strata[k] if j != k]
        assert donors and len(donors) == len(set(donors))
        mass = sum(probabilities[n] for n in beam[k]["numbers"])
        assert 0 < mass <= 1
        item = dict(
            model=name,
            key=k,
            gold=gold,
            final=answer,
            donors=len(donors),
            corrected=answer == gold and greedy[k][0]["answer"] != gold,
            top5_mass=mass,
            independent_top5_sum=sum(map(math.exp, beam[k]["logp"])),
            depth_p=math.exp(depth[k][gold][0]),
        )
        for tag, num in (("gold", gold), ("final", answer)):
            if num is not None:
                item[tag + "_p"] = probabilities[num]
                item[tag + "_matched"] = sum(
                    math.exp(logs[j][num]) for j in donors
                ) / len(donors)
        yield item


def main():
    models = [name for name in LABELS if not name.startswith("Qwen")]
    frame = pd.DataFrame(x for name in models for x in cases(name))
    assert len(frame) == 4998 and not frame.duplicated(["model", "key"]).any()
    save(ROOT / "matched_cases.csv", frame)
    summary, blocks = [], []
    for metric, title, tag in [
        ("gold", "正确数值，全部问题", "gold"),
        ("full", "默认轮数写出的完整数值，包括写错的答案", "final"),
        ("full_corrected", "第一轮写错、默认轮数写对的题，目标为正确数值", "gold"),
    ]:
        cells = []
        for name, g in frame.groupby("model", sort=False):
            if metric == "full":
                g = g[g.final.notna()]
            elif metric == "full_corrected":
                g = g[g.corrected]
            a, b = g[tag + "_p"], g[tag + "_matched"]
            assert a.between(0, 1).all() and b.between(0, 1).all()
            diff = 100 * (a - b).to_numpy()
            ci = interval(bootstrap(diff, 121402, 5000), "pp")
            summary.append(
                dict(
                    model=name,
                    metric=metric,
                    n=len(g),
                    own=a.mean(),
                    matched=b.mean(),
                    net_pp=diff.mean(),
                    **ci,
                    higher=(a > b).sum(),
                )
            )
            cells.append(
                [
                    LABELS[name],
                    len(g),
                    f"{a.mean():.3%}",
                    f"{b.mean():.3%}",
                    f"{diff.mean():+.2f} [{ci['pp_lo']:+.2f}, {ci['pp_hi']:+.2f}]",
                    (a > b).sum(),
                ]
            )
        blocks.append(
            "## "
            + title
            + "\n\n"
            + table(
                [
                    "模型",
                    "题数",
                    "本题平均概率",
                    "匹配异题平均概率",
                    "配对差，百分点 [95% 区间]",
                    "本题更高的题数",
                ],
                cells,
            )
        )
    save(ROOT / "matched_summary.csv", summary)
    cells = []
    for name, g in frame.groupby("model", sort=False):
        cells.append(
            [
                LABELS[name],
                f"{g.top5_mass.mean():.2%}",
                f"{g.top5_mass.max():.4%}",
                f"{100 * (g.gold_p - g.depth_p).abs().mean():.3f}",
                (g.independent_top5_sum > 1).sum(),
                (g.top5_mass > 1).sum(),
            ]
        )
    blocks.append(
        "## 五个候选总共占多少概率？\n\n"
        + table(
            [
                "模型",
                "共用前缀后前五概率和均值",
                "最大值",
                "与逐轮复跑的首轮正确数值概率逐题绝对差均值，百分点",
                "原先求和超过 1 的题数",
                "共用前缀后超过 1 的题数",
            ],
            cells,
        )
    )
    note = ""
    for row in frame[frame.independent_top5_sum > 1].itertuples():
        note += f"{LABELS[row.model]}的 {row.key} 原来五项相加为 {row.independent_top5_sum:.3%}，共用前缀后为 {row.top5_mass:.3%}。"
    (ROOT / "matched.md").write_text(
        """# 第一次循环时，同一个数值在本题比在其他题上更可能出现吗？

模型读完数学题与作答前缀，接着预测数字。token 是模型一次处理的文字片段，可以短至一位数字。每个位置只运行一轮，全程不抽词。沿目标数值的标准分词把每个 token 的概率相乘，再乘以下一 token 不以数字开头的概率。正确数值和默认轮数下写出的完整数值均直接计分，不限于前五，也不按候选归一化。默认轮数作答和纠错分组来自原来每步选最高概率 token 的记录。

固定本题的目标数值，再算其他题给这个数值的概率。异题限于同一题库、正确数值位数相同、参考步骤数相同的其余题，四步及以上归为一组。逐题对异题取平均，再给接收题等权。匹配库固定，按接收题配对重抽 5,000 次。最后一列只统计本题概率严格较高的题。纠错组为条件统计，Parcae 仅 9 道纠错题。

"""
        + "\n\n".join(blocks)
        + "\n\n五个候选的集合沿用复跑排名，含错误数值。不同批次下，同一前缀的分数可能不同，独立打分后直接相加可能超过 1。"
        + note
        + "这里对同一道题的每个不同数字前缀只做一次预测，所有后续分支共用该分布，再把五个互斥数值的概率相加。整个过程未截断或重归一化概率。逐轮复跑单独给正确答案打分，两种计算使用的批次和读出位置有差别。\n\n[逐题结果](matched_cases.csv) · [概率对照表](matched_summary.csv) · [逐轮复跑](probability.md) · [核查方案](check_protocol.md)\n"
    )


if __name__ == "__main__":
    main()
