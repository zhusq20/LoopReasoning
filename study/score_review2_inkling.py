"""Summarize paired Inkling Mini Base and post-trained checkpoint runs."""

import gzip
import json
import math
import re

import numpy as np
import pandas as pd

from score_review2 import OUT, bootstrap, interval, math_questions, save, table
from score_review2_pass_c import groups

ROOT = OUT / "inkling_base"
NAMES = {"base": "Base", "post": "后训练版"}


def read(variant, part):
    with gzip.open(ROOT / f"{variant}_{part}.json.gz", "rt") as f:
        return json.load(f)


def estimate(x, seed=121402, n=5000):
    v = np.asarray(x, dtype=float)
    assert len(v) and np.isfinite(v).all()
    return dict(n=len(v), mean=v.mean(), **interval(bootstrap(v, seed, n), "mean"))


def display(row, multiplier=1, precision=2):
    a, b, c = (row[k] * multiplier for k in ("mean", "mean_lo", "mean_hi"))
    return f"{a:+.{precision}f} [{b:+.{precision}f}, {c:+.{precision}f}]"


def depth(key, raw, info):
    meta = raw["metadata"]
    assert (
        meta["revision"] == info["revision"]
        and meta["repo"] == info["repo"]
        and max(meta["max_error"]) < 1e-4
    )
    questions = math_questions()
    assert (
        questions.keys()
        == raw["depth"].keys()
        == raw["greedy"].keys()
        == raw["first"].keys()
    )
    rows = []
    for k, (ds, gold, _, _) in questions.items():
        logs = raw["depth"][k][gold]
        assert len(logs) == len(raw["greedy"][k]) == len(raw["first"][k]) == 3
        row = dict(variant=key, key=k, dataset=ds, gold=gold)
        for j, (lp, ans) in enumerate(zip(logs, raw["greedy"][k], strict=True), 1):
            assert np.isfinite(lp) and lp <= 0
            valid = ans["how"] == "done"
            row[f"p{j}"] = math.exp(lp)
            row[f"logp{j}"] = lp
            row[f"answer{j}"] = ans["answer"] if valid else None
            row[f"status{j}"] = ans["how"]
            row[f"correct{j}"] = ans["answer"] == gold and valid
        row["corrected"] = not row["correct1"] and row["correct3"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("key")


def summarize_depth(frames):
    assert frames["base"].index.equals(frames["post"].index)
    save(ROOT / "math_cases.csv", pd.concat(frames.values()).reset_index())
    results = []
    for variant, g in frames.items():
        for subset, chunk in [
            ("all", g),
            ("corrected", g[g.corrected]),
            *g.groupby("dataset"),
        ]:
            if not len(chunk):
                continue
            for i in (1, 2, 3):
                p = chunk[f"p{i}"]
                vals = estimate(p)
                accuracy = estimate(chunk[f"correct{i}"])
                results.append(
                    dict(
                        variant=variant,
                        subset=subset,
                        loop=i,
                        **vals,
                        median=p.median(),
                        mean_nll=-chunk[f"logp{i}"].mean(),
                        correct=chunk[f"correct{i}"].sum(),
                        accuracy=accuracy["mean"],
                        accuracy_lo=accuracy["mean_lo"],
                        accuracy_hi=accuracy["mean_hi"],
                        corrected_from_1=(~chunk.correct1 & chunk[f"correct{i}"]).sum(),
                        lost_from_1=(chunk.correct1 & ~chunk[f"correct{i}"]).sum(),
                        valid=chunk[f"answer{i}"].notna().sum(),
                        higher_than_1=(p > chunk.p1).sum(),
                    )
                )
    save(ROOT / "depth.csv", results)
    base, post = frames["base"], frames["post"]
    contrast = []
    for label, values in [
        ("base_3_minus_1", base.p3 - base.p1),
        ("post_3_minus_1", post.p3 - post.p1),
        *((f"post_minus_base_{i}", post[f"p{i}"] - base[f"p{i}"]) for i in (1, 2, 3)),
        ("gain_difference", (post.p3 - post.p1) - (base.p3 - base.p1)),
    ]:
        contrast.append(dict(contrast=label, **estimate(100 * values)))
    for i in (1, 2, 3):
        difference = post[f"correct{i}"].astype(int) - base[f"correct{i}"].astype(int)
        contrast.append(
            dict(contrast=f"accuracy_post_minus_base_{i}", **estimate(100 * difference))
        )
    save(ROOT / "contrasts_pp.csv", contrast)
    cells = []
    for x in results:
        if x["subset"] == "all":
            cells.append(
                [
                    NAMES[x["variant"]],
                    x["loop"],
                    f"{x['mean']:.2%} [{x['mean_lo']:.2%}, {x['mean_hi']:.2%}]",
                    f"{x['median']:.2%}",
                    f"{x['mean_nll']:.3f}",
                    x["valid"],
                    x["correct"],
                    f"{x['correct'] / 714:.2%}",
                ]
            )
    chat = pd.read_csv(OUT / "beam_pass_c/depth_trajectories.csv")
    chat = chat[(chat.model == "inkling-2-mini") & (chat.subset == "all")].sort_values(
        "depth"
    )
    assert chat.depth.tolist() == [1, 2, 3]
    by_dataset = [
        [
            NAMES[r["variant"]],
            "全部" if r["subset"] == "all" else r["subset"],
            r["n"],
            r["higher_than_1"],
            r["corrected_from_1"],
            r["lost_from_1"],
        ]
        for r in results
        if r["loop"] == 3 and r["subset"] != "corrected"
    ]
    return (
        """## 相同纯文本提示下的正确数值概率

模型读完题面、只给最终数字的要求和 The answer is 提示后逐步预测数字。token 指模型一次处理的文字片段，可以短至一位数字。每个深度给定正确数值已经写出的部分，依次读取下一片段的概率，再乘上下一 token 不以数字开头的概率。按标准分词计分，不按候选归一化。每轮覆盖相同的 714 题。另让模型每步取最高概率的 token，最多写六个数字 token，未写完或没有写数的都按错计。

"""
        + table(
            [
                "版本",
                "轮数",
                "平均概率 [95% 区间]",
                "中位数",
                "平均负对数概率，nat/题",
                "写完数值 / 714",
                "答对 / 714",
                "答对率",
            ],
            cells,
        )
        + f"""

从第一轮到第三轮，完整正确数值的平均概率变化为 Base {display(contrast[0])} 个百分点，后训练版 {display(contrast[1])} 个百分点。两版增幅之差为 {display(contrast[5])} 个百分点，按后训练版减 Base 计算。区间按相同问题配对重抽 5,000 次。

此前后训练版在聊天模板下的三轮均值分别为 {"、".join(f"{p:.2%}" for p in chat.mean_p)}。这里保留该组作为提示格式参照。两个检查点都按相同纯文本重新推理，比较范围限于这组提示，不能分离各项后训练步骤的贡献。

[逐题作答和概率](math_cases.csv) · [逐轮统计](depth.csv) · [配对变化](contrasts_pp.csv) · [聊天模板记录](../beam_pass_c/probability.md)

### 第一轮与第三轮的逐题对照

下表按题库拆分作为补充描述。概率升高与实际答对分别计数。后两列以每步取最高概率 token 的作答为准。

"""
        + table(
            ["版本", "题库", "题数", "正确数值概率升高", "错变对", "对变错"], by_dataset
        )
    )


def compare_candidates(v, raw, frame):
    beam, logs = read(v, "beam"), read(v, "matched")
    questions = math_questions()
    strata = groups(questions)
    assert questions.keys() == beam.keys() == logs.keys()
    cases = []
    for k, x in frame.iterrows():
        donors = [j for j in strata[k] if j != k]
        early = raw["first"][k]
        best = beam[k]["numbers"]
        assert (
            best
            == sorted(
                beam[k]["pool"], key=lambda n: beam[k]["pool"][n][0], reverse=True
            )[:5]
        )
        assert len(set(best)) == 5
        cutoff = beam[k]["logp"][-1]
        gold_score = beam[k]["pool"].get(x.gold, (-math.inf,))[0]
        row = dict(
            variant=v,
            key=k,
            corrected=x.corrected,
            depth_p1=x.p1,
            depth_p3=x.p3,
            rank=best.index(x.gold) + 1 if x.gold in best else 6,
            top5_mass=sum(math.exp(logs[k][num]) for num in best),
            tie=beam[k]["tie"],
            gold_at_tie=beam[k]["tie"] and gold_score == cutoff,
            possible_miss=beam[k]["possible_miss"],
            first_hit=early[2][0] in early[0],
            first_control=np.mean([early[2][0] in raw["first"][j][0] for j in donors]),
        )
        assert 0 < row["top5_mass"] <= 1
        for target, num in (("gold", x.gold), ("final", x.answer3)):
            if pd.isna(num):
                continue
            row[target + "_hit"] = num in best
            row[target + "_control"] = np.mean(
                [num in beam[j]["numbers"] for j in donors]
            )
            row[target + "_p"] = math.exp(logs[k][num])
            row[target + "_p_control"] = np.mean(
                [math.exp(logs[j][num]) for j in donors]
            )
        cases.append(row)
    return pd.DataFrame(cases)


def summarize_candidates(cases):
    save(ROOT / "candidate_cases.csv", cases)
    summary, rank, probabilities, coverage, outside = [], [], [], [], []
    for v, g in cases.groupby("variant", sort=False):
        missed = g[g["rank"] == 6]
        outside.append(
            [
                NAMES[v],
                len(missed),
                f"{missed.depth_p1.mean():.2%}",
                f"{missed.depth_p3.mean():.2%}",
                f"{missed.corrected.sum()}/{g.corrected.sum()}",
            ]
        )
        rank.append(
            [
                NAMES[v],
                *[(g["rank"] == i).sum() for i in range(1, 7)],
                g.tie.sum(),
                g.gold_at_tie.sum(),
                g.possible_miss.sum(),
            ]
        )
        for mode, tag, h in [
            ("第三轮首选 token", "first", g),
            ("第三轮完整数值", "final", g[g.final_p.notna()]),
            ("正确数值", "gold", g),
            ("纠错题的正确数值", "gold", g[g.corrected]),
        ]:
            if not len(h):
                continue
            for statistic, own, ctrl, table_rows in [
                ("top5", "_hit", "_control", coverage),
                ("probability", "_p", "_p_control", probabilities),
            ]:
                if tag == "first" and statistic == "probability":
                    continue
                a, b = h[tag + own].astype(float), h[tag + ctrl]
                net = estimate(100 * (a - b))
                summary.append(
                    dict(
                        variant=v,
                        target=mode,
                        metric=statistic,
                        own=a.mean(),
                        control=b.mean(),
                        **net,
                    )
                )
                table_rows.append(
                    [
                        NAMES[v],
                        mode,
                        len(h),
                        f"{a.mean():.2%}",
                        f"{b.mean():.2%}",
                        display(net),
                    ]
                )
    save(ROOT / "candidate_summary.csv", summary)
    labels = [
        "版本",
        "目标",
        "题数",
        "本题",
        "匹配异题",
        "本题减异题，百分点 [95% 区间]",
    ]
    return (
        """## 第一轮的完整数值概率，与匹配异题比较

先固定目标数值，再算同一题库、参考答案位数相同、参考步数同组的其他题给这个数值的概率。每题先对该组其余题取平均，最后对本题等权。不同数值有相同前缀时共用相同分布。这里的分批方式与逐轮测量有差异。第三轮完整数值包括答错的数字，只统计写完数值的题。纠错题指第一轮答错、第三轮答对的题。这一组按各版本自己的作答选择，两版包含的题目可不同。

"""
        + table(labels, probabilities)
        + """

## 首轮前五覆盖率

在完整数值上，首轮先自由搜索，再按标准分词重新计分，近似取前五。首选 token 一项单独比较第三轮首选 token 是否在第一轮的前五个 token 中。

"""
        + table(labels, coverage)
        + """

## 714 题的首轮正确数值名次

"""
        + table(
            [
                "版本",
                "第一",
                "第二",
                "第三",
                "第四",
                "第五",
                "五名外",
                "第五和第六同分",
                "其中含正确数值",
                "剪枝上界达到第五名",
            ],
            rank,
        )
        + """

末三列为搜索诊断，可能重叠。第五和第六名同分时沿用提名顺序。前五外的题在逐题 CSV 中的名次记为 6。完整概率表包含排名在前五外的目标。

### 首轮正确答案没有进入前五的题

按首轮近似排名事后分组。前三个数字列只看未进入前五的题，最后一列的分母是该版本所有从错变对的题。正确数值的概率由逐轮复跑直接计分。首轮未进入前五无法确定模型何时开始计算正确数值。

"""
        + table(
            [
                "版本",
                "前五外题数",
                "首轮平均概率",
                "第三轮平均概率",
                "前五外的纠错题 / 全部纠错题",
            ],
            outside,
        )
        + "\n\n[覆盖率及匹配异题统计](candidate_summary.csv) · [逐题结果](candidate_cases.csv)"
    )


def stability():
    names = {**NAMES, "Qwen3-1.7B-Base": "Qwen3-1.7B", "Qwen3-4B-Base": "Qwen3-4B"}
    selection = (
        pd.read_csv(OUT / "stability/tml-d24-varloop-research.csv")
        .set_index(["dataset", "index"])
        .sort_index()
    )
    assert len(selection) == 768 and selection.index.is_unique
    rows, cells, pairs, matched = [], [], [], {}
    for name, label in names.items():
        path = (
            ROOT / f"{name}_stability.csv"
            if name in NAMES
            else OUT / "stability" / f"{name}.csv"
        )
        df = pd.read_csv(path).set_index(["dataset", "index"]).loc[selection.index]
        assert len(df) == 768 and (df.id == selection.id).all()
        if name in NAMES:
            assert (df.stable_n + df.unstable_n == df.front).all()
            assert df[["front", "back"]].equals(selection[["front", "back"]])
        for group, description in [("stable", "已稳定"), ("unstable", "未稳定")]:
            if group + "_n" not in df:
                continue
            count = df[group + "_n"]
            flips = df[group + "_flips"]
            assert ((count >= flips) & (flips >= 0)).all()
            delta = df.loc[count > 0, group + "_delta"]
            per = delta / count.loc[delta.index]
            if group == "stable":
                matched[name] = per
            row = dict(
                variant=name,
                group=group,
                n=len(delta),
                front=df.front.sum(),
                positions=count.sum(),
                flips=flips.sum(),
                flip_rate=flips.sum() / count.sum(),
                delta=delta.mean(),
                per=per.mean(),
            )
            if name in NAMES:
                row.update(
                    repeat_flips=df.repeat_flips.sum(),
                    repeat_abs_max=df.repeat_delta.abs().max(),
                )
            samples = bootstrap(np.column_stack([delta, per]), 121401)
            row.update(
                **interval(samples[:, 0], "delta"), **interval(samples[:, 1], "per")
            )
            rows.append(row)
            cells.append(
                [
                    label,
                    description,
                    len(delta),
                    row["positions"],
                    f"{row['flip_rate']:.2%}",
                    f"{row['delta']:.5f} [{row['delta_lo']:.5f}, {row['delta_hi']:.5f}]",
                    f"{1e4 * row['per']:.2f} [{1e4 * row['per_lo']:.2f}, {1e4 * row['per_hi']:.2f}]",
                ]
            )
    save(ROOT / "stability_summary.csv", rows)
    pair_cells = []
    for first, second in [
        ("post", "base"),
        *((v, ctrl) for v in NAMES for ctrl in names if ctrl not in NAMES),
    ]:
        comparison = estimate((matched[first] - matched[second]).dropna(), 121401, 2000)
        pairs.append(dict(first=first, second=second, **comparison))
        pair_cells.append(
            [names[first], names[second], comparison["n"], display(comparison, 1e4)]
        )
    save(ROOT / "stability_pairs.csv", pairs)
    max_diff = max(x["repeat_abs_max"] for x in rows if x["variant"] in NAMES)
    rep_flips = sum(
        x["repeat_flips"]
        for x in rows
        if x["variant"] in NAMES and x["group"] == "stable"
    )
    return (
        """## 末轮是否还在影响后文？

两个检查点和两款 Qwen 都读相同的 768 条原文，每个位置预测原文的下一片段。按正常运行的第二轮和第三轮各自的最高概率片段是否相同，划分前段位置。对普通模型，比较四分之三深度与最终首选。在选中位置跳过第三轮的共享层，普通模型跳过末四分之一的层，保留层外运算。下表报告被跳过位置相对正常运行的首选改变率。后文损失增量先在每条文字内对后段 token 取平均，再对有该组位置的文字等权平均。最右列先除以每条文字跳过的位置数，再对文字取平均。

"""
        + table(
            [
                "版本",
                "前段位置",
                "有效文字数",
                "位置数",
                "跳过后首选改变率",
                "后文增量，nat/token [95% 区间]",
                "每位置增量 × 10⁴ [95% 区间]",
            ],
            cells,
        )
        + """

按文字配对比较已稳定组，整条重抽 2,000 次。每个模型按自己的首选分组，两版跳过的具体位置可能不同。下面的差值是对整组位置干预后的平均影响之差，不能解释成单个位置的独立效应。

"""
        + table(
            [
                "版本 A",
                "版本 B",
                "相同文字数",
                "已稳定组每位置增量，A 减 B × 10⁴ [95% 区间]",
            ],
            pair_cells,
        )
        + f"""

重复正常运行时，两个 Inkling 检查点合计首选变化 {rep_flips} 次，后文损失差的最大绝对值为 {max_diff:.7g} nat/token。

[Base 逐条数据](base_stability.csv) · [后训练版逐条数据](post_stability.csv) · [后文损失](stability_summary.csv) · [配对比较](stability_pairs.csv)"""
    )


def format_check(frames, raw):
    rows = []
    for variant, label in NAMES.items():
        frame = frames[variant]
        data = pd.read_csv(
            ROOT / f"{variant}_format.csv",
            dtype={"number": str, "gold": str},
            keep_default_na=False,
        )
        assert (
            data.variant.eq(variant).all()
            and not data.duplicated(["key", "loop"]).any()
        )
        for j in (1, 2, 3):
            checked = data[data.loop == j].set_index("key")
            expected = {
                k
                for k, answers in raw[variant]["greedy"].items()
                if answers[j - 1]["how"] == "nonnumeric"
                and re.fullmatch(r"[\s\u200b\ufeff$]+", answers[j - 1]["text"])
            }
            assert set(checked.index) == expected
            assert (checked.gold == frame.loc[checked.index, "gold"]).all()
            assert ((checked.number == checked.gold) == checked.correct).all()
            assert not frame.loc[checked.index, f"correct{j}"].any()
            strict = int(frame[f"correct{j}"].sum())
            added = int(checked.correct.sum())
            rows.append(
                dict(
                    variant=variant,
                    loop=j,
                    strict_correct=strict,
                    checked=len(checked),
                    recovered=added,
                    format_correct=strict + added,
                    n=len(frame),
                )
            )
    save(ROOT / "format_summary.csv", rows)
    cells = [
        [
            NAMES[r["variant"]],
            r["loop"],
            r["strict_correct"],
            r["checked"],
            r["recovered"],
            r["format_correct"],
            f"{r['format_correct'] / r['n']:.2%}",
        ]
        for r in rows
    ]
    return (
        """## 数字前的格式字符会影响多少题？

这项事后检查仅对原来一开始遇到格式字符就停止的作答继续生成，最多允许三个只含空白、零宽空格、字节顺序标记或美元符号的前导 token。每步仍取概率最高的 token。三轮的分母均为全部 714 题。评分规则的变化只影响这里报告的答对率，不修改主表、正确数值概率、前五排名或纠错分组。

"""
        + table(
            [
                "版本",
                "轮数",
                "严格答对题数",
                "追加生成题数",
                "新增答对题数",
                "允许格式后的答对题数",
                "允许格式后的答对率",
            ],
            cells,
        )
        + """

[核查规则](format_protocol.md) · [格式核查汇总](format_summary.csv) · [Base 逐题记录](base_format.csv) · [后训练版逐题记录](post_format.csv)"""
    )


def main():
    raw = {v: read(v, "math") for v in NAMES}
    info = json.loads((ROOT / "checkpoints.json").read_text())
    assert len({v["metadata"]["input_sha256"] for v in raw.values()}) == 1
    frames = {v: depth(v, raw[v], info[v]) for v in NAMES}
    depth_table = summarize_depth(frames)
    candidate_table = summarize_candidates(
        pd.concat(
            [compare_candidates(v, raw[v], frames[v]) for v in NAMES], ignore_index=True
        )
    )
    stability_table = stability()
    format_table = format_check(frames, raw)
    checks = {v: d["metadata"] for v, d in raw.items()}
    (ROOT / "validation.json").write_text(json.dumps(checks, indent=2) + "\n")
    (ROOT / "tables.md").write_text(
        "# Inkling 2 Mini 后训练前后的配对测量\n\n[实验方案](protocol.md) · [权重和校验值](checkpoints.json) · [输入与前向核查](validation.json) · [复现命令](reproduce.md) · [配对图](paired.md)\n\n"
        + "\n\n".join([depth_table, format_table, candidate_table, stability_table])
        + "\n"
    )


if __name__ == "__main__":
    main()
