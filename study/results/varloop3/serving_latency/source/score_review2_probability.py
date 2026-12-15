"""Complete-answer probabilities at every depth, without a top-k filter."""

import gzip
import json

import numpy as np
import pandas as pd

from score_review2 import LABELS, ROLES, read_run, math_questions, save, table, interval
from score_review2_pass_c import ROOT


def measure(source):
    assert source in {"archive", "depth"}
    questions = math_questions()
    trajectories = []
    individual = []
    for name in LABELS:
        if name.startswith("Qwen"):
            continue
        t = json.loads((ROLES / name / "meta.json").read_text())["R"]
        greedy = read_run(name, "greedy")
        if source == "archive":
            scores = read_run(name, "cands")
        else:
            with gzip.open(ROOT / "depth" / f"{name}.json.gz", "rt") as f:
                scores = json.load(f)
            assert all(
                list(scores[k]) == [q[1]] and len(scores[k][q[1]]) == t
                for k, q in questions.items()
            )
        assert len(scores) == 714 and scores.keys() == questions.keys() == greedy.keys()
        logs = []
        fixed = []
        for k, (_, gold, _, _) in questions.items():
            lp = scores[k][gold][:t]
            assert len(lp) == t and np.isfinite(lp).all() and max(lp) <= 0
            logs.append(lp)
            fixed.append(
                greedy[k][0]["answer"] != gold
                and greedy[k][t - 1]["how"] == "done"
                and greedy[k][t - 1]["answer"] == gold
            )
            individual.append(
                dict(
                    model=name,
                    key=k,
                    corrected=fixed[-1],
                    gold=gold,
                    depth=t,
                    p1=np.exp(lp[0]),
                    pT=np.exp(lp[-1]),
                    logp1=lp[0],
                    logpT=lp[-1],
                )
            )
        for group, mask in [
            ("all", np.ones(714, bool)),
            ("corrected", np.asarray(fixed)),
        ]:
            ll = np.array(logs)[mask]
            p = np.exp(ll)
            n = len(p)
            # Use the same draw for every depth, including the first-pass baseline.
            weights = np.random.default_rng(121402).multinomial(
                n, np.full(n, 1 / n), size=5000
            )
            samples = weights @ p / n
            for j in range(t):
                trajectories.append(
                    dict(
                        model=name,
                        subset=group,
                        n=n,
                        depth=j + 1,
                        default_depth=t,
                        mean_p=p[:, j].mean(),
                        **interval(samples[:, j], "p"),
                        median_p=np.median(p[:, j]),
                        mean_nll=-ll[:, j].mean(),
                        change_pp=100 * (p[:, j] - p[:, 0]).mean(),
                        **interval(100 * (samples[:, j] - samples[:, 0]), "change_pp"),
                        higher=int((ll[:, j] > ll[:, 0]).sum()),
                    )
                )
    save(ROOT / f"{source}_trajectories.csv", trajectories)
    save(ROOT / f"{source}_endpoints.csv", individual)
    blocks = []
    for label, desc in [
        ("all", "全部问题"),
        ("corrected", "第一轮写错、默认轮数写对的问题"),
    ]:
        cells = []
        for x in trajectories:
            if x["subset"] != label or x["depth"] != x["default_depth"]:
                continue
            a = next(
                r
                for r in trajectories
                if r["subset"] == label and r["model"] == x["model"] and r["depth"] == 1
            )
            cells.append(
                [
                    LABELS[x["model"]],
                    x["n"],
                    x["depth"],
                    f"{a['mean_p']:.2%}",
                    f"{x['mean_p']:.2%}",
                    f"{x['change_pp']:+.2f} [{x['change_pp_lo']:+.2f}, {x['change_pp_hi']:+.2f}]",
                    f"{a['mean_nll']:.3f} → {x['mean_nll']:.3f}",
                    x["higher"],
                ]
            )
        blocks.append(
            "## "
            + desc
            + "\n\n"
            + table(
                [
                    "模型",
                    "题数",
                    "默认轮数",
                    "第一轮均值",
                    "默认轮数均值",
                    "配对变化，百分点 [95% 区间]",
                    "平均负对数概率，nat/题",
                    "概率升高题数",
                ],
                cells,
            )
        )
    if source == "depth":
        path = ROOT / "probability.md"
        mode = "本表为本次重新运行 pass_c 的结果。每题只给参考数字串计分，同一批输入从第一轮算到默认轮数。"
        related = "[归档对照](archive.md) · [前五覆盖率](comparison.md) · [同一数值的匹配异题对照](matched.md) · [追加核查方案](check_protocol.md)"
    else:
        path = ROOT / "archive.md"
        mode = "本表使用已有 pass_c 逐题记录，首末轮均取自此前归档。"
        related = (
            "[本次重新运行的结果](probability.md) · [分析方案](probability_protocol.md)"
        )
    path.write_text(
        f"""# 增加循环后，模型给完整正确数值的概率怎样变化？

模型读完题面和直接作答前缀后，按参考数字逐个计分，全程不抽词。token 指模型一次处理的文字片段，可以短至一个数字。每个深度下，题面和每个答案位置都运行相同轮数。把标准分词下写出各片段的条件概率相乘，再乘以下一个 token 不以数字开头的概率。即使正确数值没有进入任何前五，也保留它的概率。所有概率均来自原生词表，不按数字候选或题内候选重新归一化。

{mode}概率变化逐题相减后取平均。按整题配对重抽 5,000 次。平均负对数概率越低越好，少数很低的概率可能让它与概率算术平均数方向不同。纠错组按归档逐步取最高概率 token 得到的作答筛选，不能用它估计整体收益。

"""
        + "\n\n".join(blocks)
        + f"\n\n[逐轮概率与区间]({source}_trajectories.csv) · [逐题首末轮概率]({source}_endpoints.csv) · {related}\n"
    )
    return pd.DataFrame(individual)


def verify(archived, fresh):
    frame = fresh.merge(
        archived,
        on=["model", "key", "corrected", "gold", "depth"],
        suffixes=("", "_archive"),
        validate="one_to_one",
    )
    targets = pd.read_csv(ROOT / "targets.csv", dtype={"gold": str})
    frame = frame.merge(
        targets[["model", "key", "corrected", "gold", "gold_new", "gold_p"]],
        validate="one_to_one",
    )
    assert len(frame) == 4998 and (frame.gold_p > 0).all()
    result = []
    for name, g in frame.groupby("model", sort=False):
        for label, h in [("all", g), ("corrected", g[g.corrected])]:
            result.append(
                dict(
                    model=name,
                    subset=label,
                    n=len(h),
                    rerun_p=h.p1.mean(),
                    archive_p=h.p1_archive.mean(),
                    mean_abs_diff=(h.p1 - h.p1_archive).abs().mean(),
                    rerun_default_p=h.pT.mean(),
                    archive_default_p=h.pT_archive.mean(),
                    mean_abs_default_diff=(h.pT - h.pT_archive).abs().mean(),
                    separate_target_p=h.gold_p.mean(),
                    mean_abs_target_diff=(h.p1 - h.gold_p).abs().mean(),
                    outside_n=(~h.gold_new).sum(),
                    outside_mean_p=h.loc[~h.gold_new, "p1"].mean(),
                    outside_default_p=h.loc[~h.gold_new, "pT"].mean(),
                )
            )
    save(ROOT / "probability_check.csv", result)
    cells = [
        [
            LABELS[x["model"]],
            f"{x['archive_p']:.2%} → {x['archive_default_p']:.2%}",
            f"{x['rerun_p']:.2%} → {x['rerun_default_p']:.2%}",
            f"{100 * x['mean_abs_diff']:.3f} / {100 * x['mean_abs_default_diff']:.3f}",
            x["outside_n"],
            f"{x['outside_mean_p']:.3%} → {x['outside_default_p']:.3%}",
        ]
        for x in result
        if x["subset"] == "all"
    ]
    with (ROOT / "probability.md").open("a") as f:
        f.write("\n## 逐题核查，每个模型 714 题\n\n")
        f.write(
            table(
                [
                    "模型",
                    "原记录首轮 → 默认轮数",
                    "本次首轮 → 默认轮数",
                    "新旧逐题绝对差的均值，首轮 / 默认轮数，百分点",
                    "首轮正确数值在前五外的题数",
                    "前五外的题，首轮 → 默认轮数",
                ],
                cells,
            )
        )
        f.write(
            "\n\n本次逐轮复跑只对参考数值计分。前五名单来自单独运行的自由搜索和重排，未进入名单的正确数值仍在这里逐题计分。末两列是事后按第一轮的近似名次划分的描述性结果。模型可能已经算出了某些相关信息，单凭前五中没有正确数值，无法判断它何时开始计算这个数。\n\n新旧运行间有逐题差异，不同批次的 BF16 运算可能影响得分，具体原因尚未分离。[新旧结果核对表](probability_check.csv)还列出同时为默认答案和参考答案打分时的首轮均值。\n"
        )


if __name__ == "__main__":
    verify(measure("archive"), measure("depth"))
