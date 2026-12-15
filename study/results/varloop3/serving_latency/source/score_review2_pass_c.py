"""Pair the pass-C rerun with the original first-pass beam by model and question."""

import gzip
import json
import math
from collections import defaultdict

import pandas as pd

from score_review2 import (
    OUT,
    LABELS,
    ROLES,
    beam,
    math_questions,
    read_run,
    save,
    table,
)

ROOT = OUT / "beam_pass_c"


def groups(questions):
    strata = defaultdict(list)
    for key, (ds, gold, steps, _) in questions.items():
        strata[ds, len(gold), steps].append(key)
    return {key: keys for keys in strata.values() for key in keys}


def load(path):
    with gzip.open(path, "rt") as stream:
        rows = list(map(json.loads, stream))
    assert len(rows) == 714
    return {row["key"]: row for row in rows}


def cases():
    questions = math_questions()
    for path in sorted(ROOT.glob("*.jsonl.gz")):
        name = path.name.removesuffix(".jsonl.gz")
        original = load(OUT / "beam" / path.name)
        fresh = load(path)
        greedy = read_run(name, "greedy")
        t = json.loads((ROLES / name / "meta.json").read_text())["R"] - 1
        assert original.keys() == fresh.keys() == greedy.keys() == questions.keys()
        for k, r in fresh.items():
            old = original[k]["numbers"]
            best = r["numbers"]
            ranked = sorted(r["pool"], key=lambda x: r["pool"][x][0], reverse=True)
            assert best == ranked[:5]
            assert r["logp"] == [r["pool"][n][0] for n in best]
            gold = questions[k][1]
            ans = greedy[k][t]
            final = ans["answer"] if ans["how"] == "done" else None
            assert set(r["target_logp"]) == {gold, final} - {None}
            item = dict(
                model=name,
                key=k,
                gold=gold,
                final=final,
                corrected=final == gold and greedy[k][0]["answer"] != gold,
                candidates=len(r["pool"]),
                retokenized=r["retokenized"],
                search_changed=set(old) != set(r["search_top5"]),
                top5_changed=set(old) != set(best),
                order_changed=old != best,
                boundary_tie=r["boundary_tie"],
                possible_miss=r["possible_miss"],
            )
            for tag, num in (("gold", gold), ("final", final)):
                if num is None:
                    continue
                lp = r["target_logp"][num]
                assert math.isfinite(lp) and lp <= 0
                assert r["target_prob"][num] == math.exp(lp) > 0
                item.update(
                    {
                        tag + "_p": math.exp(lp),
                        tag + "_logp": lp,
                        tag + "_old": num in old,
                        tag + "_new": num in best,
                        tag + "_missing_above_cut": num not in r["pool"]
                        and lp > r["logp"][4],
                        tag + "_pool_rank": ranked.index(num) + 1
                        if num in r["pool"]
                        else None,
                    }
                )
            yield item


def summarize():
    beam(ROOT)
    data = pd.DataFrame(cases())
    assert len(data) == 4998 and not data.duplicated(["model", "key"]).any()
    save(ROOT / "targets.csv", data)
    comparisons = []
    for name, group in data.groupby("model"):
        for label, sub, tag in [
            ("full", group[group.final.notna()], "final"),
            ("gold", group, "gold"),
            ("full_corrected", group[group.corrected], "gold"),
        ]:
            new = sub[tag + "_new"].to_numpy(dtype=bool)
            old = sub[tag + "_old"].to_numpy(dtype=bool)
            comparisons.append(
                dict(
                    model=name,
                    metric=label,
                    n=len(sub),
                    old_hits=old.sum(),
                    new_hits=new.sum(),
                    gained=(new & ~old).sum(),
                    lost=(old & ~new).sum(),
                    mean_probability=sub[tag + "_p"].mean(),
                    median_probability=sub[tag + "_p"].median(),
                    mean_logp=sub[tag + "_logp"].mean(),
                    mean_nll=-sub[tag + "_logp"].mean(),
                    target_missing_above_cut=sub[tag + "_missing_above_cut"].sum(),
                    changed_sets=sub.top5_changed.sum(),
                    changed_order_or_set=sub.order_changed.sum(),
                    search_changed=sub.search_changed.sum(),
                    retokenized=sub.retokenized.sum(),
                    candidates=sub.candidates.sum(),
                    boundary_ties=sub.boundary_tie.sum(),
                    possible_miss=sub.possible_miss.sum(),
                )
            )
    paired = pd.DataFrame(comparisons)
    score = pd.read_csv(ROOT / "summary.csv")
    old_score = pd.read_csv(OUT / "beam/summary.csv")
    df = paired.merge(score, on=["model", "metric", "n"], validate="one_to_one")
    df = df.merge(
        old_score[["model", "metric", "n", "hits", "net_pp"]],
        on=["model", "metric", "n"],
        suffixes=("", "_old"),
        validate="one_to_one",
    )
    assert (
        len(df) == 21
        and (df.new_hits == df.hits).all()
        and (df.old_hits == df.hits_old).all()
    )
    assert (df.new_hits - df.old_hits == df.gained - df.lost).all()
    save(ROOT / "comparison.csv", df)
    blocks = []
    for metric, title in [
        ("full_corrected", "纠错题的正确数值"),
        ("full", "默认轮数写出的完整数值"),
        ("gold", "所有题的参考数值"),
    ]:
        cells = []
        for r in df[df.metric == metric].itertuples():
            cells.append(
                [
                    LABELS[r.model],
                    r.n,
                    f"{r.mean_probability:.2%}",
                    f"{r.old_hits} → {r.new_hits}",
                    f"{r.own:.1%}",
                    f"{r.matched:.1%}",
                    f"{r.net_pp:+.1f} [{r.pp_lo:+.1f}, {r.pp_hi:+.1f}]",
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
                    "第一轮平均概率",
                    "前五命中题数，原版 → 复跑",
                    "复跑命中率",
                    "匹配异题命中率",
                    "命中率净提升，百分点 [95% 区间]",
                ],
                cells,
            )
        )
    (ROOT / "comparison.md").write_text(
        "# 用完整数值概率复跑实验二\n\n模型读完数学题和直接作答前缀，每一步只运行一轮。token 是模型一次处理的文字片段，可短至一位数字。目标概率为各数字 token 的条件概率之积，再乘以下一 token 不以数字开头的概率。平均概率对该组所有题取算术平均，含未进入前五的目标。前五命中率统计目标进入五个候选的题数占比。默认轮数答案沿用每步选最高概率 token 的归档记录。纠错指第一轮写错而默认轮数写对。区间按题配对重抽 5000 次，匹配库固定。\n\n"
        + "复跑时，先自由搜索数字串，再用 pass_c 给搜索找到的全部数字串按标准分词打分。正确数值与默认作答另行打分，未将它们加入搜索名单。下表的平均概率来自这次单独打分。固定本题数值，换一道题时的概率见[概率对照](matched.md)。仅用参考答案逐轮复跑的结果见[整批概率](probability.md)，分批方式不同会带来数值差异。\n\n"
        + "\n\n".join(blocks)
        + f"\n\n## 搜索与重排核查\n\n共 {len(data):,} 次搜索，重排前有 {data.search_changed.sum()} 次与原版前五集合不同。对 {data.candidates.sum():,} 个题目与数字串的组合重新计分，其中 {data.retokenized.sum()} 个的标准分词与搜索路径不同。重排后有 {data.top5_changed.sum()} 次前五集合变化，{data.boundary_tie.sum()} 次第五与第六名同分。重排涉及分批方式和精度的差别，不能把所有名次变化归因于分词。\n\n"
        + f"在 {data.possible_miss.sum()} 次搜索中，原始搜索剪枝的概率上界达到或超过重排后的第五名分数。这是近似搜索的诊断，不能保证其余排名完全准确。直接检查未进入提名池的目标，正确数值和默认答案得分超过第五名的分别有 {data.gold_missing_above_cut.sum()} 和 {data.final_missing_above_cut.sum()} 次。\n\n"
        + "[逐题概率与提名池内名次](targets.csv) · [平均概率、中位数、平均负对数概率与覆盖率](comparison.csv) · [前五名次分布](tables.md) · [复跑方案](protocol.md)\n"
    )


if __name__ == "__main__":
    summarize()
