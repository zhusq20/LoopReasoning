"""Aggregate complete review-2 cohorts. Do not pool partial runs."""

import argparse
import gzip
import json

import numpy as np
import pandas as pd

from audit_review_evidence import math_questions, read_run, ROLES, VAR

OUT = ROLES.parent / "review2"


def save(path, rows):
    if len(rows):
        tmp = path.with_suffix(".writing")
        pd.DataFrame(rows).to_csv(tmp, index=False, float_format="%.10g")
        tmp.replace(path)


def interval(samples, name):
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {name + "_lo": lo, name + "_hi": hi}


def bootstrap(data, seed, n=2000):
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [
            data[rng.integers(len(data), size=(100, len(data)))].mean(1)
            for _ in range(n // 100)
        ]
    )


LABELS = {
    "Qwen3-1.7B-Base": "Qwen3-1.7B",
    "Qwen3-4B-Base": "Qwen3-4B",
    "ouro-1.4b": "Ouro-1.4B",
    "ouro-2.6b": "Ouro-2.6B",
    "dory1.0-4b-bf16": "Dory",
    "parcae-770m": "Parcae",
    "huginn-0125": "Huginn",
    "inkling-2-mini": "Inkling 固定版",
    VAR: "Inkling 可变版",
}


def table(header, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [header, ["---"] * len(header), *rows]
    )


def prior_cells(root):
    old = pd.read_csv(ROLES.parent / "section5_grid/summary/cells.csv")
    old = old.query("measure == 'skip_front' and subset == 'scored'")
    absolute = []
    for name, x in old.groupby("model"):
        total = x.value.clip(lower=0).sum()
        late = x.value[x.loop == x.loop.max()].clip(lower=0).sum()
        absolute.append(
            dict(
                model=name,
                texts=x.texts.iloc[0],
                total=total,
                late=late,
                share=late / total,
            )
        )
    save(root / "prior_cells.csv", absolute)



def stability(root=OUT / "stability", var_input=None):
    root.mkdir(exist_ok=True, parents=True)
    if var_input is None:
        prior_cells(root)
    frames, rows, pairs = {}, [], []
    for name in [
        "Qwen3-1.7B-Base",
        "Qwen3-4B-Base",
        "ouro-1.4b",
        "ouro-2.6b",
        "dory1.0-4b-bf16",
        VAR,
    ]:
        p = var_input if (name == VAR and var_input is not None) else OUT / "stability" / f"{name}.csv"
        n = 768 if name in (VAR, "ouro-2.6b") else 3072
        if not p.exists() or len(df := pd.read_csv(p)) < n:
            continue
        assert len(df) == n and not df.isna().any().any()
        expected = {
            (k, i)
            for k in ("GSM8K", "WikiText", "2Wiki", "MuSiQue")
            for i in range(n // (3 if k in ("GSM8K", "WikiText") else 6))
        }
        df = df.set_index(["dataset", "index"]).sort_index()
        assert df.index.is_unique and set(df.index) == expected and df.back.min() > 0
        if "unstable_n" in df:
            assert (df.stable_n + df.unstable_n == df.front).all()
        for group in ("stable", "unstable"):
            if group + "_n" not in df:
                continue
            count = df[group + "_n"]
            flips = df[group + "_flips"]
            assert ((flips >= 0) & (flips <= count) & (count <= df.front)).all()
            delta = df.loc[count > 0, group + "_delta"]
            per = delta / count.loc[delta.index]
            draw = bootstrap(np.column_stack([delta, per]), 121401)
            row = dict(
                model=name,
                group=group,
                texts=len(delta),
                total_texts=n,
                positions=count.sum(),
                front=df.front.sum(),
                flips=flips.sum(),
                flip_rate=flips.sum() / count.sum(),
                nat_per_token=delta.mean(),
                **interval(draw[:, 0], "nat"),
                per_position=per.mean(),
                **interval(draw[:, 1], "per_position"),
            )
            if name == VAR:
                row.update(
                    repeat_abs_mean=df.repeat_delta.abs().mean(),
                    repeat_abs_max=df.repeat_delta.abs().max(),
                    repeat_flips=df.repeat_flips.sum(),
                )
            rows.append(row)
            if group == "stable":
                if name.startswith("Qwen"):
                    frames[name] = (per, df.id)
                else:
                    for control, (ref, ids) in frames.items():
                        assert (ids.loc[df.index] == df.id).all()
                        diff = (per - ref).dropna().to_numpy()
                        pairs.append(
                            dict(
                                model=name,
                                control=control,
                                texts=len(diff),
                                difference=diff.mean(),
                                **interval(bootstrap(diff, 121401), "diff"),
                            )
                        )
    save(root / "summary.csv", rows)
    save(root / "paired.csv", pairs)
    if len(rows) == 10:
        tables = []
        for model in dict.fromkeys(
            r["model"] for r in rows if not r["model"].startswith("Qwen")
        ):
            cells = []
            for r in rows:
                name = r["model"]
                if name != model and not name.startswith("Qwen"):
                    continue
                label = "已稳定" if r["group"] == "stable" else "未稳定"
                cells.append(
                    [
                        LABELS[name] + " " + label,
                        r["texts"],
                        r["positions"],
                        f"{r['flip_rate']:.2%}",
                        f"{r['nat_per_token']:.5f} [{r['nat_lo']:.5f}, {r['nat_hi']:.5f}]",
                        f"{r['per_position']:.7f} [{r['per_position_lo']:.7f}, {r['per_position_hi']:.7f}]",
                    ]
                )
            tables.append(
                "## "
                + LABELS[model]
                + "\n\n"
                + table(
                    [
                        "模型及分组",
                        "有效文字条数",
                        "跳过位置数",
                        "其中首选改变率",
                        "后文增量，nat/token [95% 区间]",
                        "每位置增量，nat/token [95% 区间]",
                    ],
                    cells,
                )
            )
        (root / "tables.md").write_text(
            "# 末轮跳过与后文损失\n\n模型读原文，预测接下来的一个 token（模型一次处理的文字片段）。各轮取概率最高的 token 判断首选是否相同，按原文计分。每条文字先求后段损失平均增量，再除以跳过位置数。两列分别对有效文字等权平均。普通模型列出两端的实际数值。只用相同文字比较的结果见 [paired.csv](paired.csv)。\n\n"
            + "\n\n".join(tables)
            + "\n"
        )


def beam(root=OUT / "beam"):
    questions = math_questions()
    keys = list(questions)
    strata = {}
    for i, k in enumerate(keys):
        ds, gold, steps, _ = questions[k]
        strata.setdefault((ds, len(gold), steps), []).append(i)
    summaries, audit = [], []
    for path in sorted(root.glob("*.jsonl.gz")):
        name = path.name.removesuffix(".jsonl.gz")
        with gzip.open(path, "rt") as f:
            data = {r["key"]: r for r in map(json.loads, f)}
        pos, greedy = read_run(name, "answer_pos"), read_run(name, "greedy")
        assert data.keys() == questions.keys() == pos.keys() == greedy.keys()
        t = json.loads((ROLES / name / "meta.json").read_text())["R"] - 1
        tokens = [pos[k]["top10"][0][:5] for k in keys]
        targets = [pos[k]["top10"][t][0] for k in keys]
        numbers = [data[k]["numbers"] for k in keys]
        assert all(len(set(x)) == 5 for x in numbers)
        gold = [questions[k][1] for k in keys]
        final = [
            greedy[k][t]["answer"] if greedy[k][t]["how"] == "done" else None
            for k in keys
        ]
        valid = np.array([f is not None for f in final])
        corrected = np.array(
            [
                greedy[k][0]["answer"] != g and f == g
                for k, g, f in zip(keys, gold, final)
            ]
        )
        allq = np.ones(len(keys), bool)
        ranks = np.array(
            [x.index(g) + 1 if g in x else 6 for x, g in zip(numbers, gold)]
        )
        mismatch = [k for k in keys if data[k]["first"] != pos[k]["top10"][0][0]]
        ties = sum(
            any(
                i == data[k]["first"] and v == pos[k]["logp10"][0][0]
                for i, v in zip(pos[k]["top10"][0], pos[k]["logp10"][0])
            )
            for k in mismatch
        )
        # Shared candidates have independent first-pass scores in the earlier run.
        prior = read_run(name, "cands")
        errors = [
            abs(lp - prior[k][n][0])
            for k, r in data.items()
            for n, lp in zip(r["numbers"], r["logp"], strict=True)
            if n in prior[k]
        ]
        audit.append(
            dict(
                model=name,
                n=len(keys),
                valid=valid.sum(),
                corrected=corrected.sum(),
                first_mismatch=len(mismatch),
                tied_in_archive=ties,
                shared_candidates=len(errors),
                median_abs_logp_diff=np.median(errors),
                p95_abs_logp_diff=np.quantile(errors, 0.95),
                possible_miss_corrected=sum(
                    data[k]["possible_miss"]
                    for k, selected in zip(keys, corrected)
                    if selected
                ),
                possible_miss=sum(r["possible_miss"] for r in data.values()),
                **{
                    f"rank_{i}" if i < 6 else "outside": int((ranks == i).sum())
                    for i in range(1, 7)
                },
            )
        )
        for label, banks, y, selected in [
            ("first", tokens, targets, allq),
            ("first_corrected", tokens, targets, corrected),
            ("full", numbers, final, valid),
            ("full_all", numbers, final, allq),
            ("full_corrected", numbers, final, corrected),
            ("gold", numbers, gold, allq),
            *[
                (f"gold_rank_{i}", [x[i - 1 : i] for x in numbers], gold, allq)
                for i in range(1, 6)
            ],
        ]:
            own = np.array([v in x for x, v in zip(banks, y)])
            match = np.empty(len(keys))
            for ids in strata.values():
                for i in ids:
                    match[i] = sum(y[i] in banks[j] for j in ids if j != i) / (
                        len(ids) - 1
                    )
            net = (own - match)[selected] * 100
            summaries.append(
                dict(
                    model=name,
                    metric=label,
                    n=selected.sum(),
                    hits=own[selected].sum(),
                    own=own[selected].mean(),
                    matched=match[selected].mean(),
                    net_pp=net.mean(),
                    **interval(bootstrap(net, 121402, 5000), "pp"),
                )
            )
    save(root / "summary.csv", summaries)
    save(root / "audit.csv", audit)
    if len(audit) == 7:
        blocks = []
        for metric, title in [
            ("first", "默认首选 token"),
            ("full", "默认完整数值"),
            ("gold", "正确完整数值"),
            ("first_corrected", "纠错子集的首选 token"),
            ("full_corrected", "纠错子集的完整数值"),
        ]:
            cells = [
                [
                    LABELS[r["model"]],
                    f"{r['hits']}/{r['n']}",
                    f"{r['own']:.1%}",
                    f"{r['matched']:.1%}",
                    f"{r['net_pp']:+.1f} [{r['pp_lo']:+.1f}, {r['pp_hi']:+.1f}]",
                ]
                for r in summaries
                if r["metric"] == metric
            ]
            blocks.append(
                "## "
                + title
                + "\n\n"
                + table(
                    [
                        "模型",
                        "命中/题数",
                        "本题",
                        "匹配异题",
                        "净提升，百分点 [95% 区间]",
                    ],
                    cells,
                )
            )
        cells = [
            [LABELS[r["model"]], *[r[f"rank_{i}"] for i in range(1, 6)], r["outside"]]
            for r in audit
        ]
        blocks.append(
            "## 正确数值名次，每行 714 题\n\n"
            + table(["模型", "第一", "第二", "第三", "第四", "第五", "榜外"], cells)
        )
        method = (
            "第一轮用束搜索提出数字串，按 pass_c 的完整数值概率取前五"
            if root.name == "beam_pass_c"
            else "第一轮按束搜索找五个完整数值"
        )
        (root / "tables.md").write_text(
            f"# 第一轮前五覆盖率\n\n模型读完数学题与 The answer is，接着预测数字。token 指模型一次处理的文字片段。{method}，默认轮数按归档逐步取最高概率的 token。默认完整数值一表仅纳入写完数字的题，纠错指一轮写错而默认轮数写对。匹配异题与搜索限制见 [protocol.md](protocol.md) 和 [audit.csv](audit.csv)。\n\n"
            + "\n\n".join(blocks)
            + "\n"
        )


def bridge(root=OUT / "bridge", cases=None, passes=5):
    if cases is None:
        cases = root / "cases.csv"
        if not cases.exists():
            return
    root.mkdir(exist_ok=True, parents=True)
    df = pd.read_csv(cases)
    assert len(df) == 352 * passes and not df.duplicated(["id", "site", "restore"]).any()
    draws = np.random.default_rng(121403).integers(88, size=(10000, 88))
    results = []
    for (site, restore), x in df.groupby(["site", "restore"]):
        assert len(x) == 176 and x.groupby("group").size().eq(2).sum() == 88
        for view in ("transmitted", "direct"):
            row = dict(
                site=site,
                restore=restore,
                view=view,
                min_positions=x.positions.min(),
                max_positions=x.positions.max(),
            )
            for target in ("orig", "cf"):
                hit = x[view] == x[target]
                clean = (x.clean == x[target]).astype(int)
                paired = (hit - clean).groupby(x.group).mean().to_numpy() * 100
                row.update(
                    {
                        target: hit.sum(),
                        "clean_" + target: clean.sum(),
                        target + "_pp": paired.mean(),
                    },
                    **interval(paired[draws].mean(1), target),
                )
            results.append(row)
    save(root / "summary.csv", results)


def sites(root=OUT / "sites", cases=None, passes=5):
    if cases is None:
        cases = root / "cases.csv"
        if not cases.exists():
            return
    root.mkdir(exist_ok=True, parents=True)
    df = pd.read_csv(cases)
    assert (
        len(df) == 4000 * passes and not df.duplicated(["table", "query", "site", "loop"]).any()
    )
    draws = np.random.default_rng(121405).integers(500, size=(10000, 500))
    rows = []
    for (site, t), x in df.groupby(["site", "loop"], sort=False):
        assert len(x) == 1000 and x.groupby("table").size().eq(2).sum() == 500
        counts = {
            a + "_" + b: int((x[a] == x[b]).sum())
            for a in ("clean", "swap", "random")
            for b in ("orig", "cf")
        }
        diff = (x["swap"] == x.cf).astype(int) - (x.random == x.cf).astype(int)
        paired = diff.groupby(x.table).sum().to_numpy()
        rows.append(
            dict(
                site=site,
                loop=t,
                **counts,
                net=paired.sum(),
                **interval(paired[draws].sum(1), "net"),
            )
        )
    save(root / "summary.csv", rows)
    cells = []
    for site, label in [
        ("name", "起点名字"),
        ("question", "问句其余部分"),
        ("options", "选项区"),
        ("answer", "作答位置"),
    ]:
        cells.append(
            [
                label,
                *[
                    f"{r['net']:+d} [{r['net_lo']:.0f}, {r['net_hi']:.0f}]"
                    for r in rows
                    if r["site"] == site
                ],
            ]
        )
    (root / "tables.md").write_text(
        f"# 哪一轮的位置替换会改变答案？\n\n模型读完映射表、问题和选项后，在第 {passes} 轮选择分数最高的字母。各格为选配对题答案的题数，替换减去等幅随机改动，每格 1000 题。方括号内为按整张表重抽的 95% 区间。\n\n"
        + table(["替换位置", *[f"第 {i} 轮后" for i in range(1, passes + 1)]], cells)
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tasks", nargs="*", default=["stability", "beam", "bridge", "sites"]
    )
    for task in parser.parse_args().tasks:
        {"stability": stability, "beam": beam, "bridge": bridge, "sites": sites}[task]()
