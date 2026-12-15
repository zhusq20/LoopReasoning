"""Score the matched fixed-depth runs, resampling whole pairs in lockstep."""

from functools import lru_cache
import json

import numpy as np
import pandas as pd

from score_review2 import OUT as ROOT, save, table

OUT = ROOT / "inkling_base/interventions"
MODELS = ("base", "post", "chat")
DIFF = "post_minus_base"
SEEDS = {"bridge": 121403, "sites": 121405, "fork": 121406}
KEYS = {
    "bridge": ["group", "id"],
    "sites": ["table", "query"],
    "fork": ["group", "pair", "i", "task"],
}
N = {"bridge": 176, "sites": 1000, "fork": 1104}


@lru_cache(maxsize=12)
def weights(n, seed):
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)


def summarize(task, meta, groups, measures, sub=None):
    """Per-response differences first, ratio of cluster totals in each draw."""
    arrays = {m: pd.DataFrame(x).astype(float) for m, x in measures.items()}
    arrays[DIFF] = arrays["post"] - arrays["base"]
    if "basechat" in arrays:
        arrays["chat_diff"] = arrays["chat"] - arrays["basechat"]
        arrays["format_base"] = arrays["basechat"] - arrays["base"]
        arrays["format_post"] = arrays["chat"] - arrays["post"]
        arrays["interaction"] = arrays["chat_diff"] - arrays[DIFF]
    all_values = pd.concat(arrays, axis=1)
    assert len(groups) == len(all_values) and np.isfinite(all_values).all().all()
    masks = {"all": np.ones(len(groups), bool)}
    if sub is not None:
        masks["both_correct"] = np.asarray(sub, bool)
    for subset, keep in masks.items():
        x = all_values[keep]
        clusters = x.groupby(np.asarray(groups)[keep], sort=True)
        counts = clusters.size().to_numpy(float)
        w = weights(len(counts), SEEDS[task])
        means = w @ clusters.sum().to_numpy() / (w @ counts[:, None])
        low, high = np.quantile(means, [0.025, 0.975], axis=0)
        results = {}
        for i, (m, k) in enumerate(x):
            d = results.setdefault(
                m, dict(**meta, subset=subset, model=m, n=len(x), groups=len(counts))
            )
            if k.endswith("_margin"):
                d[k] = x[m, k].mean()
            else:
                d[k + "_n"] = int(x[m, k].sum())
                d[k + "_pp"] = 100 * x[m, k].mean()
                d[k + "_lo"] = 100 * low[i]
                d[k + "_hi"] = 100 * high[i]
        yield from results.values()


def verify(task, suffix="", *, models=MODELS, stem=""):
    stats = {}
    for model in models:
        tag = "_fork" + suffix if task == "fork" else stem
        s = json.loads((OUT / f"{model}{tag}_validation.json").read_text())[task]
        assert (
            s["n"] > 0
            and s["max_error"] < 1e-5
            and s["choices_changed"] == 0
            and s["max_letter_error"] < 1e-5
        )
        if suffix == "_joint":
            assert s["self_exact"] == 1104
        stats[model] = s["input_sha256"]
    assert stats["post"] == stats["base"]
    if "chat" in stats:
        assert stats["chat"] != stats["base"]
    if "basechat" in stats:
        assert stats["basechat"] == stats["chat"]


def read(task, extra, rows, arms, suffix="", *, models=MODELS, file=None):
    data = {}
    for m in models:
        x = pd.read_csv(OUT / f"{m}_{file or task}{suffix}.csv")
        assert len(x) == rows and not x.isna().any().any()
        assert x[["orig", "cf", *arms]].isin(range(5)).all().all()
        assert (x.orig != x.cf).all()
        data[m] = x.set_index(extra + KEYS[task]).sort_index()
        assert data[m].index.is_unique
        pd.testing.assert_frame_equal(
            data["base"][["orig", "cf"]], data[m][["orig", "cf"]]
        )
    return data


def groups_of(d):
    return d["base"].index.get_level_values(0)


def select(task, data, *condition):
    d = {
        m: x.xs(tuple(condition), level=list(range(len(condition))))
        for m, x in data.items()
    }
    assert len(d["base"]) == N[task]
    assert pd.Series(groups_of(d)).value_counts().eq(2).all()
    return d


def matched(d, arm="clean"):
    return (d["base"][arm] == d["base"].orig) & (d["post"][arm] == d["post"].orig)


def normal(task, rows):
    names = ["bridge", "final"] if task == "bridge" else ["sites"]
    extra = ["task", "loop"] if task == "bridge" else ["loop"]
    data = read(task, extra, N[task] * len(names) * 3, ["pred"], "_clean")
    for name in names:
        for t in range(1, 4):
            d = (
                select(task, data, name, t)
                if task == "bridge"
                else select(task, data, t)
            )
            y = {
                m: dict(
                    correct=x.pred == x.orig,
                    paired=x.pred == x.cf,
                    paired_margin=x.margin,
                )
                for m, x in d.items()
            }
            rows.extend(summarize(task, dict(task=name, loop=t), groups_of(d), y))
    return d


def check_clean(d, clean):
    for m, x in d.items():
        ref = clean[m][["orig", "cf", "pred", "margin"]].rename(
            columns={"pred": "clean", "margin": "clean_margin"}
        )
        pd.testing.assert_frame_equal(x[ref.columns], ref)


def indicators(x, arms):
    y = {}
    for arm in arms:
        for label in ("orig", "cf"):
            y[arm + "_" + label] = (x[arm] == x[label]).astype(int)
    return y


def bridge(clean):
    data = read("bridge", ["site", "restore"], 1056, ["clean", "transmitted", "direct"])
    assert data["base"].positions.equals(data["post"].positions)
    rows = []
    for site in ("question_reference", "instruction"):
        cont = select("bridge", data, site, 0)
        for r in (0, 2, 3):
            d = select("bridge", data, site, r)
            check_clean(d, clean)
            for view in ("transmitted", "direct"):
                effects = {}
                for m, x in d.items():
                    if r == 3:
                        for k in ("transmitted", "transmitted_margin"):
                            assert x[k].equals(cont[m][k])
                    if r:
                        assert x.direct.equals(x.transmitted)
                    b = cont[m]
                    e = indicators(x, ["clean", view])
                    effects[m] = dict(
                        clean_orig=e["clean_orig"],
                        clean_cf=e["clean_cf"],
                        chosen_orig=e[view + "_orig"],
                        chosen_cf=e[view + "_cf"],
                        delta_orig=e[view + "_orig"] - e["clean_orig"],
                        delta_cf=e[view + "_cf"] - e["clean_cf"],
                        recover_orig=e[view + "_orig"]
                        - (b[view] == b.orig).astype(int),
                        shift_margin=x[view + "_margin"] - x.clean_margin,
                    )
                meta = dict(site=site, restore=r, view=view)
                rows.extend(
                    summarize("bridge", meta, groups_of(d), effects, matched(d))
                )
    save(OUT / "bridge_summary.csv", rows)
    return pd.DataFrame(rows)


def sites(clean):
    data = read("sites", ["site", "loop"], 12000, ["clean", "swap", "random"])
    rows = []
    for site in ("name", "question", "options", "answer"):
        for t in (1, 2, 3):
            d = select("sites", data, site, t)
            check_clean(d, clean)
            effects = {}
            for m, x in d.items():
                e = indicators(x, ["clean", "swap", "random"])
                effects[m] = dict(
                    **e,
                    net_cf=e["swap_cf"] - e["random_cf"],
                    net_orig=e["swap_orig"] - e["random_orig"],
                    delta_orig=e["swap_orig"] - e["clean_orig"],
                    net_margin=x.swap_margin - x.random_margin,
                )
            rows.extend(
                summarize(
                    "sites", dict(site=site, loop=t), groups_of(d), effects, matched(d)
                )
            )
    save(OUT / "sites_summary.csv", rows)
    return pd.DataFrame(rows)


def fork(suffix):
    arms = ["clean", "self", "donor", "random"]
    data = read("fork", [], 1104, arms, suffix)
    if suffix:
        for x in data.values():
            assert x["self"].equals(x.clean) and x.self_margin.equals(x.clean_margin)
    rows = []
    for task, n, g in [("entity", 524, 217), ("final", 580, 217), ("both", 56, 16)]:
        effects = {}
        for m, x in data.items():
            x = x[(x.index.get_level_values("task") == "bridge") == (task == "entity")]
            e = pd.DataFrame(indicators(x, arms))
            if task == "both":
                grp = e.groupby(level=["group", "pair", "i"])
                counts = grp.size()
                assert counts.max() == 2 and counts.min() == 1
                e = grp.min()[counts == 2]
            assert len(e) == n and e.index.get_level_values(0).nunique() == g
            effects[m] = dict(
                e,
                net_cf=e.donor_cf - e.random_cf,
                net_orig=e.donor_orig - e.random_orig,
            )
        sub = effects["base"]["clean_orig"] & effects["post"]["clean_orig"]
        rows.extend(
            summarize(
                "fork",
                dict(batch="joint" if suffix else "separate", task=task),
                e.index.get_level_values(0),
                effects,
                sub,
            )
        )
    return pd.DataFrame(rows)


LABELS = {
    "base": "Base",
    "post": "后训练",
    "chat": "后训练聊天",
    "post_minus_base": "后训练减 Base",
}
SITES = {
    "name": "起点名字",
    "question": "问句其余部分",
    "options": "选项和提示",
    "answer": "作答位置",
}
TASKS = {
    "bridge": "第一问",
    "final": "终答",
    "sites": "三跳查表",
    "entity": "桥接实体",
    "both": "两个追问都跟随",
}
MODELS_HEADER = [LABELS[m] for m in MODELS]


def ci(r, key, scale=1):
    nd = 0 if scale == 10 else 1
    v, lo, hi = [getattr(r, key + "_" + k) * scale for k in ("pp", "lo", "hi")]
    return f"{v:+.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]".replace("-", "−")


def render(normal, b, s, f):
    sections = [
        "# Inkling 2 Mini 的逐题配对结果",
        "两个版本读相同纯文本，最后一列的差值都用后训练版减 Base。后训练聊天只用来检查输入格式。模型读完题目、五个选项和作答提示，取五个字母中分数最高的一项。前两轮直接使用模型自带的输出层提前作答，第三轮是正常作答。所有区间均为按题对、整表或共享桥接实体对重抽 10,000 次的逐项 95% 区间，未校正多重比较。",
        "## 正常答对题数",
        "第一问要求选出桥接实体，终答要再用这个实体回答一个追问。三跳查表每次从一个名字出发，连续查询三张表。均为五选一，均匀随机猜测的期望答对率为 20%。差值的单位是百分点。",
    ]
    data = []
    for (task, t), x in normal.groupby(["task", "loop"], sort=False):
        d = x.set_index("model")
        data.append(
            [
                TASKS[task],
                t,
                int(x.n.iloc[0]),
                *[int(d.loc[m].correct_n) for m in MODELS],
                ci(d.loc[DIFF], "correct"),
            ]
        )
    sections.append(
        table(["任务", "轮次", "问题数", *MODELS_HEADER, "差值 [95% 区间]"], data)
    )
    for subset, note in [
        ("all", "全部问题"),
        ("both_correct", "两版纯文本正常都答对的问题"),
    ]:
        sections += [
            "## 实验三　" + note,
            "第一轮结束后开始替换。每格依次为选原答案题数、选配对答案题数。最后两列为相对正常运行的变化量在两个版本间的差，单位为百分点。读出前还原写过的位置，单独看已经传到其他位置的影响。",
        ]
        data = []
        part = b[(b.subset == subset) & (b.view == "transmitted")]
        for (site, r), x in part.groupby(["site", "restore"], sort=False):
            d = x.set_index("model")
            if site == "question_reference" and r == 0:
                data.append(
                    [
                        "正常",
                        int(x.n.iloc[0]),
                        *[
                            f"{d.loc[m].clean_orig_n} / {d.loc[m].clean_cf_n}"
                            for m in MODELS
                        ],
                        "—",
                        "—",
                    ]
                )
            location = "第一问和指代句" if site == "question_reference" else "通用指令"
            cond = "持续替换" if r == 0 else f"第 {r} 轮结束恢复"
            data.append(
                [
                    location + "，" + cond,
                    int(x.n.iloc[0]),
                    *[
                        f"{d.loc[m].chosen_orig_n} / {d.loc[m].chosen_cf_n}"
                        for m in MODELS
                    ],
                    ci(d.loc[DIFF], "delta_orig"),
                    ci(d.loc[DIFF], "delta_cf"),
                ]
            )
        sections.append(
            table(
                [
                    "位置和操作",
                    "问题数",
                    *MODELS_HEADER,
                    "原答案变化之差",
                    "配对答案变化之差",
                ],
                data,
            )
        )
        data = []
        for _, x in part.query("site=='question_reference' and restore==2").groupby(
            "model", sort=False
        ):
            row = x.iloc[0]
            data.append([LABELS[row.model], ci(row, "recover_orig")])
        sections.append(
            table(
                [
                    "版本",
                    "第 2 轮结束恢复相对持续替换，选原答案增加的百分点 [95% 区间]",
                ],
                data,
            )
        )
        sections += [
            "## 实验五　" + note,
            "每格依次为替换和等幅随机扰动后选择配对答案的题数，括号内为前者减后者。最后一列为两版净增量之差，单位为题。每次只在指定轮结束时替换一次，始终在第三轮后作答。",
        ]
        data = []
        for (site, t), x in s[s.subset == subset].groupby(["site", "loop"], sort=False):
            d = x.set_index("model")
            net = d.loc[DIFF]
            data.append(
                [
                    SITES[site],
                    t,
                    int(net.n),
                    *[
                        f"{d.loc[m].swap_cf_n} / {d.loc[m].random_cf_n} ({d.loc[m].net_cf_n:+d})"
                        for m in MODELS
                    ],
                    f"{net.net_cf_n:+d} [{net.net_cf_lo * net.n / 100:.1f}, {net.net_cf_hi * net.n / 100:.1f}]",
                ]
            )
        sections.append(
            table(
                ["位置", "轮次", "问题数", *MODELS_HEADER, "净增题数之差 [95% 区间]"],
                data,
            )
        )
        sections += [
            "## 只换消息　" + note,
            "每格为正常时选原答案的题数，以及在正常、自身复制、供体替换、随机对照下选配对答案的题数。净效应为供体替换减随机对照，单位为百分点。双关系行要求两问均命中相应目标。分批和同批均只在第二轮结束时换第一问及固定确认语的消息。",
        ]
        data = []
        for (batch, task), x in f[f.subset == subset].groupby(
            ["batch", "task"], sort=False
        ):
            for row in x.itertuples():
                data.append(
                    [
                        "同批" if batch == "joint" else "分批",
                        TASKS[task],
                        f"{row.n} / {row.groups}",
                        LABELS[row.model],
                        row.clean_orig_n if row.model != DIFF else "—",
                        f"{row.clean_cf_n} / {row.self_cf_n} / {row.donor_cf_n} / {row.random_cf_n}"
                        if row.model != DIFF
                        else "—",
                        ci(row, "net_cf"),
                    ]
                )
        sections.append(
            table(
                [
                    "前缀",
                    "目标",
                    "问题数 / 组数",
                    "版本",
                    "正常选原答案",
                    "选配对答案，正常 / 自身 / 供体 / 随机",
                    "净效应 [95% 区间]",
                ],
                data,
            )
        )
    sections += [
        "## 数据说明",
        "全部题目为主结果。两版均答对按同一方向、同一任务的正常第三轮结果筛选，双关系须两版都答对两个追问。只根据纯文本筛选，聊天模板下不一定答对。子集用入选题所在的组重抽，并按每次抽到的题数重算比例。分批和同批复算各自按正常答案筛选。各项区间保留两个版本、各个条件和组内问题间的配对。若样本中没有不一致项，经验区间可退化为零，不能用作等效性证明。",
        "CSV 中 orig 指原答案，cf 指配对答案。后缀 n 为题数，pp 为比例乘以 100 或百分点变化，lo 与 hi 为相同量纲的区间端点。delta 相对正常运行，net 相对随机对照，recover 相对持续替换。margin 是配对答案分数减原答案分数，shift 和 net 分别相对正常及随机条件，未做跨模型校准。direct 允许最后的输出层直接看到写入位置，transmitted 在读出前先还原写过的位置。restore 为 0 表示持续替换。",
        "[正常作答](normal.csv) · [实验三全部条件](bridge_summary.csv) · [实验五全部条件](sites_summary.csv) · [消息替换](fork_summary.csv) · [复现](reproduce.md)",
    ]
    (OUT / "tables.md").write_text("\n\n".join(sections) + "\n")


def components():
    verify("bridge", models=MODELS[:2], stem="_components")
    data = read(
        "bridge", ["part"], 528, ["clean", "swap"], models=MODELS[:2], file="components"
    )
    main = read("bridge", ["site", "restore"], 1056, ["clean", "transmitted", "direct"])
    ref = select("bridge", main, "question_reference", 0)
    rows = []
    effects = {}
    for part in ("fixed", "messages", "both"):
        d = select("bridge", data, part)
        effects[part] = {}
        for m, x in d.items():
            pd.testing.assert_frame_equal(
                x[["orig", "cf", "clean", "clean_margin"]],
                ref[m][["orig", "cf", "clean", "clean_margin"]],
            )
            e = indicators(x, ["clean", "swap"])
            effects[part][m] = dict(
                **e,
                delta_cf=e["swap_cf"] - e["clean_cf"],
                delta_orig=e["swap_orig"] - e["clean_orig"],
            )
        rows.extend(
            summarize(
                "bridge", dict(part=part), groups_of(d), effects[part], matched(d)
            )
        )
    diff = {
        m: {
            k: effects["both"][m][k]
            - effects["fixed"][m][k]
            - effects["messages"][m][k]
            for k in ("delta_cf", "delta_orig")
        }
        for m in MODELS[:2]
    }
    rows.extend(
        summarize("bridge", dict(part="interaction"), groups_of(d), diff, matched(d))
    )
    save(OUT / "components_summary.csv", rows)
    return pd.DataFrame(rows)


def suffix():
    models = MODELS + ("basechat",)
    verify("sites", models=models, stem="_suffix")
    data = read(
        "sites",
        ["site", "loop"],
        5000,
        ["clean", "swap", "random"],
        models=models,
        file="suffix",
    )
    original = read("sites", ["site", "loop"], 12000, ["clean", "swap", "random"])
    rows = []
    for site in ("options", "choices", "cue", "answer", "suffix"):
        d = select("sites", data, site, 3)
        effects = {}
        for m, x in d.items():
            if site in ("options", "answer") and m in original:
                pd.testing.assert_frame_equal(x, original[m].loc[(site, 3)])
            assert x.clean.equals(data[m].loc[("answer", 3)].clean)
            e = indicators(x, ["clean", "swap", "random"])
            effects[m] = dict(
                **e,
                net_cf=e["swap_cf"] - e["random_cf"],
                net_orig=e["swap_orig"] - e["random_orig"],
            )
        rows.extend(summarize("sites", dict(site=site), groups_of(d), effects))
    save(OUT / "suffix_summary.csv", rows)
    return pd.DataFrame(rows)


def extra_tables(p, s):
    text = [
        "# 相同题目上的追加核查",
        "两项均为看到主实验结果后的探索。每次只改动一个轮次，保留原来的留出题和评分方法。先在同一问题上求差，按题对或表重抽 10,000 次，报告逐项 95% 区间。",
        "## 第二轮到第三轮传什么？",
        "模型读完两个问题、五个选项和作答提示，第三轮后选分数最高的字母。两个纯文本版本在第二轮结束时交换第一问和指代句的部分或全部状态，进入最终输出层前还原交换位置。表中是相对不干预时选择配对答案增加的百分点。最后一行是两部分同时替换的变化减去分别替换的两项变化之和。",
    ]
    for sub in ("all", "both_correct"):
        a = []
        for key, label in [
            ("fixed", "仅固定输入"),
            ("messages", "仅循环消息"),
            ("both", "两者一起"),
            ("interaction", "同时替换减两项之和"),
        ]:
            x = p[(p.subset == sub) & (p.part == key)].set_index("model")
            a.append(
                [
                    label,
                    int(x.loc["base"].n),
                    *[ci(x.loc[m], "delta_cf") for m in ("base", "post", DIFF)],
                ]
            )
        text.append("全部题目" if sub == "all" else "两版正常都答对的方向")
        text.append(table(["操作", "问题数", "Base", "后训练", "后训练减 Base"], a))
    text += [
        "## 第三轮结束，选项和作答提示分别有多大作用？",
        "模型读完三张表、问题、五个选项和作答提示，第三轮后选分数最高的字母。四种输入条件使用相同的 1,000 个问题。每格是相对等幅随机对照多选配对答案的题数，另列正常答对题数。区间为逐项 95% 区间。提示从最后一个选项后的换行开始。Base 聊天是把后训练模板生成的同一串编号送给 Base 做敏感性检查。",
    ]

    def fmt(k):
        return ci(s[(s.model == k) & (s.site == "answer")].iloc[0], "clean_orig", 10)

    names = [
        ("base", "Base 纯文本"),
        ("post", "后训练纯文本"),
        ("basechat", "Base 聊天"),
        ("chat", "后训练聊天"),
        (DIFF, "纯文本后训练减 Base"),
        ("chat_diff", "聊天后训练减 Base"),
        ("format_base", "Base 聊天减纯文本"),
        ("format_post", "后训练聊天减纯文本"),
        ("interaction", "两版格式变化之差"),
    ]
    regions = [
        ("options", "选项和提示，不含最后位置"),
        ("choices", "仅五个选项"),
        ("cue", "仅固定提示，不含最后位置"),
        ("answer", "仅最后位置"),
        ("suffix", "固定提示含最后位置"),
    ]
    for pairs in (names[:4], names[4:]):
        a = [["正常答对", *[fmt(k) for k, _ in pairs]]]
        for key, label in regions:
            x = s[s.site == key].set_index("model")
            a.append([label, *[ci(x.loc[k], "net_cf", 10) for k, _ in pairs]])
        text.append(table(["每千题的题数或题数差", *[label for _, label in pairs]], a))
    text += [
        "两版格式变化之差等于后训练版的聊天减纯文本变化，再减去 Base 的同一变化。不能把不同位置的干预效应相加。",
        "[第一问分解方案](components_protocol.md) · [数据](components_summary.csv) · [选项拆分方案](suffix_protocol.md) · [数据](suffix_summary.csv) · [复现](reproduce.md)",
    ]
    (OUT / "additional.md").write_text("\n\n".join(text) + "\n")


def main():
    for task in SEEDS:
        verify(task)
    rows = []
    b = bridge(normal("bridge", rows))
    s = sites(normal("sites", rows))
    verify("fork", "_joint")
    f = pd.concat([fork(""), fork("_joint")], ignore_index=True)
    save(OUT / "fork_summary.csv", f)
    save(OUT / "normal.csv", rows)
    render(pd.DataFrame(rows), b, s, f)
    extra_tables(components(), suffix())


if __name__ == "__main__":
    main()
