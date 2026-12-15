"""Score the complete three-pass cohorts and recover depth-specific archived results."""

import argparse
import gzip
import json
import math

import numpy as np
import pandas as pd
from analyze_paired_multihop import check, prospective_effects
from paper_depths import VAR
from paper_depths import VAR_LOOPS as R
from scipy.stats import rankdata
from score_review2 import OUT as OLD
from score_review2 import (
    bootstrap,
    bridge,
    interval,
    math_questions,
    read_run,
    save,
    sites,
    stability,
)
from score_review2_pass_c import groups

RESULTS = OLD.parent
OUT = RESULTS / "varloop3"


def load(name):
    with gzip.open(OUT / (name + ".json.gz"), "rt") as f:
        return json.load(f)


def read(path):
    with gzip.open(path, "rt") as f:
        return list(map(json.loads, f))


def summarize(own, matched, metric, *, hits=False):
    own = np.array(own)
    diff = 100 * (own - np.array(matched))
    row = dict(
        model=VAR,
        metric=metric,
        n=len(own),
        own=own.mean(),
        matched=np.mean(matched),
        net_pp=diff.mean(),
        **interval(bootstrap(diff, 121402, 5000), "pp"),
    )
    if hits:
        row.update(hits=own.sum())
    else:
        row.update(higher=int((diff > 0).sum()))
    return row


def math_scores():
    data, beam, lp = map(load, ("math", "beam", "matched"))
    q = math_questions()
    g, first, depth = (data[key] for key in ("greedy", "first", "depth"))
    archive = read_run(VAR, "greedy")
    assert (
        q.keys()
        == g.keys()
        == archive.keys()
        == first.keys()
        == beam.keys()
        == lp.keys()
        == depth.keys()
    )
    assert (
        len(g) == 714
        and data["metadata"]["loops"] == R
        and max(data["metadata"]["max_error"]) < 1e-4
    )
    stratum = groups(q)
    gold = {k: v[1] for k, v in q.items()}
    candidates = {k: beam[k]["numbers"] for k in q}
    assert all(len(set(a)) == 5 for a in candidates.values())
    assert all(len(g[k]) == len(first[k]) == len(depth[k][gold[k]]) == R for k in q)
    transitions, measures, probabilities = [], [], []

    def answer(row):
        return row["answer"] if row["how"] == "done" else None

    prev = None
    for t in range(R):
        p = np.array([math.exp(depth[k][gold[k]][t]) for k in q])
        if prev is None:
            prev = p
        delta = 100 * (p - prev)
        transitions.append(
            dict(
                loop=t + 1,
                n=len(q),
                mean_probability=p.mean(),
                change_from_first_pp=delta.mean(),
                **interval(bootstrap(delta, 121402, 5000), "pp"),
                correct=sum(answer(g[k][t]) == gold[k] for k in q),
                archive_correct=sum(answer(archive[k][t]) == gold[k] for k in q),
                different=sum(answer(g[k][t]) != answer(archive[k][t]) for k in q),
            )
        )
    save(OUT / "numeric_depth.csv", transitions)
    final = {k: answer(g[k][-1]) for k in q}
    corrected = [k for k in q if answer(g[k][0]) != gold[k] and final[k] == gold[k]]
    valid = [k for k in q if final[k] is not None]
    target = {k: first[k][-1][0] for k in q}
    tokens = {k: first[k][0] for k in q}
    bank = dict(
        first=(tokens, target, q),
        first_corrected=(tokens, target, corrected),
        full=(candidates, final, valid),
        full_all=(candidates, final, q),
        full_corrected=(candidates, gold, corrected),
        gold=(candidates, gold, q),
    )
    for i in range(5):
        bank[f"gold_rank_{i + 1}"] = ({k: candidates[k][i : i + 1] for k in q}, gold, q)
    donors = {k: [j for j in stratum[k] if j != k] for k in q}
    for metric, (options, y, keys) in bank.items():
        own = [y[k] in options[k] for k in keys]
        matched = [np.mean([y[k] in options[j] for j in donors[k]]) for k in keys]
        measures.append(summarize(own, matched, metric, hits=True))
        if metric in ("gold", "full_corrected", "full"):
            own = [math.exp(lp[k][y[k]]) for k in keys]
            match = [np.mean([math.exp(lp[j][y[k]]) for j in donors[k]]) for k in keys]
            probabilities.append(summarize(own, match, metric))
    for file, new in [("summary", measures), ("matched_summary", probabilities)]:
        old = pd.read_csv(OLD / f"beam_pass_c/{file}.csv")
        all_models = pd.concat(
            [old[old.model != VAR], pd.DataFrame(new)], ignore_index=True
        )
        assert (
            all_models.model.nunique() == 7
            and all_models.groupby("metric").size().eq(7).all()
        )
        save(OUT / ("beam_" + file + ".csv"), all_models)
    cases = []
    for k in q:
        nums = candidates[k]
        rank = nums.index(gold[k]) + 1 if gold[k] in nums else 0
        cases.append(
            dict(
                key=k,
                gold=gold[k],
                first=answer(g[k][0]),
                last=final[k],
                corrected=k in corrected,
                rank_in_five=rank,
                possible_miss=beam[k]["possible_miss"],
                donors=len(donors[k]),
                p=math.exp(lp[k][gold[k]]),
                matched=np.mean([math.exp(lp[j][gold[k]]) for j in donors[k]]),
            )
        )
    save(OUT / "numeric_cases.csv", cases)


def interventions():
    val = json.loads((OUT / "validation.json").read_text())
    for task, n in (("bridge", 8), ("sites", 16)):
        assert val[task]["n"] == n and val[task]["choices_changed"] == 0
        assert val[task]["max_letter_error"] < 1e-4 and val[task]["max_error"] < 1e-4
    b = pd.read_csv(OUT / "bridge.csv")
    idx = ["id", "site"]
    assert set(b.restore) == {0, 2, 3}
    a = b[b.restore == 0].set_index(idx).sort_index()
    z = b[b.restore == R].set_index(idx).sort_index()
    assert a[["transmitted", "transmitted_margin"]].equals(
        z[["transmitted", "transmitted_margin"]]
    )
    s = pd.read_csv(OUT / "sites.csv")
    assert set(s.loop) == set(range(1, R + 1))
    for name, df, keys in [("bridge", b, ["id"]), ("sites", s, ["table", "query"])]:
        normal = pd.read_csv(OUT / f"{name}_clean.csv")
        normal = normal[normal.loop == R]
        if name == "bridge":
            normal = normal[normal.task == "final"]
        aligned = df.merge(normal, on=keys, validate="many_to_one")
        assert len(aligned) == len(df) and (aligned.clean == aligned.pred).all()
    bridge(OUT / "bridge", OUT / "bridge.csv", R)
    sites(OUT / "sites", OUT / "sites.csv", R)
    stability(OUT / "stability", OUT / "stability.csv")
    assert len(pd.read_csv(OUT / "stability/summary.csv")) == 10
    assert len(pd.read_csv(OUT / "stability/paired.csv")) == 8


def multihop():
    raw = pd.read_csv(RESULTS / f"paired_multihop/{VAR}.csv.gz")
    raw = raw[raw.arm.eq("composed") | (raw.loop <= 2 * R)].copy()
    check(raw, R)
    raw["ok"] = (raw.gold == raw.pred).astype(int)
    composed = raw[raw.arm.eq("composed")]

    def at(t):
        return composed[composed.loop.eq(t)].set_index("case_id").sort_index()

    early, late = at(R), at(2 * R)
    assert early.index.equals(late.index)
    fact = (
        raw[raw.arm.str.startswith("fact_") & raw.loop.eq(R)]
        .groupby("case_id")
        .ok.mean()
        .loc[early.index]
    )
    given = (
        raw[raw.arm.eq("bridges_given") & raw.loop.eq(R)]
        .set_index("case_id")
        .loc[early.index]
    )
    stats = []
    for h in (0, 2, 3, 4):
        use = early.index[early.hop == h] if h else early.index
        known = use[fact.loc[use] == 1]
        diff = late.ok.loc[use] - early.ok.loc[use]
        stats.append(
            dict(
                hops=h,
                n=len(use),
                single=at(1).ok.loc[use].sum(),
                default=early.ok.loc[use].sum(),
                twice=late.ok.loc[use].sum(),
                fixes=(diff > 0).sum(),
                losses=(diff < 0).sum(),
                given=given.ok.loc[use].sum(),
                known=len(known),
                known_default=early.ok.loc[known].sum(),
                known_twice=late.ok.loc[known].sum(),
            )
        )
    save(OUT / "multihop.csv", stats)
    rows = list(early.groupby("group", sort=True).indices.values())
    draws = np.random.default_rng(95121).integers(len(rows), size=(1200, len(rows)))
    resamples = [np.concatenate([rows[i] for i in sample]) for sample in draws]
    save(
        OUT / "movement.csv",
        prospective_effects(VAR, "R_to_2R", early, late, resamples),
    )


def generation():
    from score_token_positions import summary

    save(
        OUT / "positions.csv",
        summary(VAR, read(OUT / f"token_positions/{VAR}.jsonl.gz")),
    )
    from score_natural_profile import early_late, extended, metrics, score_one

    live, replay, _, audit, layers = score_one(OUT / "natural_profile", VAR, None)
    save(OUT / "profile_check.csv", [audit])
    save(OUT / "profile_layers.csv", layers)
    save(OUT / "profile_early_late.csv", list(early_late(VAR, live)))
    save(OUT / "profile_extended.csv", [extended(VAR, replay)])
    save(
        OUT / "profile_steps.csv",
        [*metrics(VAR, "live", live), *metrics(VAR, "replay32", replay)],
    )
    top, step, qid = live["top"], live["step"], live["qid"]
    assert len(set(qid)) == 48 and top.shape == (len(qid), R)
    save(
        OUT / "online.csv",
        [
            dict(
                start=i,
                end=i + 1,
                positions=len(qid),
                flips=(top[:, i] != top[:, i - 1]).sum(),
                flip_fraction=(top[:, i] != top[:, i - 1]).mean(),
                median_step=np.median(step[:, i - 1]),
            )
            for i in range(1, R)
        ],
    )
    spans = []
    for name, p in [
        ("three_loop_selection", OUT / "subject"),
        ("archived_selection", OUT),
    ]:
        table = pd.DataFrame(read(p / "steer2_span.jsonl.gz"))
        assert len(table) == 1350 and table.key.nunique() == 150
        for (k, scope, when), group in table.groupby(["k", "scope", "when"]):
            assert len(group) == 150
            spans.append(
                dict(
                    cohort=name,
                    k=k,
                    scope=scope,
                    when=when,
                    n=len(group),
                    **group.category.value_counts().to_dict(),
                )
            )
    save(OUT / "spans.csv", pd.DataFrame(spans).fillna(0))


def position_checks():
    from score_token_positions import rollout

    _, sampled = rollout(VAR)
    x = pd.read_csv(OUT / f"token_positions/{VAR}_suffix_check.csv")
    assert len(x) == 144 and set(x.loop) == {1, R}
    save(
        OUT / "position_checks.csv",
        [
            dict(
                **sampled,
                suffix_checks=len(x),
                top_equal=x.top_equal.sum(),
                max_change=x.prob_change.abs().max(),
            )
        ],
    )


def controls():
    from score_review_edits import layer_results

    sel = RESULTS / "review_layers/selection.json"
    (OUT / "selection.json").write_bytes(sel.read_bytes())
    layer_results(pd.read_csv(OUT / "edits.csv"), OUT)
    table = pd.read_csv(OUT / "restore.csv")
    assert (
        len(table) == 1760
        and not table.duplicated(["id", "arm", "restore", "task"]).any()
    )
    switch = pd.read_csv(OUT / "text_switch.csv")
    assert len(switch) == 352
    table["matched"] = table.pred == table.cf
    records = []
    for (task, arm, restore), df in table.groupby(["task", "arm", "restore"]):
        assert len(df) == 176
        records.append(
            dict(
                task=task, arm=arm, restore=restore, n=len(df), matched=df.matched.sum()
            )
        )
    for task, df in switch.groupby("task"):
        records.append(
            dict(
                task=task,
                arm="text",
                restore="none",
                n=len(df),
                matched=(df.pred == df.cf).sum(),
            )
        )
    save(OUT / "transfer.csv", records)


def trajectory():
    from loop_roles_data import load_items
    from score_loop_roles import exp1, exp2_native

    rows = load_items()
    archive = {
        k: read_run(VAR, file)
        for k, file in [("ans", "answer_pos"), ("greedy", "greedy"), ("cands", "cands")]
    }
    info, steps = exp1(VAR, archive, rows)
    info.update(exp2_native(VAR, archive, rows))
    info.update(default_loops=R, source="loop_roles")
    (OUT / "trajectory.json").write_text(json.dumps(info, indent=2) + "\n")
    save(OUT / "transitions.csv", steps)


def archived():
    kv = pd.read_csv(RESULTS / f"kv_rounds/{VAR}-r{R}/item_scores.csv")
    assert len(kv) == 128 * (R + 1) and not kv.duplicated(["id", "source"]).any()
    save(
        OUT / "kv.csv", kv.groupby("source").correct.agg(["size", "sum"]).reset_index()
    )
    coda = pd.read_csv(RESULTS / "loop_evidence/coda_observations.csv")
    coda = coda[coda.loop.eq(R)]
    save(
        OUT / "coda.csv",
        coda.groupby("dataset")[["core_relative_step", "coda_relative_step"]]
        .median()
        .reset_index(),
    )
    data = [
        json.loads(s)
        for s in (RESULTS / f"coda_more_math/{VAR}.jsonl").read_text().splitlines()
    ]
    assert len(data) == 450
    design = np.column_stack(
        (
            np.ones(len(data)),
            rankdata([len(x["question"].split()) for x in data]),
            rankdata([len(x["values"]) for x in data]),
            [x["dataset"] == "SVAMP" for x in data],
        )
    )

    def residual(a):
        v = rankdata(a)
        return v - design @ np.linalg.lstsq(design, v, rcond=None)[0]

    right = residual(
        [x["scores"][R - 1]["top_id"] == x["target_ids"][-1] for x in data]
    )
    save(
        OUT / "coda_correlations.csv",
        [
            dict(
                loop=R,
                n=len(data),
                field=f,
                rho=np.corrcoef(right, residual([x["scores"][R - 1][f] for x in data]))[
                    0, 1
                ],
            )
            for f in ("tv", "prefix_step")
        ],
    )


if __name__ == "__main__":
    tasks = {
        "math": math_scores,
        "interventions": interventions,
        "multihop": multihop,
        "generation": generation,
        "archived": archived,
        "controls": controls,
        "trajectory": trajectory,
        "position_checks": position_checks,
    }
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks", nargs="*", default=list(tasks))
    for task in p.parse_args().tasks:
        tasks[task]()
        print("scored", task, flush=True)
