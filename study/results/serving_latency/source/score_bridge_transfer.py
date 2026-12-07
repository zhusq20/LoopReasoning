"""Freeze development-only settings and estimate paired held-out bridge/final transfer."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/bridge_transfer"
KEY = ["source", "site", "patch_loop", "mode"]
SITES = ["last", "reference", "question_reference"]
MODES = ["messages", "pulse", "sustained"]
SOURCES = ["implicit", "entity_only"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_stage(stage):
    files = list(OUT.glob(f"{stage}_*_of_*.csv"))
    counts = {int(f.stem.split("_")[-1]) for f in files}
    if len(counts) != 1:
        raise ValueError(f"No unique completed shard set for {stage}")
    n = counts.pop()
    frame = pd.concat(
        [
            pd.read_csv(OUT / f"{stage}_{i}_of_{n}.csv", keep_default_na=False)
            for i in range(n)
        ],
        ignore_index=True,
    )
    assert not frame.duplicated(["id", "task", *KEY, "arm", "read_loop", "view"]).any()
    assert frame.pred.isin(range(5)).all() and np.isfinite(frame.margin).all()
    return frame


def splits():
    rows = [
        json.loads(x)
        for x in (ROOT / "data/natural_chains.jsonl").read_text().splitlines()
    ]
    groups = sorted(
        {r["group"] for r in rows},
        key=lambda g: hashlib.sha256(
            ("bridge-transfer-3771/" + g).encode()
        ).hexdigest(),
    )
    assert len(groups) == 128
    return {"dev": groups[:40], "heldout": groups[40:]}


def endpoint_absent():
    rows = [
        json.loads(x)
        for x in (ROOT / "data/natural_chains.jsonl").read_text().splitlines()
    ]
    first = {r["case_id"]: r for r in rows if r["arm"] == "fact1"}
    second = {r["case_id"]: r for r in rows if r["arm"] == "fact2"}

    def words(text):
        return (
            " "
            + " ".join(
                re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
            )
            + " "
        )

    result = {}
    for i, receiver in first.items():
        donor_id = next(j for j in receiver["pair"] if j != i)
        donor, final = first[donor_id], second[donor_id]
        prefixes = [
            donor["prompt"][: donor["query_end"]],
            "The answer is " + donor["options"][donor["gold"]] + ".",
            "The answer is " + receiver["options"][receiver["gold"]] + ".",
        ]
        names = [final["options"][final["gold"]], final["chain"][-1][-1]]
        result[i] = all(
            words(name) not in words(prefix) for name in names for prefix in prefixes
        )
    return pd.Series(result)


def select():
    full = read_stage("dev")
    original = full[full.arm.eq("clean")].set_index("id").sort_index()
    sp = splits()
    assert set(original.group) == set(sp["dev"]) and set(full.task) == {"bridge"}
    assert len(original) == 80 and original.groupby("group").size().eq(2).all()
    eligible = original.pred.eq(original.original)
    out = []
    for key, df in full[full.arm.ne("clean")].groupby(KEY):
        p = df.pivot(index="id", columns="arm", values="pred").loc[original.index]
        assert p.notna().all().all() and len(p) == 80
        target = p.target.eq(original.cf)
        orth = p.orthogonal.eq(original.cf)
        nt = int((eligible & target).sum())
        no = int((eligible & orth).sum())
        den = int(eligible.sum())
        out.append(
            dict(
                zip(KEY, key),
                n=len(p),
                clean_bridge_correct=den,
                target_switch=nt,
                sham_switch=no,
                net=nt - no,
                switch_rate=nt / den,
                advantage=(nt - no) / den,
            )
        )
    scores = pd.DataFrame(out)
    assert len(scores) == 72
    scores["qualifies"] = (scores.switch_rate >= 0.25) & (scores.advantage >= 0.20)
    scores.to_csv(OUT / "dev_candidates.csv", index=False)
    choices = []
    for source, part in scores.groupby("source", sort=False):
        passed = part[part.qualifies]
        if not passed.empty:
            mode = next(m for m in MODES if m in set(passed["mode"]))
            part = passed[passed["mode"].eq(mode)]
        row = (
            part.assign(
                span=part.site.map(SITES.index), morder=part["mode"].map(MODES.index)
            )
            .sort_values(
                ["net", "target_switch", "span", "patch_loop", "morder"],
                ascending=[False, False, True, True, True],
            )
            .iloc[0]
        )
        choices.append([row.source, row.site, int(row.patch_loop), row["mode"]])
    bundle = dict(
        settings=choices,
        split=sp,
        protocol_sha256=sha(OUT / "protocol.md"),
        inference_sha256=sha(ROOT / "bridge_transfer.py"),
        dev_candidates_sha256=sha(OUT / "dev_candidates.csv"),
    )
    path = OUT / "selection.json"
    if path.exists() and json.loads(path.read_text()) != bundle:
        raise ValueError("Frozen selection differs from recomputation")
    path.write_text(json.dumps(bundle, indent=2) + "\n")
    print(scores.merge(pd.DataFrame(choices, columns=KEY)).to_string(index=False))


def score():
    lock = json.loads((OUT / "selection.json").read_text())
    assert (
        sha(OUT / "protocol.md") == lock["protocol_sha256"]
        and sha(OUT / "dev_candidates.csv") == lock["dev_candidates_sha256"]
    )
    assert sha(ROOT / "bridge_transfer.py") == lock["inference_sha256"]
    obs = read_stage("heldout")
    clean = (
        obs[obs.arm.eq("clean") & obs.read_loop.eq(5)]
        .set_index(["id", "task"])
        .sort_index()
    )
    assert set(clean.group) == set(lock["split"]["heldout"])
    base = clean.xs("bridge", level="task")
    ids = base.index
    assert len(ids) == 176 and base.groupby("group").size().eq(2).all()
    groups = base.groupby("group", sort=True).indices
    members = np.stack(list(groups.values()))
    boot = members[
        np.random.default_rng(18417).integers(len(groups), size=(10000, len(groups)))
    ].reshape(10000, -1)

    def stat(v, use):
        vec = np.asarray(v, dtype=float)
        mask = np.asarray(use, dtype=bool)
        n = mask.sum()
        if not n:
            return dict(n=0, estimate=np.nan, low=np.nan, high=np.nan)
        denom = mask[boot].sum(axis=1)
        draws = (vec * mask)[boot].sum(axis=1)[denom > 0] / denom[denom > 0]
        return dict(
            n=n,
            estimate=vec[mask].mean(),
            low=np.quantile(draws, 0.025),
            high=np.quantile(draws, 0.975),
        )

    assert set(
        map(tuple, obs[obs.arm.eq("target")][KEY].drop_duplicates().values)
    ) == set(map(tuple, lock["settings"]))
    cols = ["group", "original", "cf"]
    assert obs.groupby(["id", "task"])[cols].nunique().eq(1).all().all()
    all_ids = np.ones(len(ids), bool)
    effects = []
    timing = []
    records = []
    arms = []
    for source, site, t, mode in lock["settings"]:
        part = obs[
            obs.source.eq(source)
            & obs.site.eq(site)
            & obs.patch_loop.eq(t)
            & obs["mode"].eq(mode)
        ]
        assert len(part) == len(ids) * 2 * 2 * 2 * (6 - t)
        for view in ["ordinary", "restored"]:
            case = pd.DataFrame({"group": base.group}, index=ids)
            trajectory = {}
            for task in ["bridge", "final"]:
                ref = clean.xs(task, level="task").loc[ids]
                case[task + "_clean"] = ref.pred
                case[task + "_orig"] = ref.original
                case[task + "_cf"] = ref.cf
                for d in range(t, 6):
                    filt = part[
                        part.task.eq(task) & part.read_loop.eq(d) & part.view.eq(view)
                    ]
                    zv = filt.pivot(index="id", columns="arm", values="pred").loc[ids]
                    margin = filt.pivot(index="id", columns="arm", values="margin").loc[
                        ids
                    ]
                    assert zv.notna().all().all() and len(filt) == 2 * len(ids)
                    direct = zv.target.eq(ref.cf).astype(int)
                    trajectory[task, d] = zv.target
                    sham = zv.orthogonal.eq(ref.cf).astype(int)
                    net = direct - sham
                    if d == t:
                        initial = net
                    if d == t and view == "restored":
                        clean_at = (
                            obs[
                                obs.task.eq(task)
                                & obs.arm.eq("clean")
                                & obs.read_loop.eq(t)
                            ]
                            .set_index("id")
                            .loc[ids]
                        )
                        assert (zv.target == clean_at.pred).all() and (
                            zv.orthogonal == clean_at.pred
                        ).all()
                    for metric, values in [
                        ("cf_advantage", net),
                        ("advantage_change_since_patch", net - initial),
                        ("margin_advantage", margin.target - margin.orthogonal),
                    ]:
                        timing.append(
                            dict(
                                source=source,
                                view=view,
                                task=task,
                                read_loop=d,
                                metric=metric,
                                target=int(direct.sum()),
                                orthogonal=int(sham.sum()),
                                **stat(values, all_ids),
                            )
                        )
                    if d == 5:
                        case[task + "_target"] = zv.target
                        case[task + "_orthogonal"] = zv.orthogonal
                        for arm in ("target", "orthogonal"):
                            pred = zv[arm]
                            arms.append(
                                dict(
                                    source=source,
                                    site=site,
                                    patch_loop=t,
                                    mode=mode,
                                    view=view,
                                    task=task,
                                    arm=arm,
                                    n=len(ids),
                                    cf=int(pred.eq(ref.cf).sum()),
                                    original=int(pred.eq(ref.original).sum()),
                                )
                            )
            bridge_ok = case.bridge_clean.eq(case.bridge_orig)
            final_ok = case.final_clean.eq(case.final_orig)
            switched = bridge_ok & case.bridge_target.eq(case.bridge_cf)
            eligible_early = np.zeros(len(ids), dtype=bool)
            for d in range(t, 5):
                eligible_early |= trajectory["bridge", d].eq(
                    case.bridge_cf
                ) & trajectory["final", d].eq(case.final_orig)
            case["bridge_switched"] = switched
            case["bridge_earlier_final_original"] = (
                bridge_ok & final_ok & eligible_early
            )
            case["source"] = source
            case["view"] = view
            records.append(case.reset_index())
            for tag, use in dict(
                all=all_ids,
                clean_bridge=bridge_ok,
                clean_both=bridge_ok & final_ok,
                distinct_letter_unstated_endpoint=case.bridge_cf.ne(case.final_cf)
                & endpoint_absent().loc[ids],
                bridge_earlier_final_original=case.bridge_earlier_final_original,
                bridge_switched=switched,
                bridge_switched_clean_final=switched & final_ok,
                bridge_not_switched=bridge_ok & ~switched,
            ).items():
                for task in ["bridge", "final"]:
                    target = case[task + "_target"].eq(case[task + "_cf"]).astype(int)
                    sham = case[task + "_orthogonal"].eq(case[task + "_cf"]).astype(int)
                    native = case[task + "_clean"].eq(case[task + "_cf"]).astype(int)
                    effects.append(
                        dict(
                            source=source,
                            view=view,
                            task=task,
                            subset=tag,
                            target=int(target[use].sum()),
                            orthogonal=int(sham[use].sum()),
                            target_only=int((target[use] > sham[use]).sum()),
                            orthogonal_only=int((sham[use] > target[use]).sum()),
                            baseline=int(native[use].sum()),
                            **stat(target - sham, use),
                        )
                    )
    textbase = obs[obs.arm.isin(["input", "clean"]) & obs.read_loop.eq(5)].assign(
        hit_cf=lambda x: x.pred.eq(x.cf), hit_orig=lambda x: x.pred.eq(x.original)
    )
    textbase.groupby(["source", "task"])[["id", "hit_cf", "hit_orig"]].agg(
        {"id": "size", "hit_cf": "sum", "hit_orig": "sum"}
    ).to_csv(OUT / "heldout_text.csv")
    for name, df in [
        ("effects", pd.DataFrame(effects)),
        ("arms", pd.DataFrame(arms)),
        ("timing", pd.DataFrame(timing)),
        ("cases", pd.concat(records)),
    ]:
        df.to_csv(OUT / f"paired_{name}.csv", index=False)
    print(
        pd.DataFrame(effects)
        .query("subset=='all' and view=='ordinary'")
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["select", "score"])
    if p.parse_args().stage == "select":
        select()
    else:
        score()
