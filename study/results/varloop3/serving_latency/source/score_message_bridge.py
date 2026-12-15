"""Nominate on search, confirm without reselection, and score only a qualified bank edit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from score_bridge_transfer import splits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/message_bridge"
KEY = ["source", "site", "schedule", "gain"]
SITES = ["mention", "followup", "first", "through_query"]
SOURCES = ["question", "named_context", "name_word"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze(name, obj):
    p = OUT / name
    if p.exists() and json.loads(p.read_text()) != obj:
        raise ValueError(f"Existing {name} differs")
    p.write_text(json.dumps(obj, indent=2) + "\n")


def load(part):
    files = sorted(OUT.glob(f"{part}_*_of_*.csv"))
    totals = {int(f.stem.split("_")[-1]) for f in files}
    assert len(totals) == 1
    n = totals.pop()
    assert set(files) == {OUT / f"{part}_{i}_of_{n}.csv" for i in range(n)}
    df = pd.concat(
        [pd.read_csv(f, dtype={"schedule": str}, keep_default_na=False) for f in files]
    )
    assert not df.duplicated(["id", "task", *KEY, "arm", "loop", "view"]).any()
    assert np.isfinite(df.margin).all() and df.pred.isin(range(5)).all()
    sp = splits()
    group = {
        "search": sp["dev"][:20],
        "confirm": sp["dev"][20:],
        "heldout": sp["heldout"],
    }[part]
    assert set(df.group) == set(group)
    if part != "heldout":
        assert (
            set(df.task) == {"bridge"} and df.id.nunique() == 40 and set(df.loop) == {5}
        )
    return df


def matches(df, key):
    return (df[KEY] == pd.Series(dict(zip(KEY, key)))).all(axis=1)


def dev_scores(df):
    clean = df[df.arm.eq("clean")].set_index("id")
    ids = clean[clean.pred == clean.orig].index
    records = []
    for key, d in df[df.arm.ne("clean")].groupby(KEY):
        row = dict(zip(KEY, key))
        row["n"] = len(ids)
        nets = []
        passed = True
        for view, v in d.groupby("view"):
            pred = v.pivot(index="id", columns="arm", values="pred")
            assert set(pred.index) == set(clean.index) and set(pred.columns) == {
                "target",
                "orthogonal",
            }
            pred = pred.loc[ids]
            cf = clean.loc[ids, "cf"]
            pos = int(pred.target.eq(cf).sum())
            neg = int(pred.orthogonal.eq(cf).sum())
            row.update({view + "_target": pos, view + "_control": neg})
            nets.append((pos - neg) / len(ids))
            passed = passed and pos / len(ids) >= 0.25 and nets[-1] >= 0.20
        assert len(nets) == 2
        records.append(dict(**row, qualifies=passed, min_advantage=min(nets)))
    return pd.DataFrame(records)


def ranked(scores):
    return scores.assign(
        writes=scores.schedule.str.len(),
        span=scores.site.map(SITES.index),
        source_order=scores.source.map(SOURCES.index),
    ).sort_values(
        ["writes", "gain", "min_advantage", "span", "schedule", "source_order"],
        ascending=[True, True, False, True, True, True],
        kind="stable",
    )


def config(row):
    return [row.source, row.site, row.schedule, int(row.gain)]


def search():
    scores = dev_scores(load("search"))
    assert len(scores) == 252
    scores.to_csv(OUT / "search_candidates.csv", index=False)
    nominations = []
    for source in SOURCES:
        part = scores[scores.source == source]
        passed = part[part.qualifies]
        if passed.empty:
            passed = part[part.min_advantage == part.min_advantage.max()]
        row = ranked(passed).iloc[0]
        nominations.append(dict(setting=config(row), eligible=bool(row.qualifies)))
    freeze(
        "nominations.json",
        dict(
            nominations=nominations,
            inference_sha256=sha(ROOT / "message_bridge.py"),
            protocol_sha256=sha(OUT / "protocol.md"),
            search_sha256=sha(OUT / "search_candidates.csv"),
            split=splits(),
        ),
    )
    print(nominations)


def confirm():
    no = json.loads((OUT / "nominations.json").read_text())
    assert (
        no["split"] == splits()
        and no["inference_sha256"] == sha(ROOT / "message_bridge.py")
        and no["protocol_sha256"] == sha(OUT / "protocol.md")
        and no["search_sha256"] == sha(OUT / "search_candidates.csv")
    )
    df = load("confirm")
    mask = df.arm.eq("clean")
    for entry in no["nominations"]:
        mask |= matches(df, entry["setting"])
    res = dev_scores(df[mask])
    res["passed_search"] = [
        next(e["eligible"] for e in no["nominations"] if e["setting"] == config(r))
        for _, r in res.iterrows()
    ]
    res.to_csv(OUT / "confirmation.csv", index=False)
    candidates = res[res.qualifies & res.passed_search]
    searched = pd.read_csv(OUT / "search_candidates.csv", dtype={"schedule": str})
    eligible = searched.merge(candidates[KEY], on=KEY)
    chosen = config(ranked(eligible).iloc[0]) if not eligible.empty else None
    freeze(
        "decision.json",
        dict(
            winner=chosen,
            split=no["split"],
            inference_sha256=no["inference_sha256"],
            nominations_sha256=sha(OUT / "nominations.json"),
            confirmation_sha256=sha(OUT / "confirmation.csv"),
        ),
    )
    print(res.to_string(index=False))
    print("winner", chosen)


def evaluate():
    lock = json.loads((OUT / "decision.json").read_text())
    assert (
        lock["winner"]
        and lock["confirmation_sha256"] == sha(OUT / "confirmation.csv")
        and lock["inference_sha256"] == sha(ROOT / "message_bridge.py")
    )
    df = load("heldout")
    mask = df.arm.ne("clean")
    assert matches(df[mask], lock["winner"]).all()
    clean = (
        df[df.arm.eq("clean") & df.loop.eq(5)].set_index(["id", "task"]).sort_index()
    )
    base = clean.xs("bridge", level="task")
    ids = base.index
    assert base.groupby("group").size().eq(2).all() and len(ids) == 176
    members = np.stack(list(base.groupby("group", sort=True).indices.values()))
    draws = members[
        np.random.default_rng(64961).integers(len(members), size=(10000, len(members)))
    ].reshape(10000, -1)

    def effect(target, orth, use):
        u = np.asarray(use, dtype=bool)
        x = np.asarray(target, dtype=int)
        y = np.asarray(orth, dtype=int)
        n = u.sum()
        den = u[draws].sum(1)
        estimates = ((x - y) * u)[draws].sum(1)[den > 0] / den[den > 0]
        return dict(
            n=n,
            target=x[u].sum(),
            control=y[u].sum(),
            difference=(x[u] - y[u]).mean() if n else np.nan,
            low=np.quantile(estimates, 0.025) if n else np.nan,
            high=np.quantile(estimates, 0.975) if n else np.nan,
        )

    rows = []
    timing = []
    cases = []
    for view, group in df[mask].groupby("view"):
        part = group[group.loop.eq(5)]
        tab = pd.DataFrame({"group": base.group})
        for task in ["bridge", "final"]:
            ref = clean.xs(task, level="task").loc[ids]
            tab[task + "_clean"] = ref.pred
            tab[task + "_orig"] = ref.orig
            tab[task + "_cf"] = ref.cf
            for arm in ("target", "orthogonal"):
                p = part[part.task.eq(task) & part.arm.eq(arm)].set_index("id").loc[ids]
                tab[task + "_" + arm] = p.pred
            for d, v in group[group.task.eq(task)].groupby("loop"):
                pred = v.pivot(index="id", columns="arm", values="pred").loc[ids]
                timing.append(
                    dict(
                        view=view,
                        task=task,
                        loop=d,
                        **effect(
                            pred.target.eq(ref.cf),
                            pred.orthogonal.eq(ref.cf),
                            np.ones(len(ids), bool),
                        ),
                    )
                )
        orig_bridge = tab.bridge_clean.eq(tab.bridge_orig)
        orig_final = tab.final_clean.eq(tab.final_orig)
        switched = orig_bridge & tab.bridge_target.eq(tab.bridge_cf)
        for name, subset in {
            "all": np.ones(len(ids), bool),
            "clean_bridge": orig_bridge,
            "clean_both": orig_bridge & orig_final,
            "switched": switched,
            "switched_clean_final": switched & orig_final,
        }.items():
            for task in ("bridge", "final"):
                cf = tab[task + "_cf"]
                rows.append(
                    dict(
                        view=view,
                        subset=name,
                        task=task,
                        baseline=int(tab[task + "_clean"].eq(cf)[subset].sum()),
                        **effect(
                            tab[task + "_target"].eq(cf),
                            tab[task + "_orthogonal"].eq(cf),
                            subset,
                        ),
                    )
                )
        cases.append(tab.assign(view=view).reset_index())
    for name, table in (
        ("effects", pd.DataFrame(rows)),
        ("timing", pd.DataFrame(timing)),
        ("cases", pd.concat(cases)),
    ):
        table.to_csv(OUT / f"heldout_{name}.csv", index=False)
    print(pd.DataFrame(rows).query("subset == 'all'").to_string(index=False))


def describe():
    """Paired uncertainty for fixed candidates in the confirmation half only."""
    lock = json.loads((OUT / "decision.json").read_text())
    assert lock["nominations_sha256"] == sha(OUT / "nominations.json")
    nominated = json.loads((OUT / "nominations.json").read_text())["nominations"]
    df = load("confirm")
    clean = df[df.arm.eq("clean")].set_index("id").sort_index()
    keep = clean.pred.eq(clean.orig)
    members = np.stack(list(clean.groupby("group", sort=True).indices.values()))
    sample = members[
        np.random.default_rng(64961).integers(len(members), size=(10000, len(members)))
    ].reshape(10000, -1)
    denom = keep.to_numpy()[sample].sum(axis=1)
    output = []
    for entry in nominated:
        key = entry["setting"]
        for view, part in df[matches(df, key)].groupby("view"):
            pred = part.pivot(index="id", columns="arm", values="pred").loc[clean.index]
            a, b = pred.target.eq(clean.cf) & keep, pred.orthogonal.eq(clean.cf) & keep
            net = a.astype(int) - b.astype(int)
            draws = net.to_numpy()[sample].sum(axis=1)[denom > 0] / denom[denom > 0]
            output.append(
                dict(zip(KEY, key))
                | dict(
                    view=view,
                    n=int(keep.sum()),
                    target=int(a.sum()),
                    control=int(b.sum()),
                    target_only=int((a & ~b).sum()),
                    control_only=int((b & ~a).sum()),
                    pairs_with_switch=clean.loc[a, "group"].nunique(),
                    advantage=net.sum() / keep.sum(),
                    low=np.quantile(draws, 0.025),
                    high=np.quantile(draws, 0.975),
                )
            )
    pd.DataFrame(output).to_csv(OUT / "confirmation_effects.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["search", "confirm", "heldout", "describe"])
    {"search": search, "confirm": confirm, "heldout": evaluate, "describe": describe}[
        p.parse_args().stage
    ]()
