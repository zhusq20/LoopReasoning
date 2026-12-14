"""Paired outcomes of W1.2 and W1.3. Only the archived predictions are needed."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent / "results"


def save(df, path):
    df.to_csv(path, index=False, float_format="%.9g")


def bounds(x):
    a = x.astype(float).groupby(level=0).mean().to_numpy()
    assert not np.isnan(a).any() and len(a) in [88, 500]
    rng = np.random.default_rng(18337)
    vals = a[rng.integers(len(a), size=(10000, len(a)))].mean(1)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return dict(diff_pp=100 * a.mean(), low_pp=100 * lo, high_pp=100 * hi)


def layer_results(df, out):
    assert len(df) == 6000 and set(df.arm) == {"target", "random", "clean"}
    sites = json.loads((out / "selection.json").read_text())["sites"]
    rows = []
    for hop, g in df.groupby("hop"):
        site = sites[hop - 1]
        assert (g.loop == site["loop"]).all() and (g.layer == site["layer"]).all()
        for m in ["probe", "next", "answer"]:
            pred = g.pivot(index=["table", "query"], columns="arm", values=m)
            assert pred.shape == (1000, 3) and not pred.isna().any().any()
            for label in ["cf", "orig"]:
                goal = g.pivot(
                    index=["table", "query"], columns="arm", values=m + "_" + label
                )
                assert (goal.nunique(axis=1) == 1).all()
                hit = pred == goal
                t, r = hit.target, hit.random
                rows.append(
                    dict(
                        hop=hop,
                        loop=site["loop"],
                        layer=site["layer"],
                        measure=m,
                        goal=label,
                        n=len(pred),
                        clean=hit.clean.sum(),
                        target=t.sum(),
                        random=r.sum(),
                        target_only=(t & ~r).sum(),
                        random_only=(~t & r).sum(),
                        **bounds(t.astype(int) - r.astype(int)),
                    )
                )
    save(pd.DataFrame(rows), out / "effects.csv")


def actual_switches(df):
    out = []
    for arm in ["target", "orthogonal"]:
        b = (df["bridge_" + arm] == df.bridge_cf) & (df.bridge_clean != df.bridge_cf)
        f = (df["final_" + arm] == df.final_cf) & (df.final_clean != df.final_cf)
        out.append(
            dict(
                arm=arm,
                n=len(df),
                both=(b & f).sum(),
                bridge_only=(b & ~f).sum(),
                final_only=(~b & f).sum(),
                neither=(~b & ~f).sum(),
                final_if_bridge=f[b].mean(),
                final_if_no_bridge=f[~b].mean(),
            )
        )
    return pd.DataFrame(out)


def restore_results(df, out):
    archived = pd.read_csv(BASE / "bridge_transfer/paired_cases.csv")
    old = (
        archived[(archived.source == "entity_only") & (archived["view"] == "ordinary")]
        .set_index(["group", "id"])
        .sort_index()
    )
    assert len(old) == 176 and len(df) == 176 * 10
    save(actual_switches(old), out / "switches.csv")
    check = []
    for (task, arm), g in df[df.restore == "none"].groupby(["task", "arm"]):
        a = g.set_index(["group", "id"]).sort_index()
        assert a.index.equals(old.index)
        for key in ["orig", "cf"]:
            assert (a[key] == old[task + "_" + key]).all()
        archive_pred = old[task + "_" + arm]
        check.append(
            dict(
                task=task,
                arm=arm,
                n=len(a),
                agreement=(a.pred == archive_pred).sum(),
                old_cf=(archive_pred == a.cf).sum(),
                rerun_cf=(a.pred == a.cf).sum(),
            )
        )
    save(pd.DataFrame(check), out / "replay.csv")
    final = df[df.task == "final"]
    pred = final.pivot(index=["group", "id"], columns=["arm", "restore"], values="pred")
    assert pred.shape == (176, 7) and not pred.isna().any().any()
    effects, contrast = [], []
    for goal in ["cf", "orig"]:
        hit = pred.eq(old["final_" + goal], axis=0)
        diff = {}
        for restore in ["none", "mention", "instruction"]:
            t, r = hit["target", restore], hit["orthogonal", restore]
            diff[restore] = t.astype(int) - r.astype(int)
            effects.append(
                dict(
                    goal=goal,
                    restore=restore,
                    n=len(t),
                    clean=hit["clean", "none"].sum(),
                    target=t.sum(),
                    random=r.sum(),
                    **bounds(diff[restore]),
                )
            )
        for ref in ["none", "instruction"]:
            contrast.append(
                dict(
                    goal=goal,
                    reference=ref,
                    subtract="mention",
                    n=len(pred),
                    **bounds(diff[ref] - diff["mention"]),
                )
            )
    save(pd.DataFrame(effects), out / "effects.csv")
    save(pd.DataFrame(contrast), out / "contrasts.csv")
    trans = []
    for arm in ["target", "orthogonal"]:
        selected = pred[arm, "none"] == old.final_cf
        for site in ["instruction", "mention"]:
            p = pred[arm, site]
            cf = p == old.final_cf
            orig = p == old.final_orig
            trans.append(
                dict(
                    arm=arm,
                    restore=site,
                    initial_cf=selected.sum(),
                    retained=(selected & cf).sum(),
                    to_original=(selected & orig).sum(),
                    to_other=(selected & ~cf & ~orig).sum(),
                    new_cf=(~selected & cf).sum(),
                )
            )
    save(pd.DataFrame(trans), out / "transitions.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--only", choices=["layers", "restore"])
    a = p.parse_args()
    for kind, pattern, score in [
        ("layers", "edit_*_of_*.csv", layer_results),
        ("restore", "restore_*.csv", restore_results),
    ]:
        if a.only and kind != a.only:
            continue
        out = BASE / ("review_" + kind)
        path = out / "cases.csv.gz"
        if a.cache:
            data = pd.concat(
                [pd.read_csv(f) for f in sorted(a.cache.glob(pattern))],
                ignore_index=True,
            )
            data = data.sort_values(
                ["table", "query", "hop", "arm"]
                if kind == "layers"
                else ["group", "id", "task", "arm", "restore"]
            )
            score(data, out)
            data.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
        else:
            score(pd.read_csv(path), out)
