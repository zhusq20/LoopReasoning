"""Pair-clustered endpoint effects and verified-bridge diagnostics on the frozen swaps."""

import hashlib
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results/bridge_fork"
IDX = ["group", "pair", "i", "task"]
ARMS = ["donor", "orthogonal", "self"]


def norm(x):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", x).casefold()))


def hit_name(answer, aliases):
    name = norm(answer)
    return name in set(map(norm, aliases))


@lru_cache(None)
def boot(n):
    rng = np.random.default_rng(952521)
    return rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)


def summary(df):
    if df.empty:
        return dict(n=0, clusters=0)
    # This also handles post-treatment subsets with singleton directions.
    vec = df[ARMS].astype(int)
    net = vec.donor - vec.orthogonal
    stats = dict(
        n=len(df),
        clusters=df["group"].nunique(),
        **vec.sum().astype(int).to_dict(),
        donor_only=int((net > 0).sum()),
        orthogonal_only=int((net < 0).sum()),
    )
    cluster = vec.assign(group=df["group"].to_numpy(), n=1).groupby("group").sum()
    draws = boot(len(cluster)) @ cluster.to_numpy(dtype=float)
    for j, k in [(1, "over_orthogonal"), (2, "over_self")]:
        eff = (draws[:, 0] - draws[:, j]) / draws[:, -1]
        stats.update(
            {
                k: float((vec.donor - vec.iloc[:, j]).mean()),
                k + "_low": np.quantile(eff, 0.025),
                k + "_high": np.quantile(eff, 0.975),
            }
        )
    return stats


def main():
    lock = json.loads((OUT / "frozen.json").read_text())
    for file, h in lock["files"].items():
        assert hashlib.sha256((OUT / file).read_bytes()).hexdigest() == h
    fs = list(OUT.glob("raw_*_of_*.csv"))
    ns = {int(p.stem.split("_")[-1]) for p in fs}
    assert len(ns) == 1
    n = ns.pop()
    assert len(fs) == n
    raw = pd.concat(
        [
            pd.read_csv(OUT / f"raw_{j}_of_{n}.csv", keep_default_na=False)
            for j in range(n)
        ],
        ignore_index=True,
    )
    assert not raw.duplicated(IDX + ["config", "arm", "loop", "view"]).any()
    pairs = {
        p["pair"]: p
        for p in map(json.loads, (OUT / "pairs.jsonl").read_text().splitlines())
    }
    source = {}
    for (pair, i), v in raw.groupby(["pair", "i"]):
        assert v.donor_name.nunique() == 1
        p = pairs[pair]
        ans = v.donor_name.iloc[0]
        source[pair, i] = dict(
            donor_name=ans,
            donor_gold=p["bridges"][1 - i],
            retrieved=hit_name(ans, p["aliases"][1 - i]),
            fork=len(p["relations"]) == 2,
        )
    sources = (
        pd.DataFrame.from_dict(source, orient="index")
        .rename_axis(["pair", "i"])
        .reset_index()
    )
    sources.to_csv(OUT / "source_retrieval.csv", index=False)
    clean = raw[raw.arm.eq("clean")].pivot(index=IDX, columns="config", values="pred")
    keys = raw.drop_duplicates(IDX).set_index(IDX)[["orig", "cf"]].reindex(clean.index)
    assert (
        len(clean) == sum(2 * (1 + len(p["relations"])) for p in pairs.values())
        and clean.notna().all().all()
    )
    assert (
        raw.groupby(IDX)[["orig", "cf"]].nunique().eq(1).all().all()
        and keys.orig.ne(keys.cf).all()
    )
    base = (
        clean.join(keys)
        .reset_index()
        .merge(sources, on=["pair", "i"], validate="many_to_one")
    )
    base.to_csv(OUT / "baselines.csv", index=False)
    changes = []
    joint = []
    rawcases = []
    for (config, d, view), part in raw[raw.arm.ne("clean")].groupby(
        ["config", "loop", "view"]
    ):
        z = (
            part.pivot(index=IDX, columns="arm", values="pred")
            .reset_index()
            .merge(base, on=IDX, validate="one_to_one")
        )
        assert len(z) == len(clean) and z[ARMS].notna().all().all()
        if config != "repeated" and d == 4 and view == "restored":
            # The inference runner checks equality to clean loop four before coda.
            # The separate clean behavioral baseline is recorded at loop five.
            assert z.donor.eq(z.self).all() and z.donor.eq(z.orthogonal).all()
        bridge = z[z.task.eq("bridge")].copy()
        bridge["bridge_clean_correct"] = bridge.anchored.eq(bridge.orig)
        bridge["switch"] = (
            bridge.bridge_clean_correct
            & bridge.self.eq(bridge.orig)
            & bridge.donor.eq(bridge.cf)
        )
        z = z.merge(
            bridge[["pair", "i", "bridge_clean_correct", "switch"]],
            on=["pair", "i"],
            validate="many_to_one",
        )
        if d == 5:
            rawcases.append(z.assign(config=config, view=view))
        for task, table in [
            ("bridge", z[z.task.eq("bridge")]),
            ("final", z[z.task.ne("bridge")]),
        ]:
            out = table.copy()
            for a in ARMS:
                out[a] = table[a].eq(table.cf)
            ok = table.anchored.eq(table.orig)
            both = ok & table.bridge_clean_correct
            subsets = {
                "all": np.ones(len(table), bool),
                "clean_correct": both,
                "retrieved_clean_correct": table.retrieved & both,
                "switched_clean_correct": table["switch"] & both,
                "retrieved_switched_clean_correct": table.retrieved
                & table["switch"]
                & both,
            }
            for tag, mask in subsets.items():
                if d != 5 and tag != "all":
                    continue
                changes.append(
                    dict(
                        config=config,
                        loop=d,
                        view=view,
                        task=task,
                        subset=tag,
                        **summary(out[mask]),
                    )
                )
            if task == "final":
                fk = out[out.fork].groupby(["group", "pair", "i"])
                assert fk.size().eq(2).all()
                both_cf = fk[ARMS].all().reset_index()
                joint.append(
                    dict(
                        config=config,
                        loop=d,
                        view=view,
                        task="both_relations",
                        **summary(both_cf),
                    )
                )
                # Joint counterfactual bridge and endpoint within each receiver/task.
                b_hits = bridge[["pair", "i", *ARMS]].copy()
                for a in ARMS:
                    b_hits[a] = bridge[a].eq(bridge.cf)
                simultaneous = out.merge(
                    b_hits, on=["pair", "i"], suffixes=("", "_bridge")
                )
                for a in ARMS:
                    simultaneous[a] &= simultaneous[a + "_bridge"]
                joint.append(
                    dict(
                        config=config,
                        loop=d,
                        view=view,
                        task="bridge_and_final",
                        **summary(simultaneous),
                    )
                )
    pd.DataFrame(changes).to_csv(OUT / "effects.csv", index=False)
    pd.DataFrame(joint).to_csv(OUT / "joint.csv", index=False)
    pd.concat(rawcases).to_csv(OUT / "cases.csv", index=False)
    print(
        "directions",
        len(sources),
        "source retrieved",
        sources.retrieved.sum(),
        "fork directions",
        sources.fork.sum(),
    )
    cols = [
        "config",
        "task",
        "n",
        "donor",
        "orthogonal",
        "self",
        "over_orthogonal",
        "over_orthogonal_low",
        "over_orthogonal_high",
        "over_self",
        "over_self_low",
        "over_self_high",
    ]
    print(
        pd.DataFrame(changes)
        .query("loop==5 and view=='restored' and subset=='all'")[cols]
        .round(3)
        .to_string(index=False)
    )
    print(
        pd.DataFrame(joint)
        .query("loop==5 and view=='restored' and config=='single'")[cols]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
