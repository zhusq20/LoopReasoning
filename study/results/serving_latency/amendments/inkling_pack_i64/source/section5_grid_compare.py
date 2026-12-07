"""Compare depth profiles and unit-level causal effects on aligned texts."""

import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from section5_grid_stats import OUT, resample
from section5_grid_summary import interval, records, resamples, unit_labels

SOURCES = ("GSM8K", "WikiText", "2Wiki", "MuSiQue")
CATS = ("computed", "copy", "ordinary", "first_answer_word")


def doc_id(key):
    ds, idx = key
    return SOURCES.index(ds) * 10000 + idx


def profiles(grid, x):
    def put(a):
        v = a[np.isfinite(a)]
        return resample(v, 48) if len(v) > 1 else None

    masks = np.array([g[0] for g in grid])
    rounds = np.array([g[1] for g in grid])
    outputs = {"full": put(x)}
    core = masks == "loop"
    if core.any():
        g = x[core].reshape(rounds[core].max(), -1)
        for name, curve in (("first", g[0]), ("later", g[1:].mean(0))):
            outputs[name] = put(np.r_[x[masks == "prelude"], curve, x[masks == "coda"]])
    return {k: v for k, v in outputs.items() if v is not None}


def cache(raw, skip, labels, dest):
    dest.mkdir(parents=True, exist_ok=True)
    curves = {}

    def add(grid, key, metric, subset, x):
        for typ, profile in profiles(grid, x).items():
            curves.setdefault((metric, subset, typ), []).append((doc_id(key), profile))

    for meta, key, d in records(raw):
        arr = d["values"]
        grid = meta["grid"]
        for metric in ("entropy", "far", "sink", "update", "write_cos"):
            x = arr[:, meta["measures"].index(metric), 0]
            if metric == "update":
                x = np.log(x.clip(min=1e-30))
            add(grid, key, metric, "all", x)
    words = []
    for meta, key, d in records(skip):
        cats, back, first_word = labels[key]
        ids = d["unit_ids"]
        n = len(meta["grid"])
        v = d["all"][:n]
        pos = v.clip(min=0)
        total = pos.sum(0)
        late = np.divide(
            pos[n // 2 :].sum(0),
            total,
            out=np.full_like(total, np.nan),
            where=total >= 0.05,
        )
        words.append(
            pd.DataFrame(
                dict(
                    unit=doc_id(key) * 100000 + ids.astype(np.int64),
                    vulnerability=v.mean(0),
                    late=late,
                )
            )
        )
        for arm in ("all", "front", "back"):
            if arm not in d:
                continue
            for cat in CATS:
                use = (
                    (cats[ids] == cat)
                    if cat != "first_answer_word"
                    else ids == first_word
                )
                if arm != "all":
                    use &= back[ids]
                if use.any():
                    add(meta["grid"], key, "skip_" + arm, cat, d[arm][:n, use].mean(1))
    pd.concat(words, ignore_index=True).to_parquet(dest / "units.parquet", index=False)
    for key, data in curves.items():
        np.savez_compressed(
            dest / ("--".join(key) + ".npz"),
            ids=np.array([a for a, _ in data]),
            v=np.array([v for _, v in data], dtype=np.float32),
        )


def correlate(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def compare_profiles(cache, models, draws):
    result = []
    for one, two in itertools.combinations(models, 2):
        plain1 = one.startswith(("Qwen", "Smol"))
        plain2 = two.startswith(("Qwen", "Smol"))
        if not (plain1 or plain2):
            continue
        if plain1 and not plain2:
            one, two = two, one
        for a in sorted((cache / one).glob("*.npz")):
            metric, sub, typ = a.stem.split("--")
            b = cache / two / (metric + "--" + sub + "--full.npz")
            if not b.exists():
                continue
            with np.load(a) as p, np.load(b) as q:
                ids, i, j = np.intersect1d(p["ids"], q["ids"], return_indices=True)
                if len(i) < 2:
                    continue
                both = np.concatenate((p["v"][i], q["v"][j]), axis=1)
            mu = np.stack(list(resamples(both, draws)))
            result.append(
                dict(
                    model=one,
                    reference=two,
                    measure=metric,
                    subset=sub,
                    profile=typ,
                    texts=len(ids),
                    **interval(correlate(mu[:, :48], mu[:, 48:])),
                )
            )
    return pd.DataFrame(result)


def rank_components(x):
    _, inverse = np.unique(x, return_inverse=True)
    return inverse


def weighted_rank(inverse, weights):
    totals = np.bincount(inverse, weights)
    return (np.cumsum(totals) - 0.5 * totals)[inverse]


def cluster_spearman(x, y, doc, draws):
    _, documents = np.unique(doc, return_inverse=True)
    n = int(documents.max()) + 1
    ranks = [rank_components(v) for v in (x, y)]
    rng = np.random.default_rng(20261203)
    corr = []
    for j in range(draws + 1):
        mult = (
            np.ones(n, dtype=int)
            if j == 0
            else np.bincount(rng.integers(n, size=n), minlength=n)
        )
        w = mult[documents]
        a, b = [weighted_rank(inv, w) for inv in ranks]
        a -= np.average(a, weights=w)
        b -= np.average(b, weights=w)
        den = np.sqrt(np.sum(w * a * a) * np.sum(w * b * b))
        corr.append(np.sum(w * a * b) / den if den else np.nan)
    return interval(np.array(corr))


def compare_words(cache, models, draws):
    words = None
    for name in models:
        frame = pd.read_parquet(cache / name / "units.parquet").set_index("unit")
        assert frame.index.is_unique
        frame.columns = pd.MultiIndex.from_product([[name], frame.columns])
        words = frame if words is None else words.join(frame, how="inner")
    docs = words.index.to_numpy() // 100000
    result = []
    for a, b in itertools.combinations(models, 2):
        for metric in ("vulnerability", "late"):
            x = words[a, metric].to_numpy()
            y = words[b, metric].to_numpy()
            use = np.isfinite(x) & np.isfinite(y)
            result.append(
                dict(
                    model=a,
                    reference=b,
                    measure=metric,
                    clean_in_all=len(words),
                    eligible_units=int(use.sum()),
                    texts=len(np.unique(docs[use])),
                    **cluster_spearman(x[use], y[use], docs[use], draws),
                )
            )
    return pd.DataFrame(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--out", type=Path, default=OUT / "summary")
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--forward-dir", default="forward")
    p.add_argument("--skip-dir", default="skip")
    args = p.parse_args()
    labels = {}
    for line in gzip.open(OUT / "corpus/texts.jsonl.gz", "rt"):
        row = json.loads(line)
        if row["skip"]:
            labels[row["dataset"], row["index"]] = unit_labels(row)
    args.out.mkdir(exist_ok=True, parents=True)
    for m in args.models:
        cache(
            args.raw / args.forward_dir / (m + ".db"),
            args.raw / args.skip_dir / (m + ".db"),
            labels,
            args.cache / m,
        )
    compare_profiles(args.cache, args.models, args.draws).to_csv(
        args.out / "profiles.csv", index=False
    )
    compare_words(args.cache, args.models, args.draws).to_csv(
        args.out / "agreement.csv", index=False
    )
