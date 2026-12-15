"""Estimate hop-specific depth gains with paired question or terminal-fact resampling."""
from collections import defaultdict
import argparse
import csv
import gzip
from itertools import permutations

import numpy as np

from analyze import dump, interval
from data import ROOT
from depth_association import FAMILY, MODELS, REF, lines, rho

OUT = ROOT / "results" / "khop"


def hits(model, dataset, meta):
    dest = ROOT / "results" / model
    if model == "inkling-2-mini":
        dest = dest / "depth_association"
    rows = lines(dest / (dataset + ".jsonl"))
    keyed = {r["id"]: r for r in rows}
    assert len(keyed) == len(rows) == len(meta)
    ordered = [keyed[r["id"]]["scores"] for r in meta]
    assert all(s.keys() == ordered[0].keys() for s in ordered)
    gold = np.array([r["gold"] for r in meta])
    result = {}
    for depth in ordered[0]:
        logits = np.array([s[depth]["option_logits"] for s in ordered])
        assert logits.shape == (len(meta), 5) and np.isfinite(logits).all()
        result[int(depth)] = (logits.argmax(axis=1) == gold).astype(float)
    return result


def real(model, ref, meta, scores=None):
    scores = hits(model, "natural_khop", meta) if scores is None else scores
    by_hop = defaultdict(lambda: defaultdict(dict))
    for i, r in enumerate(meta):
        by_hop[r["k"]][r["group"], r["case_id"]][r["arm"]] = i
    result = []
    for k, cases in sorted(by_hop.items()):
        groups, inverse = np.unique([g for g, _ in cases], return_inverse=True)
        def group_means(a):
            return np.bincount(inverse, weights=a) / np.bincount(inverse)
        composed = [v["composed"] for v in cases.values()]
        bridge = [v["bridges_given"] for v in cases.values()]
        facts = [[v[f"fact_{i+1}"] for i in range(k)] for v in cases.values()]
        reference = scores[ref]
        known = reference[facts].all(axis=1)
        for depth, current in sorted(scores.items()):
            acc = current[composed]
            fact = current[facts].mean(axis=1)
            given = current[bridge]
            gain = group_means(acc - reference[composed])
            lo, hi = interval(gain)
            # Select known cases once at reference, then evaluate every stopping depth.
            eligible = group_means(known).mean()
            result.append(dict(model=model,k=k,depth=depth,ref=ref,n=len(cases),groups=len(groups),
                               accuracy=group_means(acc).mean(),gain=gain.mean(),lo=lo,hi=hi,
                               fact=group_means(fact).mean(),given=group_means(given).mean(),
                               comp_minus_given=group_means(acc - given).mean(),
                               comp_minus_fact=group_means(acc - fact).mean(),
                               gain_minus_given=group_means(acc-reference[composed]-given+reference[bridge]).mean(),
                               known_n=int(known.sum()),
                               known_accuracy=group_means(known*acc).mean()/eligible if eligible else np.nan))
    return result


def lookup(model, ref, meta):
    scores = hits(model, "fictional", meta)
    hops = np.array([r["k"] for r in meta])
    result = []
    for k in range(1, 11):
        mask = hops == k
        assert mask.sum() == 100
        for depth, current in sorted(scores.items()):
            gain = (current - scores[ref])[mask]
            lo, hi = interval(gain)
            result.append(dict(model=model,k=k,depth=depth,ref=ref,n=int(mask.sum()),
                               accuracy=current[mask].mean(),gain=gain.mean(),lo=lo,hi=hi))
    return result


def correlations(rows, speeds, real_data):
    # Six checkpoint labels are permuted jointly, preserving ties in all variables.
    order = np.array(list(permutations(range(len(MODELS)))))
    dest = []
    for k in sorted({r["k"] for r in rows}):
        subset = [r for r in rows if r["k"] == k]
        for metric, multiplier in [("accuracy",1),("gain",2)] + (
                [("fact",1),("given",1),("comp_minus_given",1),("comp_minus_fact",1),("gain_minus_given",2),("known_accuracy",1)] if real_data else []):
            vals = [next(r[metric] for r in subset if r["model"] == m and r["depth"] == multiplier*r["ref"])
                    for m in MODELS]
            y = np.round(vals, 12)
            for key,x in speeds.items():
                observed = rho(x,y)
                permuted = rho(x[order],y)
                p = (np.abs(permuted) >= abs(observed)-1e-10).mean() if np.isfinite(observed) else np.nan
                family_loo = [rho(x[FAMILY != f],y[FAMILY != f]) for f in np.unique(FAMILY)]
                finite = [float(v) for v in family_loo if np.isfinite(v)]
                dest.append(dict(k=k,metric=metric,speed=key,rho=float(observed),p_exact_unadjusted=p,
                                 family_loo_min=min(finite, default=np.nan),family_loo_max=max(finite, default=np.nan)))
    return dest


def main():
    OUT.mkdir(exist_ok=True)
    with (OUT.parent / "depth_association/model_metrics.csv").open() as f:
        speed_rows = {r["model"]:r for r in csv.DictReader(f)}
    speeds = {key:np.array([float(speed_rows[m][key]) for m in MODELS]) for key in ("early","t05")}
    for dataset, name, run in [("fictional1000","lookup",lookup),("natural_khop","real",real)]:
        meta = lines(ROOT / "data" / (dataset + ".jsonl"))
        rows = [r for model,ref in zip(MODELS,REF) for r in run(model,ref,meta)]
        dump(OUT / (name + "_by_hop.csv"),rows)
        dump(OUT / (name + "_correlations.csv"),correlations(rows,speeds,name=="real"))
    if (ROOT / "results/paired_multihop/dory1.0-4b-bf16.csv.gz").exists():
        append_dory()


def append_dory():
    """Add Dory using the original terminal-fact weighting and bootstrap.

    The old six-checkpoint correlations use separate convergence measurements
    and remain historical; seven-checkpoint correlations are computed by
    analyze_paired_multihop.py on the matched MQuAKE forwards.
    """
    model = "dory1.0-4b-bf16"
    meta = lines(ROOT / "data/natural_khop.jsonl")
    with gzip.open(ROOT / f"results/paired_multihop/{model}.csv.gz", "rt") as stream:
        raw = list(csv.DictReader(stream))
    scores = {}
    for depth in range(1, 5):
        selected = {int(r["id"]): r for r in raw if int(r["loop"]) == depth}
        assert len(selected) == len(meta) == 1084
        assert all(int(selected[r["id"]]["gold"]) == r["gold"] for r in meta)
        scores[depth] = np.array([float(int(selected[r["id"]]["pred"]) == r["gold"]) for r in meta])
    path = OUT / "real_by_hop.csv"
    with path.open() as stream:
        old = [r for r in csv.DictReader(stream) if r["model"] != model]
    combined = old + real(model, 2, meta, scores)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=combined[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(combined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--append-dory", action="store_true",
                        help="Use the archived paired Dory run; preserve the original six-model rows.")
    if parser.parse_args().append_dory:
        append_dory()
    else:
        main()
