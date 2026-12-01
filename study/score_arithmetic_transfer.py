"""Paired statistics, prompt-family sensitivity, and held-out early-state readouts."""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from tokenizers import Tokenizer

from arithmetic_pairs import DEST, NUMBER, ROOT
from arithmetic_transfer import REF


def dump(name, rows):
    with (DEST/name).open("w") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def clusters(rows):
    # Keep close paraphrases together for uncertainty and probe cross-validation.
    bags = [set(re.findall(r"[a-z]+",r["template"])) for r in rows]
    group = list(range(len(rows)))
    for i,b in enumerate(bags):
        for j in range(i):
            if len(b & bags[j])/len(b | bags[j]) >= .55:
                a,c = group[i],group[j]
                group = [c if x==a else x for x in group]
    return np.unique(group,return_inverse=True)[1]


def bootstrap_weights(group):
    n = group.max()+1
    rng = np.random.default_rng(11837)
    draw = rng.multinomial(n,np.ones(n)/n,size=10000)[:,group]
    return draw/draw.sum(axis=1,keepdims=True)


def probe(name, rows, groups):
    x = np.load(DEST/(name+"_sites.npy")).astype(float)
    assert x.shape[:2]==(len(rows),3) and np.isfinite(x).all()
    # Center within a source to remove wording shared by all three arms.
    x -= x.mean(axis=1,keepdims=True)
    mid = np.array([[r["clean_mid"],r["donor_mid"],r["clean_mid"]] for r in rows])
    rng = np.random.default_rng(49201)
    perm = rng.permutation(groups.max()+1)
    fold = perm[groups]%5
    maps = []
    for k in range(5):
        train, test = np.flatnonzero(fold!=k), np.flatnonzero(fold==k)
        a,b = x[train].reshape(-1,x.shape[-1]),x[test].reshape(-1,x.shape[-1])
        scale = a.std(axis=0).clip(1e-5)
        a,b = a/scale,b/scale
        gram = a @ a.T/a.shape[1]
        proj = np.linalg.solve(gram+np.eye(len(a)),a @ b.T/a.shape[1]).T
        maps.append((train,test,proj))
    def trial(labels):
        predictions = np.zeros((*mid.shape,10))
        for train,test,proj in maps:
            predictions[test] = (proj @ np.eye(10)[labels[train].ravel()]).reshape(len(test),3,10)
        i = np.arange(len(rows))
        a,b = labels[:,1],labels[:,2]
        step = predictions[i,1,a]-predictions[i,1,b] - predictions[i,2,a]+predictions[i,2,b]
        return np.mean((step>0)+.5*(step==0)), (predictions.argmax(-1)==labels).mean()
    observed,acc = trial(mid)
    # Swap the two numeric identities within each problem before fitting and scoring.
    # The clean and sham arms continue to denote the same quantity under each shuffle.
    null = []
    for _ in range(1000):
        swap = rng.integers(2,size=(len(rows),1)).astype(bool)
        null.append(trial(np.where(swap,mid[:,[1,0,1]],mid))[0])
    return dict(model=name,n=len(rows),n_clusters=int(groups.max()+1),folds=5,
                donor_vs_sham_assignment=observed,nine_digit_accuracy=acc,
                null_mean=np.mean(null),null_lo=np.quantile(null,.025),null_hi=np.quantile(null,.975),
                permutation_p=(1+sum(v>=observed for v in null))/(1+len(null)))


def main():
    source = DEST/"pairs.jsonl"
    rows = list(map(json.loads,source.read_text().splitlines()))
    g = clusters(rows)
    weights = bootstrap_weights(g)
    inputs = {k:np.array([r[k] for r in rows]) for k in ("clean_final","donor_final","sham_final","cf")}
    summaries, contrasts, probes, audits = [],[],[],[]
    common_predictions = {}
    inkling = "tml-d24-varloop-research"
    runs = [(name,name) for name in REF] + [(inkling,inkling+"_truncated")]
    for name,stem in runs:
        ref = REF[name]
        condition = "complete_prompt" if name==stem else "suffix_removed"
        meta = json.loads((DEST/(stem+"_meta.json")).read_text())
        assert meta["pairs_sha256"]==hashlib.sha256(source.read_bytes()).hexdigest()
        path = Path("/tmp/lk_parcae") if name=="parcae-770m" else ROOT.parent.parent/"models"/name
        tk = Tokenizer.from_file(str(path/"tokenizer.json"))
        run = list(map(json.loads,(DEST/(stem+".jsonl")).read_text().splitlines()))
        assert [r["id"] for r in run]==[r["id"] for r in rows]
        different, identity_gap, alternate = 0,0,0
        first_effects = {}
        depths = sorted(map(int,run[0]["scores"]))
        assert {1,2,ref}.issubset(depths) and all(set(map(int,r["scores"]))==set(depths) for r in run)
        for depth in depths:
            scored = [r["scores"][str(depth)] for r in run]
            for r in scored:
                identity_gap = max(identity_gap,max(abs(a-b) for a,b in zip(r["clean"]["digit_logp"],r["identity"]["digit_logp"])))
                different += r["clean"]["top_id"] != r["identity"]["top_id"]
            for mode in ("full_vocab","digits_1_to_9"):
                hit = {}
                hit_cf = {}
                numeric = {}
                copied_crossed_operand = 0
                for arm in scored[0]:
                    correct = {"clean":"clean_final","donor":"donor_final","sham":"sham_final","identity":"clean_final"}.get(arm,"cf")
                    if mode=="full_vocab":
                        decoded = [tk.decode([r[arm]["top_id"]],skip_special_tokens=False).strip() for r in scored]
                        pred = np.array([int(s) if s in "0123456789" and len(s)==1 else -1 for s in decoded])
                        if depth==ref and name in ("ouro-2.6b","dory1.0-4b-bf16"):
                            common_predictions[name,arm] = pred
                        alternate += sum(v>=0 and v!=r[arm]["digit"] for v,r in zip(pred,scored))
                    else:
                        pred = np.argmax([r[arm]["digit_logp"][1:] for r in scored],axis=1)+1
                    hit[arm] = pred==inputs[correct]
                    hit_cf[arm] = pred==inputs["cf"]
                    numeric[arm] = (pred>=0).sum()
                    if arm=="crossed":
                        copied_crossed_operand = sum(str(v) in NUMBER.findall(row["prompts"][arm])
                                                     for v,row in zip(pred,rows))
                summaries.append(dict(model=name,source_condition=condition,depth=depth,readout=mode,n=len(rows),
                                      **{arm:int(h.sum()) for arm,h in hit.items()},clean_numeric=int(numeric["clean"]),
                                      crossed_numeric=int(numeric["crossed"]),crossed_operand_match=copied_crossed_operand))
                for scope in ("site","prefix"):
                    a,b = scope+"_donor",scope+"_sham"
                    delta = hit_cf[a].astype(float)-hit_cf[b]
                    prob = np.array([np.exp(r[a]["digit_logp"][v])-np.exp(r[b]["digit_logp"][v])
                                     for r,v in zip(scored,inputs["cf"])])
                    ci = np.quantile(weights @ delta,[.025,.975])
                    prob_ci = np.quantile(weights @ prob,[.025,.975])
                    if depth == 1:
                        first_effects[mode,scope] = delta
                    depth_change = delta-first_effects[mode,scope]
                    depth_ci = np.quantile(weights @ depth_change,[.025,.975])
                    win,loss = int((delta>0).sum()),int((delta<0).sum())
                    contrasts.append(dict(model=name,source_condition=condition,depth=depth,readout=mode,scope=scope,n=len(rows),
                       n_clusters=int(g.max()+1),target=int(hit_cf[a].sum()),control=int(hit_cf[b].sum()),
                       wins=win,losses=loss,effect=delta.mean(),lo=ci[0],hi=ci[1],
                       exact_p=binomtest(win,win+loss).pvalue if win+loss else 1.0,
                       change_since_round1=depth_change.mean(),change_lo=depth_ci[0],change_hi=depth_ci[1],
                       canonical_token_prob_delta=prob.mean(),prob_lo=prob_ci[0],prob_hi=prob_ci[1]))
        assert different==0, (name,different)
        audits.append(dict(model=name,source_condition=condition,n=len(run),identity_argmax_mismatches=different,identity_max_digit_logp_difference=identity_gap,
                           alternate_decoded_digit_tokens=alternate,matched_dataset_sha256=meta["pairs_sha256"]))
        probes.append({**probe(stem,rows,g),"model":name,"source_condition":condition})
    dump("accuracy.csv",summaries)
    dump("paired.csv",contrasts)
    dump("site_readout.csv",probes)
    dump("checks.csv",audits)
    common_rows = []
    for i,row in enumerate(rows):
        rec = dict(id=row["id"],cf=row["cf"],clean_final=row["clean_final"])
        selected = True
        for name in ("ouro-2.6b","dory1.0-4b-bf16"):
            for arm in ("clean","crossed","prefix_donor","prefix_sham"):
                rec[f"{name}_{arm}"] = common_predictions[name,arm][i]
            selected &= rec[f"{name}_clean"]==row["clean_final"] and rec[f"{name}_crossed"]==row["cf"]
        common_rows.append(dict(**rec,both_solve_clean_and_crossed=int(selected)))
    dump("common_ouro_dory.csv",common_rows)


if __name__=="__main__":
    main()
