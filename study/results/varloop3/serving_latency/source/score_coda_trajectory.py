"""Summarize strict token trajectories; bootstrap by problem and shuffle middle labels within length."""
import csv
import json
import re
from pathlib import Path
from paper_depths import VAR_LOOPS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEST = Path(__file__).resolve().parent/"results/coda_trajectory"
MODELS = {"tml-d24-varloop-research":VAR_LOOPS, "parcae-770m":8, "ouro-2.6b":4}
NAMES = {"tml-d24-varloop-research":"Inkling varloop", "parcae-770m":"Parcae-770M", "ouro-2.6b":"Ouro-2.6B"}


def write(name, rows):
    with (DEST/name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def summarize(model, rows, ref):
    n = len(rows)
    task = rows[0]["task"]
    top = np.array([[s["top_id"] for s in r["scores"]] for r in rows])
    mid, gold = np.array([r["target_ids"] for r in rows]).T
    depth = top.shape[1]
    def field(k):
        return np.array([[s[k] for s in r["scores"]] for r in rows])
    midp, goldp, entropy = np.exp(field("mid_logp")), np.exp(field("final_logp")), field("entropy")
    midrank, finalrank = field("mid_rank"), field("final_rank")
    base = dict(model=model, task=task, n=n)
    aggregate = []
    for d in range(depth):
        aggregate.append(dict(**base, loop=d+1, mean_entropy=entropy[:,d].mean(),
             mean_mid_p=midp[:,d].mean(), mean_final_p=goldp[:,d].mean(),
             mid_top1=(top[:,d]==mid).mean(), final_top1=(top[:,d]==gold).mean(),
             mid_top5=(midrank[:,d]<=5).mean(), final_top5=(finalrank[:,d]<=5).mean(),
             median_mid_rank=np.median(midrank[:,d]), median_final_rank=np.median(finalrank[:,d]),
             median_answer_state_step=np.median(field("motion")[:,d].astype(float)) if d>0 else None))
    cur = top[:,:ref]
    def first(mask):
        return np.where(mask.any(1), mask.argmax(1), ref)
    final_at = first(cur==gold[:,None])
    def ordered(labels):
        return (first(cur==labels[:,None])<final_at)&(final_at<ref)
    signal = ordered(mid)
    # Weaker diagnostic: a labelled intermediate in the top 5 and above the final
    # token, before the first top-1 final. Score shuffled labels by the same rule.
    top5 = np.array([[step["top10_ids"][:5] for step in r["scores"][:ref]] for r in rows])
    top5_lp = np.array([[step["top10_logp"][:5] for step in r["scores"][:ref]] for r in rows])
    before_final = (np.arange(ref)[None,:]<final_at[:,None]) & (final_at[:,None]<ref)
    qualifies = before_final[:,:,None] & (top5_lp > field("final_logp")[:,:ref,None])
    def weak_order(labels):
        return ((top5 == labels[:,None,None]) & qualifies).any(axis=(1,2))

    groups = {}
    for i,r in enumerate(rows):
        groups.setdefault(len(r["mid"]),[]).append(i)
    arithmetic_groups = {}
    if task=="GSM8K":
        for i,r in enumerate(rows):
            ops = tuple(re.findall(r"[+*/-]",r["equations"][1].split("=")[0]))
            printed = r["mid"] in re.findall(r"\d+(?:\.\d+)?",r["question"])
            arithmetic_groups.setdefault((len(r["mid"]),ops,printed),[]).append(i)
    rng = np.random.default_rng(83126)
    shuffles, weak_shuffles = [], []
    for _ in range(2500):
        perm = mid.copy()
        for ix in groups.values():
            perm[ix] = rng.permutation(mid[ix])
        shuffles.append(ordered(perm).sum())
        weak_shuffles.append(weak_order(perm).sum())
    fits = [r["scores"][ref-1]["from_first_kl_fit"] for r in rows]
    fit = np.array(fits) if all(v is not None for v in fits) else None
    same = top[:,0]==top[:,ref-1]
    hit_before = top[:,0]==gold
    hit_after = top[:,ref-1]==gold
    boots = rng.integers(n,size=(4000,n))
    delta = (hit_after.astype(float)-hit_before)[boots].mean(1)
    metrics = dict(**base, ref=ref, weak_mid_then_first_gold=weak_order(mid).sum(),
           weak_shuffled_mean=np.mean(weak_shuffles),weak_shuffled_lo=np.quantile(weak_shuffles,.025),
           weak_shuffled_hi=np.quantile(weak_shuffles,.975), earlier_mid_then_first_gold=signal.sum(),
           shuffled_mean=np.mean(shuffles), shuffled_lo=np.quantile(shuffles,.025),shuffled_hi=np.quantile(shuffles,.975),
           stayed_top1_endpoint=same.sum(), changed_top1_endpoint=(~same).sum(),
           top1_constant_all_loops=(cur==cur[:,:1]).all(1).sum(),
           gold_both=(hit_before&hit_after).sum(),new_gold=(~hit_before&hit_after).sum(),
           lost_gold=(hit_before&~hit_after).sum(), gain_lo=np.quantile(delta,.025),gain_hi=np.quantile(delta,.975),

           middle_ever_top1=(cur==mid[:,None]).any(1).sum())
    metrics.update(mean_kl=None, mean_rescaled_kl=None, frac_kl_removed=None, median_beta=None)
    if fit is not None:
        metrics.update(mean_kl=fit[:,0].mean(), mean_rescaled_kl=fit[:,1].mean(),
                       frac_kl_removed=1-fit[:,1].mean()/fit[:,0].mean(),median_beta=np.median(fit[:,2]))
    math_null = []
    if arithmetic_groups:
        for _ in range(2500):
            perm = mid.copy()
            for ix in arithmetic_groups.values():
                perm[ix] = rng.permutation(mid[ix])
            math_null.append(ordered(perm).sum())
    metrics.update(arith_null_mean=np.mean(math_null) if math_null else None,
                   arith_null_lo=np.quantile(math_null,.025) if math_null else None,
                   arith_null_hi=np.quantile(math_null,.975) if math_null else None)
    return aggregate, metrics


def main():
    aggregate, metrics, extended, math_rows = [], [], [], {}
    for model,ref in MODELS.items():
        data=[json.loads(l) for l in (DEST/(model+".jsonl")).read_text().splitlines()]
        math_rows[model]=[r for r in data if r["task"]=="GSM8K"]
        for task in ("GSM8K","MQuAKE"):
            rows=[r for r in data if r["task"]==task]
            assert len({r["id"] for r in rows})==len(rows)
            curve,stat=summarize(model,rows,ref)
            aggregate.extend(curve)
            metrics.append(stat)
            _, ext = summarize(model,rows,2*ref)
            extended.append(ext)
    common = set.intersection(*(set(r["id"] for r in rows) for rows in math_rows.values()))
    matched = []
    for m,rows in math_rows.items():
        _, stat = summarize(m,[r for r in rows if r["id"] in common],MODELS[m])
        matched.append(stat)
    write("common_math.csv",matched)
    write("by_loop.csv",aggregate)
    write("trajectories.csv",metrics)
    write("extended.csv",extended)
    fig,axes=plt.subplots(2,len(MODELS),figsize=(13,6),constrained_layout=True)
    for col,(model,ref) in enumerate(MODELS.items()):
        rr=[r for r in aggregate if r["task"]=="GSM8K" and r["model"]==model]
        d=[r["loop"] for r in rr]
        ax=axes[0,col]
        ax.set_title(f"{NAMES[model]}   (n = {rr[0]['n']})")
        for key,label,color in (("mean_final_p","Final answer","#21579e"),("mean_mid_p","Intermediate value","#bd5a27")):
            ax.plot(d,[r[key] for r in rr],marker="o",ms=4,color=color,label=label)
        ax.set_ylim(0,1)
        ax.set_ylabel("Mean full-vocabulary probability")
        ax.legend(frameon=False)
        ax=axes[1,col]
        ax.plot(d,[r["mean_entropy"] for r in rr],marker="o",ms=4,color="#377760")
        ax.set_ylim(0,np.ceil(max(z["mean_entropy"] for z in aggregate if z["task"]=="GSM8K")))
        ax.set_ylabel("Mean vocabulary entropy (nats)")
        ax.set_xlabel("Loop")
        for a in axes[:,col]:
            a.set_xticks(d if len(d)<=10 else [1,2,4,6,8,10,12,14,16])
            a.axvline(ref,ls=":",color="0.55",zorder=0)
            a.spines[["top","right"]].set_visible(False)
    fig.savefig(DEST/"gsm8k_coda.png",dpi=180)
    examples = [
        ("tml-d24-varloop-research",1311,"Dock: 600 ft required, 594 ft to buy"),
        ("tml-d24-varloop-research",0,"Eggs: 9 to sell, 18 dollars earned"),
        ("ouro-2.6b",23,"Candle: 4 hours, 8 cm shorter"),
        ("ouro-2.6b",1,"Fabric: 1 white bolt, 3 bolts total"),
    ]
    fig,axes=plt.subplots(2,2,figsize=(10,6),sharey=True,constrained_layout=True)
    for ax,(model,item,title) in zip(axes.flat,examples):
        r=next(r for r in math_rows[model] if r["id"]==item)
        ds=[v["loop"] for v in r["scores"]]
        for key,label,color in (("final","Final","#21579e"),("mid","Intermediate","#bd5a27")):
            ax.plot(ds,[np.exp(v[key+"_logp"]) for v in r["scores"]],marker="o",ms=4,
                    color=color,label=f"{label}: {r[key]}")
        ax.axvline(MODELS[model],color="0.55",ls=":",zorder=0)
        ax.set(title=f"{NAMES[model]} · {title}",xticks=ds,xlabel="Loop",ylim=(0,1))
        ax.legend(frameon=False)
        ax.spines[["top","right"]].set_visible(False)
    for ax in axes[:,0]:
        ax.set_ylabel("Full-vocabulary probability")
    fig.savefig(DEST/"math_examples.png",dpi=180)


if __name__=="__main__":
    main()
