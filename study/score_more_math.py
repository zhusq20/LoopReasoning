"""Score native unprompted intermediate-token trajectories and matched prefix dynamics."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from paper_depths import VAR_LOOPS

import numpy as np

OUT = Path(__file__).resolve().parent/"results/coda_more_math"
INK = "tml-d24-varloop-research"
REF = {INK:VAR_LOOPS, "parcae-770m":8, "ouro-2.6b":4}
GROUPS = ["GSM2","SVAMP2","GSM3","GSM4+"]


def load(model):
    rows=[json.loads(l) for l in (OUT/(model+".jsonl")).read_text().splitlines()]
    for r in rows:
        k=len(r["values"])
        r["group"]=("SVAMP2" if r["dataset"]=="SVAMP" else "GSM3" if k==3 else "GSM4+")
    prev=OUT.parent/"coda_trajectory"/(model+".jsonl")
    for l in prev.read_text().splitlines():
        r=json.loads(l)
        if r["task"]=="GSM8K":
            rows.append(dict(id=r["id"],dataset="GSM8K",question=r["question"],group="GSM2",
                             exprs=[e.split("=")[0] for e in r["equations"]],values=[r["mid"],r["final"]],
                             target_ids=r["target_ids"],scores=[dict(top_id=s["top_id"],top=s["top_text"],
                             p=np.exp([s["mid_logp"],s["final_logp"]]).tolist(),entropy=s["entropy"]) for s in r["scores"]]))
    assert len(set((r["dataset"],r["id"]) for r in rows))==len(rows)
    return rows


def write(name,rows):
    with (OUT/name).open("w") as f:
        w=csv.DictWriter(f,rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def events(top,mid,gold):
    """Any or all labelled values before the first correct top-1 token."""
    n,d=top.shape
    hit=top==gold[:,None]
    first=np.where(hit.any(1),hit.argmax(1),d)
    any_mid=((top[:,:,None]==mid[:,None,:]).any(2) & (np.arange(d)<first[:,None])).any(1)
    cursor=np.full(n,-1)
    for j in range(mid.shape[1]):
        mask=(top==mid[:,j,None]) & (np.arange(d)>cursor[:,None])
        cursor=np.where(mask.any(1),mask.argmax(1),d)
    return any_mid & (first<d), (cursor<first) & (first<d)


def group_summary(rows,model,rng):
    n=len(rows)
    d=REF[model]
    tops=np.array([[s["top_id"] for s in r["scores"]] for r in rows])
    gold=np.array([r["target_ids"][-1] for r in rows])
    correct=tops==gold[:,None]
    strata=defaultdict(list)
    for i,r in enumerate(rows):
        # Final operation signature controls arithmetic family; keep the chain intact when shuffled.
        ops=tuple(re.findall(r"[+*/-]",r["exprs"][-1]))
        strata[(len(r["values"]),ops,len(r["values"][-2]))].append(i)
    observed=np.zeros(2,dtype=int)
    null=np.zeros((2500,2),dtype=int)
    movable=0
    for ix in strata.values():
        mid=np.array([rows[i]["target_ids"][:-1] for i in ix])
        top=tops[ix,:d]
        end=gold[ix]
        observed+=np.sum(events(top,mid,end),axis=1)
        if len(np.unique(mid,axis=0))==1:
            null+=np.sum(events(top,mid,end),axis=1)
            continue
        movable+=len(ix)
        for b in range(len(null)):
            null[b]+=np.sum(events(top,mid[rng.permutation(len(ix))],end),axis=1)
    base=dict(model=model,group=rows[0]["group"],n=n,ref=d)
    x,y,z=correct[:,0],correct[:,d-1],correct[:,-1]
    summary=dict(**base, first_hit=x.sum(),ref_hit=y.sum(),last_hit=z.sum(),gain=(~x&y).sum(),loss=(x&~y).sum(),
                 late_gain=(~y&z).sum(),late_loss=(y&~z).sum(),always_right=correct[:,:d].all(1).sum(),
                 movable=movable)
    for j,key in enumerate(["any","all"]):
        summary[key]=observed[j]
        summary[key+"_null"]=null[:,j].mean()
        summary[key+"_lo"],summary[key+"_hi"]=np.quantile(null[:,j],[.025,.975])
    for end in (d,tops.shape[1]):
        relaxed=0
        strict=0
        mid_at_end=0
        for r in rows:
            seq=r["scores"][:end]
            target=r["target_ids"]
            strict+=int(events(np.array([[s["top_id"] for s in seq]]),
                               np.array([target[:-1]]),np.array(target[-1:]))[1][0])
            mid_at_end+=seq[-1]["top_id"] in target[:-1]
            stop=next((i for i,s in enumerate(seq) if s["top_id"]==target[-1]),None)
            if stop is None or r["group"]=="GSM2":
                continue
            step=0
            for s in seq[:stop]:
                if s["rank"][step]<=5 and s["p"][step]>s["p"][-1]:
                    step+=1
                    if step==len(target)-1:
                        relaxed+=1
                        break
        suffix="ref" if end==d else "last"
        summary["full_top1_"+suffix]=strict
        summary["full_top5_"+suffix]=relaxed if rows[0]["group"]!="GSM2" else None
        summary["mid_at_"+suffix]=mid_at_end
    return summary,[dict(**base,loop=t+1,correct=correct[:,t].sum(),total=n) for t in range(tops.shape[1])]


def matched_dynamics(all_rows):
    group={}
    for m in (INK,"parcae-770m"):
        group[m]={(r["dataset"],r["id"]):r for r in all_rows[m] if r["group"]!="GSM2"}
    keys=sorted(set.intersection(*(set(rr) for rr in group.values())))
    result=[]
    for m,rr in group.items():
        rows=[rr[k] for k in keys]
        for d in range(len(rows[0]["scores"])):
            scores=[r["scores"][d] for r in rows]
            correct=np.array([s["top_id"]==r["target_ids"][-1] for r,s in zip(rows,scores)])
            stat=dict(model=m,n=len(rows),loop=d+1,correct=correct.sum())
            for metric in ["prefix_step","tv"]:
                q=[None]*3 if d==0 else np.quantile([s[metric] for s in scores],[.25,.5,.75])
                for k,v in zip(["q25","median","q75"],q):
                    stat[metric+"_"+k]=v
            low=np.array([s["prefix_step"]<.05 for s in scores]) if d else np.zeros(len(rows),bool)
            stat.update(below_5pct=low.sum(),below_5pct_wrong=(low&~correct).sum())
            result.append(stat)
    return result


def main():
    data={model:load(model) for model in REF}
    summaries,curves=[],[]
    for model,rows in data.items():
        for group in GROUPS:
            selected=[r for r in rows if r["group"]==group]
            if selected:
                s,c=group_summary(selected,model,np.random.default_rng(282711))
                summaries.append(s)
                curves.extend(c)
    write("group_summary.csv",summaries)
    write("accuracy_by_loop.csv",curves)
    write("matched_dynamics.csv",matched_dynamics(data))
    index=[]
    for r in data[INK]:
        top=np.array([[s["top_id"] for s in r["scores"][:5]]])
        any_mid,complete=events(top,np.array([r["target_ids"][:-1]]),np.array(r["target_ids"][-1:]))
        index.append(dict(group=r["group"],id=r["id"],question=r["question"],expressions=" ; ".join(r["exprs"]),
                          annotated_values=" → ".join(r["values"]),top1_1_to_10=" → ".join(s["top"] for s in r["scores"]),
                          any_before_final=int(any_mid[0]),all_before_final=int(complete[0])))
    write("item_index.csv",index)


if __name__=="__main__":
    main()
