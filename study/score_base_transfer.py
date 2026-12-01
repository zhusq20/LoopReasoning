"""Paired causal contrasts by depth for frozen base models and Parcae retention variants."""
import json
import numpy as np
from analyze import dump,interval
from data import ROOT

MODELS=("ouro-1.4b","ouro-2.6b","huginn-0125","parcae-770m")
ARMS={"input":("change","sham"),"all":("all_change","all_sham"),"query":("query_change","query_sham")}


def load(path):
    rows=list(map(json.loads,path.read_text().splitlines()))
    assert len(rows)==len({r["ix"]//2 for r in rows})==200
    return sorted(rows,key=lambda r:r["ix"])


def outcomes(rows,d,arm):
    logits=np.array([r["scores"][str(d)][arm] for r in rows]);cf=np.array([r["cf"] for r in rows])
    gold=np.array([r["gold"] for r in rows])
    prob=np.exp(logits-logits.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
    ix=np.arange(len(rows));pred=logits.argmax(1)
    return (pred==cf).astype(float),prob[ix,cf],(pred==gold).astype(float)


def main():
    summary=[];doses=[]
    for model in MODELS:
        dest=ROOT/"results"/model
        base=load(dest/"base_map_transfer.jsonl")
        for after,relax in ([(0,0),(8,.5),(8,1.),(1,.5),(1,1.)] if model=="parcae-770m" else [(0,0)]):
            rows=base if not relax else load(dest/(f"transfer_retention_{relax}.jsonl" if after==8 else f"transfer_after_{after}_retention_{relax}.jsonl"))
            assert [r["ix"] for r in rows]==[r["ix"] for r in base]
            if relax:
                assert all(r["scores"][str(after)]==b["scores"][str(after)] for r,b in zip(rows,base))
            for d in map(int,rows[0]["scores"]):
                for scope,(change,sham) in ARMS.items():
                    c,pc,_=outcomes(rows,d,change);s,ps,_=outcomes(rows,d,sham)
                    c1=outcomes(rows,1,change)[0];s1=outcomes(rows,1,sham)[0]
                    diff=c-s;dp=pc-ps;depth_diff=diff-(c1-s1)
                    lo,hi=interval(diff);lp,hp=interval(dp);ld,hd=interval(depth_diff)
                    clean=outcomes(rows,d,"clean")[2]
                    summary.append(dict(model=model,after=after,relax=relax,depth=d,scope=scope,n=len(rows),clean_acc=clean.mean(),changed=c.mean(),sham=s.mean(),delta=diff.mean(),lo=lo,hi=hi,prob_delta=dp.mean(),prob_lo=lp,prob_hi=hp,vs_pass1=depth_diff.mean(),vs1_lo=ld,vs1_hi=hd))
                    if relax and d>after:
                        base_effect=outcomes(base,d,change)[0]-outcomes(base,d,sham)[0]
                        change_in_effect=diff-base_effect
                        lo,hi=interval(change_in_effect)
                        acc_diff=clean-outcomes(base,d,"clean")[2]
                        al,ah=interval(acc_diff)
                        doses.append(dict(depth=d,after=after,relax=relax,scope=scope,specificity_change=change_in_effect.mean(),lo=lo,hi=hi,clean_accuracy_change=acc_diff.mean(),clean_lo=al,clean_hi=ah))
    dump(ROOT/"results/base_transfer.csv",summary)
    dump(ROOT/"results/parcae-770m/retention_vs_transfer.csv",doses)


if __name__=="__main__":main()
