"""Matched prompt effects on the varloop 5-to-10 pass contrast."""
import json
import numpy as np
from data import ROOT
from analyze import dump,interval


def main():
    dst=ROOT/"results/tml-d24-varloop-research"
    def lines(p):return list(map(json.loads,p.read_text().splitlines()))
    ref={r["id"]:r for r in lines(dst/"fictional.jsonl")}
    pred={r["id"]:r for r in lines(dst/"sensitivity.jsonl")}
    data=lines(ROOT/"data/sensitivity.jsonl")
    assert len(ref)==1000 and len(pred)==len(data)==1600
    results=[]
    for arm in ("reverse","prefill","budget"):
        for k in ("all",*sorted({r["k"] for r in data if r["arm"]==arm})):
            rr=[r for r in data if r["arm"]==arm and (k=="all" or r["k"]==k)]
            def scores(outputs,field):
                return np.array([[np.argmax(outputs[r[field]]["scores"][str(d)]["option_logits"])==r["gold"] for d in (1,2,3,5,10)] for r in rr],dtype=float)
            new=scores(pred,"id")
            diff=new[:,-1]-new[:,-2]
            def clusters(v):
                groups={}
                for r,n in zip(rr,v):groups.setdefault(r["group"],[]).append(n)
                return np.array([np.mean(a) for a in groups.values()])
            lo,hi=interval(clusters(diff))
            row=dict(arm=arm,k=k,n=len(rr),**{f"accuracy_{d}":float(x) for d,x in zip((1,2,3,5,10),new.mean(0))},delta=diff.mean(),lo=lo,hi=hi,interaction=None,interaction_lo=None,interaction_hi=None)
            if arm!="budget":
                base=scores(ref,"original_id")
                inter=diff-(base[:,-1]-base[:,-2])
                row["interaction"]=inter.mean();row["interaction_lo"],row["interaction_hi"]=interval(clusters(inter))
            results.append(row)
    dump(dst/"sensitivity.csv",results)


if __name__=="__main__":main()
