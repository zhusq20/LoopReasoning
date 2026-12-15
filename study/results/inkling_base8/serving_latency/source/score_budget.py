"""Confirm the prespecified five-to-ten pass contrast on 200 independent table groups."""
import json
import numpy as np
from analyze import dump,interval
from data import ROOT


def main():
    dest=ROOT/"results/tml-d24-varloop-research"
    load=lambda p:list(map(json.loads,p.read_text().splitlines()))
    rr=load(ROOT/"data/fixed_budget_confirm.jsonl")
    outputs={r["id"]:r for r in load(dest/"fixed_budget_confirm.jsonl")}
    assert len(rr)==len(outputs)==1200
    ok=np.array([[np.argmax(outputs[r["id"]]["scores"][str(d)]["option_logits"])==r["gold"] for d in (1,2,3,5,10)] for r in rr]).reshape(200,6,5)
    assert all(len({x["group"] for x in rr[j:j+6]})==1 for j in range(0,1200,6))
    rows=[]
    for k in ("all",*range(1,7)):
        selected=ok if k=="all" else ok[:,k-1:k]
        scores=selected.mean(1)
        diff=scores[:,-1]-scores[:,-2]
        lo,hi=interval(diff)
        rows.append(dict(k=k,n=selected.shape[0]*selected.shape[1],groups=200,**{f"accuracy_{d}":v for d,v in zip((1,2,3,5,10),scores.mean(0))},delta=diff.mean(),lo=lo,hi=hi))
    dump(dest/"fixed_budget_confirm.csv",rows)


if __name__=="__main__":main()
