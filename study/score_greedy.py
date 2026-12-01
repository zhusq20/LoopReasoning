"""Score full-string greedy responses paired by item and stratified by hop."""
import json
import numpy as np
from analyze import dump
from data import ROOT


def main():
    dest=ROOT/"results/tml-d24-varloop-research"
    data=list(map(json.loads,(ROOT/"data/fictional1000.jsonl").read_text().splitlines()))
    rows=[r for f in sorted(dest.glob("fictional_greedy_*_of_3.jsonl")) for r in map(json.loads,f.read_text().splitlines())]
    if not rows:
        rows=list(map(json.loads,(dest/"fictional_greedy_0_of_1.jsonl").read_text().splitlines()))
    indexed={(r["id"],r["depth"]):r for r in rows}
    assert len(indexed)==len(rows)==5000
    depths=(1,2,3,5,10);result=[]
    for k in ("all",*range(1,11)):
        rr=[r for r in data if k=="all" or r["k"]==k]
        rng=np.random.default_rng(2712);hops=np.array([r["k"] for r in rr])
        bs=np.hstack([rng.choice(idx,(2000,len(idx))) for h in np.unique(hops) if len(idx:=np.where(hops==h)[0])])
        for d in depths:
            out=[indexed[(r["id"],d)] for r in rr]
            ok=np.array([r["exact"] for r in out])
            ref=np.array([indexed[(r["id"],5)]["exact"] for r in rr])
            dif=ok.astype(float)-ref;lo,hi=np.quantile(dif[bs].mean(1),[.025,.975])
            result.append(dict(k=k,depth=d,n=len(rr),exact=ok.mean(),stopped=np.mean([r["ended"] for r in out]),delta=dif.mean(),lo=lo,hi=hi))
    dump(dest/"fictional_greedy.csv",result)


if __name__=="__main__":main()
