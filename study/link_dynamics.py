"""Can native-depth motion predict later gold-log-probability gain on the same question?"""
import json
from pathlib import Path
from paper_depths import VAR_LOOPS
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.stats import rankdata
from analyze import dump
from combine import MODELS
from data import ROOT


def rho(x,y,k):
    # Within-hop rank centering controls for unequal prompt lengths across hops.
    a=np.zeros_like(x);b=np.zeros_like(y)
    for hop in np.unique(k):
        ix=k==hop
        a[ix]=rankdata(x[ix]);b[ix]=rankdata(y[ix])
        a[ix]-=a[ix].mean();b[ix]-=b[ix].mean()
    return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))


def main():
    data=[json.loads(l) for l in (ROOT/"data/pilot.jsonl").read_text().splitlines()]
    rows=[]
    for model in MODELS:
        dest=ROOT/"results"/model
        ref={"tml-d24-varloop-research":VAR_LOOPS,"inkling-2-mini":3,"huginn-0125":32,"parcae-770m":8}.get(model,4)
        deep=json.loads((dest/"manifest.json").read_text())["grid"][-1]
        for task in ("arc","lookup"):
            rr=[r for r in data if r["task"]==task]
            with ThreadPoolExecutor(8) as pool:
                raw=list(pool.map(lambda r: json.loads((dest/f"{r['id']}.json").read_text()),rr))
            x=np.array([r["steps"][ref-1][0] for r in raw]);k=np.array([r["k"] for r in rr])
            y=np.array([r["scores"][str(deep)]["gold_logp"]-r["scores"][str(ref)]["gold_logp"] for r in raw])
            rg=np.random.default_rng(118)
            groups=[np.where(k==h)[0] for h in np.unique(k)]
            boot=[]
            for _ in range(800):
                idx=np.concatenate([rg.choice(z,len(z)) for z in groups])
                boot.append(rho(x[idx],y[idx],k[idx]))
            lo,hi=np.quantile(boot,[.025,.975])
            rows.append(dict(model=model,task=task,reference=ref,deep=deep,n=len(k),rho=rho(x,y,k),lo=lo,hi=hi))
    dump(ROOT/"results/motion_vs_gain.csv",rows)


if __name__=="__main__":main()
