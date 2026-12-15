"""Collect within-checkpoint depth contrasts; keep tasks and checkpoint families distinct."""
import csv
import json
from pathlib import Path
from paper_depths import VAR_LOOPS
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import ROOT
from analyze import dump

MODELS=["ouro-1.4b","ouro-2.6b","huginn-0125","parcae-770m","tml-d24-varloop-research","inkling-2-mini"]


def read(p):
    with p.open() as f:return list(csv.DictReader(f))


def main():
    results=ROOT/"results"
    natural=[];dynamics=[]
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for model,ax in zip(MODELS,axes.flat):
        dest=results/model
        raw=read(dest/"behavior.csv")
        baseline={"ouro-1.4b":4,"ouro-2.6b":4,"huginn-0125":32,"parcae-770m":8,
                  "tml-d24-varloop-research":VAR_LOOPS,"inkling-2-mini":3}[model]
        sets={"ARC-Challenge":[r for r in raw if r["task"]=="arc"]}
        for file,title in (("fictional","Fictional lookup"),("csqa","CommonsenseQA")):
            if (dest/(file+".csv")).exists():sets[title]=[r for r in read(dest/(file+".csv")) if r["k"]=="all"]
        for title,rr in sets.items():
            ds=[int(r["depth"]) for r in rr]
            acc=[float(r.get("accuracy",r.get("mc"))) for r in rr]
            last=rr[-1]
            natural.append(dict(model=model,task=title,reference=baseline,last=ds[-1],first_accuracy=acc[0],reference_accuracy=acc[ds.index(baseline)],last_accuracy=acc[-1],delta=float(last.get("delta",last.get("native_delta"))),lo=float(last["lo"]),hi=float(last["hi"])))
            ax.plot(ds,acc,".-",label=title)
        if "Fictional lookup" not in sets:
            rr=[r for r in raw if r["task"]=="lookup"]
            ax.plot([int(r["depth"]) for r in rr],[float(r["mc"]) for r in rr],".--",label="Typed lookup (pilot)")
        ax.axvline(baseline,ls=":",color="0.55")
        ax.set(xscale="log",ylim=(0,1.03),xlabel="Passes",ylabel="Candidate accuracy",title=model)
        ax.set_xticks(ds,labels=ds)
        ax.legend(fontsize=7)
        group=[json.loads(p.read_text())["metrics"] for p in dest.glob("stress_*.json") if int(p.stem.split("_")[1])>=128]
        for horizon in (16,64,128):
            if not group:continue
            residual=np.array([[v["step"] for v in s[horizon-3:horizon]] for s in group])
            dynamics.append(dict(model=model,horizon=horizon,n=len(group),median_step=np.median(residual[:,-1]),**{f"last_three_below_{v}":int((residual<v).all(1).sum()) for v in (.01,.05,.1)}))
    dump(results/"depth_contrasts.csv",natural)
    dump(results/"long_horizon.csv",dynamics)
    fig.savefig(results/"depth_panel.png",dpi=170)


if __name__=="__main__":main()
