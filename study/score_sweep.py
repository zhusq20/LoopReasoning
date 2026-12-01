"""Stratified paired uncertainty on fictional lookup and independent CSQA items."""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from data import ROOT
from analyze import dump


def score(model,dataset):
    dest=ROOT/"results"/model
    data=[json.loads(l) for l in (ROOT/"data"/("fictional1000.jsonl" if dataset=="fictional" else dataset+".jsonl")).read_text().splitlines()]
    predicted=[json.loads(l) for l in (dest/(dataset+".jsonl")).read_text().splitlines()]
    by_id={r["id"]:r for r in predicted}
    assert sorted(by_id)==sorted(r["id"] for r in data) and len(predicted)==len(data)
    ds=list(map(int,predicted[0]["scores"]))
    ref=8 if model.startswith("parcae") else 5 if model.startswith("tml") else 32 if model.startswith("huginn") else 4
    by_hop=sorted(set(r["k"] for r in data))
    summary=[]
    for k in ["all",*by_hop]:
        rr=[r for r in data if k=="all" or r["k"]==k]
        if len(rr)==len(data) and k!="all":continue
        correct=np.array([[np.argmax(by_id[r["id"]]["scores"][str(d)]["option_logits"])==r["gold"] for d in ds] for r in rr])
        native=correct[:,ds.index(ref)]
        rng=np.random.default_rng(2712)
        index=np.arange(len(rr))
        hops=np.array([r["k"] for r in rr])
        bs=np.hstack([rng.choice(idx,(2000,len(idx))) for h in np.unique(hops) if len(idx:=index[hops==h])])
        for i,d in enumerate(ds):
            cur=correct[:,i]; diff=cur.astype(float)-native
            lo,hi=np.quantile(diff[bs].mean(1),[.025,.975])
            acc_lo,acc_hi=np.quantile(cur[bs].mean(1),[.025,.975])
            summary.append(dict(k=k,depth=d,n=len(rr),accuracy=cur.mean(),acc_lo=acc_lo,acc_hi=acc_hi,delta=diff.mean(),lo=lo,hi=hi,win=sum(cur&~native),loss=sum(native&~cur),free_letter=np.mean([by_id[r["id"]]["scores"][str(d)]["top_text"].strip()==chr(65+r["gold"]) for r in rr]),gold_nll=-np.mean([by_id[r["id"]]["scores"][str(d)]["gold_logp"] for r in rr])))
    dump(dest/(dataset+".csv"),summary)
    if dataset=="fictional":
        fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
        for d in ds:
            arr=[r["accuracy"] for r in summary if r["k"]!="all" and r["depth"]==d]
            ax.plot(by_hop,arr,".-",label=str(d))
        ax.axhline(.2,color=".45",ls="--")
        ax.set(xlabel="Lookup hops",ylabel="Candidate accuracy",ylim=(0,1.03),xticks=by_hop)
        ax.legend(title="Passes",ncols=2)
        mat=[[r["delta"] for r in summary if r["k"]==k] for k in by_hop]
        lim=max(.05,float(np.abs(mat).max()))
        im=bx.imshow(mat,vmin=-lim,vmax=lim,cmap="RdBu",origin="lower",aspect="auto")
        bx.set(xticks=range(len(ds)),xticklabels=ds,yticks=range(len(by_hop)),yticklabels=by_hop,xlabel="Passes",ylabel="Lookup hops",title=f"Accuracy change from {ref} passes")
        fig.colorbar(im,ax=bx)
        fig.suptitle(model+" · 100 independent tables per hop")
        fig.savefig(dest/"fictional.png",dpi=170)
        plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("dataset",choices=["fictional","csqa","csqa5"])
    a=p.parse_args()
    score(a.model,a.dataset)
