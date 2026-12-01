"""Paired behavior, convergence sensitivity, and grouped intermediate decoding."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from data import DOMAINS, ROOT


def dump(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def interval(values):
    v = np.asarray(values)
    sample = np.random.default_rng(928).integers(len(v),size=(2500,len(v)))
    return np.quantile(v[sample].mean(1),[.025,.975]).tolist()


def ridge(train, y, test):
    # Training-only centering, dimension-independent ridge via mean row energy.
    mean = train.mean(0,keepdims=True)
    train,test = train-mean,test-mean
    target = np.eye(5)[y]
    gram = train@train.T
    lam = max(float(gram.diagonal().mean())*.2,1e-7)
    gram.flat[::len(train)+1] += lam
    return (test@train.T)@np.linalg.solve(gram,target-target.mean(0))+target.mean(0)


def probes(dest, records, depths):
    records = sorted(records,key=lambda r:r["id"])
    assert len(records)==192
    with ThreadPoolExecutor(8) as pool:
        x=np.stack(list(pool.map(lambda r: np.load(dest/f"{r['id']}.npz")["states"],records))).astype(np.float32)
    # Preselected table split, paired queries kept together. Test 32 groups.
    tr=np.array([r["group_index"]<64 for r in records])
    y=np.array([[DOMAINS[j].index(r["chain"][j]) for j in (1,2,3)] for r in records])
    rows,transfer=[],[]
    for p,pos in enumerate(("query_end","answer_prefix")):
        z=x[:,:,p]
        for j in range(3):
            train, test = z[tr],z[~tr]
            labels, truth = y[tr,j],y[~tr,j]
            nt,nd,f=test.shape
            pred = ridge(train[:,1:].reshape(-1,f),np.repeat(labels,nd-1),test.reshape(-1,f)).reshape(nt,nd,5)
            for d,r in enumerate([0]+depths):
                acc=(pred[:,d].argmax(1)==truth)
                lo,hi=interval(acc.reshape(-1,2).mean(1))
                mate=pred[:,d].argmax(1)==truth.reshape(-1,2)[:,::-1].reshape(-1)
                rows.append(dict(position=pos,hop=j+1,depth=r,shared=acc.mean(),lo=lo,hi=hi,
                                 swapped_query=mate.mean(),paired_advantage=(acc.astype(float)-mate).mean()))
                pr=ridge(train[:,d],labels,test.reshape(-1,f)).argmax(1).reshape(nt,nd)
                for s,td in enumerate([0]+depths):
                    transfer.append(dict(position=pos,hop=j+1,train_depth=r,test_depth=td,accuracy=(pr[:,s]==truth).mean()))
            rng=np.random.default_rng(1883)
            perm=labels.reshape(-1,2)[rng.permutation(len(labels)//2)].reshape(-1)
            null=ridge(train[:,1:].reshape(-1,f),np.repeat(perm,nd-1),test.reshape(-1,f)).argmax(1).reshape(nt,nd)
            for d,row in enumerate(rows[-nd:]): row["permuted_training_labels"]=(null[:,d]==truth).mean()
    dump(dest/"probes.csv",rows)
    dump(dest/"transfer.csv",transfer)
    return np.array([r["shared"] for r in rows if r["position"]=="answer_prefix"]).reshape(3,-1)


def analyze(dest):
    data=[json.loads(l) for l in (ROOT/"data/pilot.jsonl").read_text().splitlines()]
    ds=json.loads((dest/"manifest.json").read_text())["grid"]
    native=3 if dest.name=="inkling-2-mini" else 8 if "parcae" in dest.name else 32 if "huginn" in dest.name else 5 if "tml" in dest.name else 4
    def read(r):
        return {**r,**json.loads((dest/f"{r['id']}.json").read_text())}
    with ThreadPoolExecutor(8) as pool:
        rows=list(pool.map(read,data))
    behavior,dyn=[],[]
    accmap=[]
    for label,group in [("arc",[r for r in rows if r["task"]=="arc"]),("lookup",[r for r in rows if r["task"]=="lookup"])]+[(f"hop{k}",[r for r in rows if r["task"]=="lookup" and r["k"]==k]) for k in range(1,11)]:
        accs=[]
        for d in ds:
            cur,base=[np.array([np.argmax(r["scores"][str(z)]["option_logits"])==r["gold"] for r in group]) for z in (d,native)]
            def token_ok(r):
                return r["scores"][str(d)]["top_text"].strip()==chr(65+r["gold"])
            diff=cur.astype(float)-base
            lo,hi=interval(diff)
            behavior.append(dict(task=label,depth=d,n=len(cur),mc=cur.mean(),first_token=np.mean([token_ok(r) for r in group]),native_delta=diff.mean(),lo=lo,hi=hi,improved=sum(cur&~base),regressed=sum(~cur&base),gold_nll=-np.mean([r["scores"][str(d)]["gold_logp"] for r in group])))
            accs.append(cur.mean())
        if label.startswith("hop"): accmap.append(accs)
        if label not in ("arc","lookup"): continue
        step=np.array([r["steps"] for r in group],dtype=float)
        for j in range(1,step.shape[1]):
            dr=step[:,j,0]
            drow=dict(task=label,depth=j+1,median_full=np.median(dr),p90_full=np.quantile(dr,.9),median_last=np.median(step[:,j,1]),cos_last=np.median(step[:,j,2]))
            for thresh in (.01,.05,.10):
                drow[f"last_three_below_{thresh}"]=float(np.mean((step[:,max(0,j-2):j+1,0]<thresh).all(1))) if j>=2 else None
            dyn.append(drow)
    dump(dest/"behavior.csv",behavior)
    dump(dest/"dynamics.csv",dyn)
    heat=probes(dest,[r for r in rows if r["task"]=="probe"],ds)
    fig,axs=plt.subplots(1,3,figsize=(13,3.9),layout="constrained")
    for ax,mat,title,dep,yt in zip(axs[:2],(accmap,heat),("Lookup accuracy","Held-out intermediate decoding"),(ds,[0]+ds),(range(1,11),range(1,4))):
        im=ax.imshow(mat,aspect="auto",vmin=0,vmax=1,origin="lower",cmap="viridis")
        ax.set(xticks=range(len(dep)),xticklabels=dep,yticks=range(len(yt)),yticklabels=yt,xlabel="Recurrent passes",ylabel="Hop",title=title)
        fig.colorbar(im,ax=ax,shrink=.8)
    for task in ("lookup","arc"):
        rr=[r for r in dyn if r["task"]==task]
        axs[2].plot([r["depth"] for r in rr],[r["median_full"] for r in rr],label=task)
    axs[2].set(yscale="log",xlabel="Recurrent passes",ylabel="Median relative step (all positions)",title="Recurrent state motion")
    axs[2].legend()
    fig.suptitle(dest.name)
    fig.savefig(dest/"pilot.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    analyze(ROOT/"results"/p.parse_args().model)
