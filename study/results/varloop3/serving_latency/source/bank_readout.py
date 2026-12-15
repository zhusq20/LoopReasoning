"""Ridge readouts of complete Inkling messages, with split-by-table inference."""
import json
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from analyze import dump
from data import ROOT

D=[0,1,2,3,5,10]
DEST=ROOT/"results/tml-d24-varloop-research/probe_bank"


def fit_predict(train,y,test):
    # Solve the same ridge objective in primal or dual form.
    n,f=train.shape
    mu=train.mean(0)
    x=train-mu
    bias=y.mean(0)
    penalty=.2*x.square().sum()/n
    if n>=f:
        gram=x.T@x
        gram.diagonal().add_(penalty)
        w=torch.linalg.solve(gram,x.T@(y-bias))
    else:
        gram=x@x.T
        gram.diagonal().add_(penalty)
        w=x.T@torch.linalg.solve(gram,y-bias)
    return (test-mu)@w+bias


def summarize(scores,labels,bs):
    idx=scores.argmax(-1)
    swap=labels.reshape(-1,2)[:,::-1].reshape(-1)
    right=idx==labels
    wrong=idx==swap
    margin=scores[np.arange(len(labels)),labels]-scores[np.arange(len(labels)),swap]
    paired=margin.reshape(-1,2).sum(1)
    lo,hi=np.quantile(right.reshape(-1,2).mean(1)[bs].mean(1),[.025,.975])
    return dict(acc=right.mean(),lo=lo,hi=hi,swapped=wrong.mean(),assignment=(np.mean(paired>0)+.5*np.mean(paired==0)))


def main(dest=DEST, *, plot=True):
    files=sorted(dest.glob("group_*.npz"))
    assert len(files)==375 and [int(p.stem.split("_")[1]) for p in files]==list(range(0,3000,8))
    def read(f):
        with np.load(f) as z:return z["states"],z["labels"]
    with ThreadPoolExecutor(8) as pool:data=list(pool.map(read,files))
    x=np.concatenate([z[0] for z in data]);y=np.concatenate([z[1] for z in data])
    del data
    assert x.shape[:3]==(6000,6,2) and y.shape==(6000,3)
    enc=torch.tensor(np.eye(5,dtype=np.float32)[y].reshape(len(y),15),device="cuda")
    rows=[]
    for p,pos in enumerate(("query_end","answer_prefix")):
        z=torch.tensor(x[:,:,p],device="cuda").float()
        for split in ("dev","test"):
            sl=slice(4000,5000) if split=="dev" else slice(5000,6000)
            target=y[sl]
            bs=np.random.default_rng(187).integers(500,size=(2000,500))
            for train_depth in ["shared",*D]:
                for groups in ([128,512,2000] if train_depth=="shared" else [2000]):
                    n=2*groups
                    tr=z[:n,1:].reshape(-1,z.shape[-1]) if train_depth=="shared" else z[:n,D.index(train_depth)]
                    labels=enc[:n].repeat_interleave(5,dim=0) if train_depth=="shared" else enc[:n]
                    out=fit_predict(tr,labels,z[sl].reshape(-1,z.shape[-1])).reshape(len(target),len(D),3,5).cpu().numpy()
                    for j in range(3):
                        for t,td in enumerate(D):
                            # The prelude uses different channels; compare it only with a prelude-trained decoder.
                            if (train_depth==0)!=(td==0):continue
                            rows.append(dict(split=split,position=pos,groups=groups,train_depth=train_depth,test_depth=td,hop=j+1,**summarize(out[:,t,j],target[:,j],bs)))
            # Permute training groups while preserving both queries, all depths and the gold-chain correlations.
            perm=np.random.default_rng(702).permutation(2000)
            shuffled=enc[:4000].reshape(2000,2,15)[perm].reshape(4000,15).repeat_interleave(5,0)
            out=fit_predict(z[:4000,1:].reshape(-1,z.shape[-1]),shuffled,z[sl].reshape(-1,z.shape[-1])).reshape(1000,6,3,5).cpu().numpy()
            for j in range(3):
                for t,td in enumerate(D[1:],1):
                    rows.append(dict(split=split,position=pos,groups=2000,train_depth="permuted",test_depth=td,hop=j+1,**summarize(out[:,t,j],target[:,j],bs)))
    dump(dest/"readouts.csv",rows)
    if not plot:return
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.2),layout="constrained")
    for ax,pos in zip(axes,("query_end","answer_prefix")):
        rr=[r for r in rows if r["split"]=="test" and r["groups"]==2000 and r["position"]==pos and r["train_depth"]=="shared"]
        mat=np.array([r["acc"] for r in rr]).reshape(3,5)
        im=ax.imshow(mat,vmin=.2,vmax=1,cmap="viridis",origin="lower",aspect="auto")
        ax.set(xticks=range(5),xticklabels=D[1:],yticks=range(3),yticklabels=[1,2,3],xlabel="Loop passes",ylabel="Target hop",title=pos.replace("_"," "))
        for j in range(3):
            for t in range(5):
                ax.text(t,j,f"{mat[j,t]:.2f}",ha="center",va="center",color="black" if mat[j,t]>.65 else "white")
    fig.colorbar(im,ax=axes,label="Held-out accuracy")
    fig.savefig(dest/"semantic_progress.png",dpi=170)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=["inkling-2-mini-base","tml-d24-varloop-research","inkling-2-mini"],default="tml-d24-varloop-research")
    name=p.parse_args().model
    main(ROOT/"results"/name/"probe_bank", plot=name!="inkling-2-mini-base")
