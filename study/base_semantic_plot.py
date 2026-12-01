"""Show held-out intermediate accessibility on the same three-hop table groups."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import ROOT


def main():
    models=["ouro-1.4b","ouro-2.6b","huginn-0125","parcae-770m","tml-d24-varloop-research"]
    fig,axes=plt.subplots(2,len(models),figsize=(15,5),layout="constrained")
    for i,model in enumerate(models):
        dst=ROOT/"results"/model
        if i==4:
            rows=[dict(depth=r["test_depth"],location=r["position"],acc=r["acc"],hop=r["hop"]) for r in csv.DictReader((dst/"probe_bank/readouts.csv").open()) if r["groups"]=="2000" and r["split"]=="test" and r["train_depth"]=="shared"]
        else:
            rows=[r for r in csv.DictReader((dst/"large_probe/readouts.csv").open()) if r["train"]=="shared"]
        ds=sorted({int(r["depth"]) for r in rows})
        for j,pos in enumerate(("query_end","answer_prefix")):
            ax=axes[j,i]
            mat=np.array([[float(next(r["acc"] for r in rows if (r["location"],int(r["hop"]),int(r["depth"]))==(pos,h,d))) for d in ds] for h in (1,2,3)])
            im=ax.imshow(mat,vmin=.15,vmax=1,aspect="auto",origin="lower",cmap="viridis")
            ax.set(xticks=range(len(ds)),xticklabels=ds,yticks=range(3),yticklabels=[1,2,3])
            for y,x in np.ndindex(mat.shape):ax.text(x,y,f"{mat[y,x]:.2f}",ha="center",va="center",fontsize=7,color="black" if mat[y,x]>.66 else "white")
            if i==0:ax.set_ylabel(pos.replace("_"," ")+"\nTarget hop")
            if j==0:ax.set_title(model if i<4 else "Inkling varloop",fontsize=10)
            if j==1:ax.set_xlabel("Passes")
    fig.colorbar(im,ax=axes,label="Held-out probe accuracy (chance 0.20)",shrink=.8)
    fig.savefig(ROOT/"results/base_semantic_comparison.png",dpi=175)


if __name__=="__main__":main()
