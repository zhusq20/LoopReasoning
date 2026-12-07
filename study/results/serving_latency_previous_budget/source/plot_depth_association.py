"""Annotated checkpoint-level observations using equal relative extrapolation depths."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from depth_association import OUT


def main():
    with (OUT/"model_metrics.csv").open() as f:data=list(csv.DictReader(f))
    with (OUT/"correlations.csv").open() as f:
        corr={(r["speed"],r["outcome"]):float(r["rho"]) for r in csv.DictReader(f)}
    names=["Ouro 1.4B","Ouro 2.6B","Huginn","Parcae","Inkling var.","Inkling fixed"]
    colors=["#326da3","#326da3","#a25111","#13726d","#934d78","#934d78"]
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for row,(yy,ylab) in enumerate([("regular_gain","ARC and CSQA mean change (pp)"),("chain_acc","MQuAKE two-hop accuracy (%)")]):
        for col,(xx,xlab) in enumerate([("early","Early step reduction per pass (%)"),("t05","Restricted passes to sustained 5% (faster →)")]):
            ax=axes[row,col]
            for i,r in enumerate(data):
                x=float(r[xx])*(100 if xx=="early" else -1);y=100*float(r[yy])
                ax.scatter(x,y,color=colors[i],s=37,zorder=3)
                dx,dy=4,4
                if col==0 and i==3:dx,dy=-4,5
                if col==1 and row==1:
                    dx=5
                    dy={4:6,5:0,1:-4}.get(i,2)
                ax.annotate(names[i],(x,y),xytext=(dx,dy),textcoords="offset points",fontsize=8,ha="right" if dx<0 else "left")
            if xx=="t05":
                ax.set_xlim(143,-25)
                ax.set_xticks([128,96,64,32,0])
            else:ax.set_xlim(-1,48)
            if yy=="regular_gain":ax.axhline(0,ls="--",lw=.8,color=".5")
            ax.margins(y=.22)
            ax.set(xlabel=xlab,ylabel=ylab,title=f"Spearman ρ = {corr[xx,yy]:+.2f}  (6 checkpoints)")
            ax.grid(alpha=.14)
    fig.savefig(OUT/"convergence_and_performance.png",dpi=170)


if __name__=="__main__":main()
