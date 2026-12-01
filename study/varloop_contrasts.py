"""Forest plot of the same 5-to-10 pass contrast across inference conditions."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import ROOT


def row(file,**where):
    with file.open() as f:
        found=[r for r in csv.DictReader(f) if all(r[k]==v for k,v in where.items())]
    assert len(found)==1
    return found[0]


def main():
    dest=ROOT/"results/tml-d24-varloop-research"
    data=[
        ("Fictional lookup · direct",row(dest/"fictional.csv",depth="10",k="all")),
        ("Fictional lookup · greedy exact",row(dest/"fictional_greedy.csv",depth="10",k="all")),
        ("Fictional lookup · reverse table order",row(dest/"sensitivity.csv",arm="reverse",k="all")),
        ("Fictional lookup · answer prefill",row(dest/"sensitivity.csv",arm="prefill",k="all")),
        ("Six shared tables · exploratory",row(dest/"sensitivity.csv",arm="budget",k="all")),
        ("Six shared tables · new sample",row(dest/"fixed_budget_confirm.csv",k="all")),
        ("MQuAKE · two-hop facts",row(dest/"natural_chains.csv",depth="10",subset="all")),
        ("MQuAKE · both facts known at 5",row(dest/"natural_chains.csv",depth="10",subset="both_known_at_reference")),
        ("ARC-Challenge",row(dest/"behavior.csv",depth="10",task="arc")),
        ("CommonsenseQA",row(dest/"csqa.csv",depth="10",k="all")),
    ]
    fig,ax=plt.subplots(figsize=(9.5,5.4),layout="constrained")
    for y,(label,r) in enumerate(data):
        diff=100*float(r.get("delta",r.get("native_delta")));lo,hi=[100*float(r[k]) for k in ("lo","hi")]
        ax.errorbar(diff,y,xerr=[[diff-lo],[hi-diff]],fmt="o",capsize=3,color="#007263" if y in (4,5) else "#234a74")
    ax.set_yticks(range(len(data)),[f"{label}  (n={r['n']})" for label,r in data])
    ax.invert_yaxis()
    ax.axvline(0,ls="--",color=".5",lw=.9)
    ax.set(xlabel="Change in accuracy from 5 to 10 passes (percentage points)",title="Inkling varloop: extrapolation on matched questions")
    ax.grid(axis="x",alpha=.15)
    fig.savefig(dest/"extrapolation.png",dpi=180)


if __name__=="__main__":main()
