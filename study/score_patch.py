"""Summarize matched recipient-rule switches with remaining passes."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze import dump,interval
from data import ROOT,DOMAINS,lookup


def score():
    dest=ROOT/"results/tml-d24-varloop-research/probe_bank"
    obj=json.loads((dest/"patch200.json").read_text())
    pairs=obj["pairs"]
    rows=[]
    ds=list(map(int,pairs[0]["arms"]["identity"]))
    for depth in ds:
        responses={}
        for arm in pairs[0]["arms"]:
            block=[r["arms"][arm][str(depth)] for r in pairs]
            opt=np.array([q["option_logits"] for q in block])
            pred=opt.argmax(1)
            p=np.exp(opt-opt.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
            cf=np.array([r["cf"]["change"] for r in pairs])
            alt=np.array([r["cf"]["alternate"] for r in pairs])
            original=np.array([r["gold"] for r in pairs])
            donor=np.array([r["donor_final"] for r in pairs])
            hits=(pred==cf).astype(float)
            prob=p[np.arange(len(cf)),cf]
            responses[arm]=(hits,prob)
            decoded=np.array([q["probe"] for q in block])
            # Table group numbers are unique. Regenerate recipient gold suffix maps from stored seeds.
            mids=[]
            for z in pairs:
                ix=z["ix"]
                r=list(lookup(3,1000+ix//2,True))[ix%2]
                f=dict(s.split(" -> ") for s in r["prompt"].splitlines()[1].split(", "))
                mids.append(DOMAINS[2].index(f[DOMAINS[1][z["donor_hops"][0]]]))
            rows.append(dict(depth=depth,arm=arm,n=len(pairs),cf=hits.mean(),original=(pred==original).mean(),donor_final=(pred==donor).mean(),alternate=(pred==alt).mean(),cf_prob=prob.mean(),hop1_donor=(decoded[:,0]==[r["donor_hops"][0] for r in pairs]).mean(),hop2_recomposed=(decoded[:,1]==mids).mean()))
        for row in rows[-len(responses):]:
            hits,prob=responses[row["arm"]]
            for name in ("identity","orthogonal"):
                base,basep=responses[name]
                diff=hits-base;dp=prob-basep
                row["diff_"+name]=diff.mean()
                row["lo_"+name],row["hi_"+name]=interval(diff)
                row["prob_diff_"+name]=dp.mean()
                row["prob_lo_"+name],row["prob_hi_"+name]=interval(dp)
    dump(dest/"patch_effects.csv",rows)
    controls={}
    for role in ("original","counterfactual"):
        controls[role]=np.mean([np.argmax(r["explicit_suffix"][role])==(r["gold"] if role=="original" else r["cf"]["change"]) for r in pairs])
    controls["direct_readout_target"]=np.mean([r["direct_readout_target"] for r in pairs])
    (dest/"patch_controls.json").write_text(json.dumps(controls))
    fig,ax=plt.subplots(figsize=(6.3,3.6),layout="constrained")
    for arm in ("change","orthogonal","same","whole","identity"):
        rr=[r for r in rows if r["arm"]==arm]
        ax.plot(ds,[r["cf"] for r in rr],".-",label=arm)
    ax.set(xticks=ds,xlabel="Readout pass",ylabel="Recipient-rule counterfactual answer rate")
    ax.legend(ncols=2)
    fig.savefig(dest/"recomposition.png",dpi=170)


if __name__=="__main__":score()
