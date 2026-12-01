"""Cross-checkpoint links between convergence, accuracy changes and multihop ability."""
import csv
from itertools import permutations
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from analyze import dump
from data import ROOT

MODELS=("ouro-1.4b","ouro-2.6b","huginn-0125","parcae-770m","tml-d24-varloop-research","inkling-2-mini")
FAMILY=np.array(["Ouro","Ouro","Huginn","Parcae","Inkling","Inkling"])
REF=(4,4,32,8,5,3)
MAX=(16,16,64,64,10,16)
OUT=ROOT/"results/depth_association"
NBOOT=2000


def lines(path):
    return list(map(json.loads,path.read_text().splitlines()))


def resamples(groups,rng):
    groups=np.asarray(groups)
    return np.hstack([rng.choice(ix,size=(NBOOT,len(ix))) for g in np.unique(groups) if len(ix:=np.where(groups==g)[0])])


def settling(steps,tol):
    # Input starts at pass 2. Require three observations and no future violation.
    valid=np.flatnonzero(steps>=tol)
    start=2 if not len(valid) else int(valid[-1])+3
    return start if start<=126 else 129


def kinetics(models):
    pilot=lines(ROOT/"data/pilot.jsonl")[:248]
    assert len(pilot)==248 and all(r['task'] in ('arc','lookup') for r in pilot)
    design=np.arange(2,9,dtype=float);design-=design.mean()
    result={}
    long_ids=[0,1,2,3,*range(128,138)]
    rng=np.random.default_rng(4301)
    arc_boot=resamples([0]*128,np.random.default_rng(1079))
    lookup_boot=resamples([r["k"] for r in pilot[128:]],rng)
    pidx=np.hstack([arc_boot,128+lookup_boot])
    tidx=resamples([0]*4+[1]*10,rng)
    for m in models:
        dest=ROOT/"results"/m
        trajectories=[json.loads((dest/f"{r['id']}.json").read_text())["steps"] for r in pilot]
        steps=np.array([[j[0] for j in trajectory[1:8]] for trajectory in trajectories])
        slopes=-np.log(steps)@design/(design@design)
        long=np.array([[s["step"] for s in json.loads((dest/f"stress_{i}.json").read_text())["metrics"][1:]] for i in long_ids])
        assert long.shape==(14,127) and np.isfinite(long).all()
        # Per-question early contraction, expressed as fractional decrease per pass.
        early=1-np.exp(-slopes)
        x={"early":(np.median(early),np.median(early[pidx],axis=1))}
        ref=REF[MODELS.index(m)]
        history=np.array([[j[0] for j in trajectory[1:ref]] for trajectory in trajectories])
        ref_design=np.arange(2,ref+1,dtype=float);ref_design-=ref_design.mean()
        ref_rate=1-np.exp(np.log(history)@ref_design/(ref_design@ref_design))
        ref_step=-history[:,-1]
        x["native_rate"]=(np.median(ref_rate),np.median(ref_rate[pidx],axis=1))
        x["native_step"]=(np.median(ref_step),np.median(ref_step[pidx],axis=1))
        for k,t in [("t01",.01),("t05",.05),("t10",.10)]:
            times=np.array([settling(v,t) for v in long])
            restricted=np.minimum(times,128)
            x[k]=(-restricted.mean(),-restricted[tidx].mean(1))
            if k=="t05":x["t05_median"]=(-np.median(restricted),-np.median(restricted[tidx],axis=1))
            x[k+"_hits"]=(int((times<=128).sum()),None)
        late=-np.median(long[:,-9:],axis=1)
        x["late"]=(np.median(late),np.median(late[tidx],axis=1))
        # The primary per-pass fit is repeated in layer units to expose dependence on block width.
        layer_count={"ouro-1.4b":24,"ouro-2.6b":48,"huginn-0125":4,"parcae-770m":6,"tml-d24-varloop-research":12,"inkling-2-mini":12}[m]
        eff=1-np.exp(-slopes/layer_count)
        x["per_layer"]=(np.median(eff),np.median(eff[pidx],axis=1))
        result[m]=x
    return result


def predictions(m,task,meta,ds):
    dest=ROOT/"results"/m
    if m=="inkling-2-mini":dest=dest/"depth_association"
    if task=="arc" and m!="inkling-2-mini":
        rows=[json.loads((dest/f"{r['id']}.json").read_text()) for r in meta]
    else:
        file={"arc":"pilot_arc","toy":"fictional","chain":"natural_chains","csqa":"csqa"}[task]
        rows=lines(dest/(file+".jsonl"))
    by_id={r['id']:r for r in rows}
    assert len(by_id)==len(rows)==len(meta)
    return {d:np.array([np.argmax(by_id[r["id"]]["scores"][str(d)]["option_logits"]) for r in meta]) for d in ds}


def probe_value(m,ref):
    dest=ROOT/"results"/m
    if "inkling" in m or m.startswith("tml"):
        path=dest/"probe_bank/readouts.csv"
        if not path.exists():return None
        with path.open() as f:
            source=[r for r in csv.DictReader(f) if r["position"]=="answer_prefix" and r["split"]=="test" and r["groups"]=="2000" and int(r["hop"]) in (2,3)]
        def values(d,specific):
            method=str(d) if specific else "shared"
            return [float(r["acc"]) for r in source if r["train_depth"]==method and int(r["test_depth"])==d]
    else:
        with (dest/"large_probe/readouts.csv").open() as f:
            source=[r for r in csv.DictReader(f) if r["location"]=="answer_prefix" and int(r["hop"]) in (2,3)]
        def values(d,specific):
            method="depth_specific" if specific else "shared"
            return [float(r["acc"]) for r in source if r["train"]==method and int(r["depth"])==d]
    v,initial,spec=[values(d,r) for d,r in ((ref,False),(1,False),(ref,True))]
    assert len(v)==len(initial)==len(spec)==2
    return np.mean(v),np.mean(v)-np.mean(initial),np.mean(spec)


def performance(models):
    pilot=lines(ROOT/"data/pilot.jsonl")
    data={"arc":[r for r in pilot if r["task"]=="arc"],"csqa":lines(ROOT/"data/csqa.jsonl"),"toy":lines(ROOT/"data/fictional1000.jsonl"),"chain":lines(ROOT/"data/natural_chains.jsonl")}
    gold={k:np.array([r["gold"] for r in v]) for k,v in data.items()}
    rng=np.random.default_rng(1079)
    boot={k:resamples(g,rng) for k,g in [("arc",[0]*128),("csqa",[0]*128),("toy",[r["k"] for r in data["toy"]]),("chain",[0]*128)]}
    rates={}
    for m in models:
        i=MODELS.index(m);ref=REF[i];deep=2*ref
        stats={}
        def summarize(k,vec,idx):
            stats[k]=(vec.mean(),vec[idx].mean(axis=1))
        for task in data:
            p=predictions(m,task,data[task],set([1,ref,deep,MAX[i]]))
            hit={d:(v==gold[task]).astype(float) for d,v in p.items()}
            if task in ("arc","csqa"):
                for k,vec in [("gain",hit[deep]-hit[ref]),("extreme",hit[MAX[i]]-hit[ref]),("shallow_gain",hit[ref]-hit[1]),("ref",hit[ref]),("flip",p[ref]!=p[deep]),("win",(hit[ref]==0)&(hit[deep]==1)),("loss",(hit[ref]==1)&(hit[deep]==0))]:
                    summarize(task+"_"+k,vec,boot[task])
            elif task=="toy":
                keep=np.array([r["k"]>=2 for r in data[task]])
                idx=boot["toy"][:,~(np.array(sorted(r["k"] for r in data[task]))==1)]
                for k,vec in [("toy_acc",hit[ref]),("toy_gain",hit[deep]-hit[ref])]:
                    stats[k]=(vec[keep].mean(),vec[idx].mean(1))
            else:
                hit={d:v.reshape(128,2,4) for d,v in hit.items()}
                for k,vec in [("chain_acc",hit[ref][:,:,2]),("chain_gain",hit[deep][:,:,2]-hit[ref][:,:,2]),("composition_gain",(hit[ref]-hit[1])[:,:,2]-(hit[ref]-hit[1])[:,:,3]),("composition_gap",hit[ref][:,:,2]-hit[ref][:,:,3]),("fact_avg",hit[ref][:,:,:2].mean(2))]:
                    summarize(k,vec.mean(1),boot["chain"])
                known=(hit[ref][:,:,0]*hit[ref][:,:,1])
                total=known.sum(1);correct=(known*hit[ref][:,:,2]).sum(1)
                indices=boot["chain"]
                stats["chain_known"]=(correct.sum()/total.sum(),correct[indices].sum(1)/total[indices].sum(1))
                stats["known_n"]=(int(total.sum()),None)
        for suffix in ("gain","flip","ref","loss","win","extreme","shallow_gain"):
            a,b=stats["arc_"+suffix],stats["csqa_"+suffix]
            stats["regular_"+suffix]=((a[0]+b[0])/2,(a[1]+b[1])/2)
        for k,den in (("loss","ref"),("win","incorrect")):
            a,b=stats["regular_"+k];c,d=stats["regular_ref"]
            if den=="incorrect":c,d=1-c,1-d
            stats["conditional_"+k]=(a/c,b/d)
        v=probe_value(m,ref)
        if v is not None:
            for key,value in zip(("probe_acc","probe_gain","probe_specific"),v):stats[key]=(value,None)
        rates[m]=stats
    return rates


def rho(x,y):
    x=rankdata(np.asarray(x,dtype=float),axis=-1);y=rankdata(np.asarray(y,dtype=float),axis=-1)
    x-=x.mean(-1,keepdims=True);y-=y.mean(-1,keepdims=True)
    den=np.sqrt((x*x).sum(-1)*(y*y).sum(-1))
    return np.divide((x*y).sum(-1),den,out=np.full(den.shape,np.nan),where=den>0)


def main():
    OUT.mkdir(exist_ok=True)
    kinetics_table=kinetics(MODELS)
    scores=performance(MODELS)
    data=[];results=[]
    xs=("early","t05","t01","t10","late","per_layer","native_rate","native_step","t05_median")
    ys=("regular_gain","arc_gain","csqa_gain","regular_extreme","regular_flip","regular_loss","regular_win","conditional_loss","conditional_win","regular_ref","regular_shallow_gain","chain_acc","chain_gain","composition_gain","composition_gap","fact_avg","chain_known","toy_acc","toy_gain","probe_acc","probe_gain","probe_specific")
    for m in MODELS:
        row=dict(model=m,family=FAMILY[MODELS.index(m)],reference=REF[MODELS.index(m)])
        row.update({k:v for k,(v,_) in kinetics_table[m].items()})
        row["known_n"]=scores[m]["known_n"][0]
        for key in ("t01","t05","t10"):row[key+"_passes"]=-row[key]
        row.update({k:scores[m][k][0] if k in scores[m] else None for k in ys});data.append(row)
    dump(OUT/"model_metrics.csv",data)
    for xx in xs:
        for yy in ys:
            ix=np.array([i for i,m in enumerate(MODELS) if yy in scores[m]])
            if len(ix)<3:continue
            models=[MODELS[i] for i in ix]
            x=np.array([kinetics_table[m][xx][0] for m in models])
            y=np.array([scores[m][yy][0] for m in models])
            value=float(rho(x,y))
            perm=np.array(list(permutations(y)))
            p=float(np.mean(np.abs(rho(np.broadcast_to(x,perm.shape),perm))>=abs(value)-1e-12))
            families=FAMILY[ix]
            leftout={f:float(rho(x[families!=f],y[families!=f])) for f in sorted(set(families))}
            mask=np.isin(families,["Ouro","Huginn","Parcae"])
            averages=[(x[families==f].mean(),y[families==f].mean()) for f in sorted(set(families))]
            # The same sampled questions are used across checkpoints; families are fixed.
            bx=np.stack([kinetics_table[m][xx][1] for m in models],axis=1)
            lo=hi=np.nan
            if all(scores[m][yy][1] is not None for m in models):
                by=np.stack([scores[m][yy][1] for m in models],axis=1)
                lo,hi=np.nanquantile(rho(bx,by),[.025,.975])
            adjusted=np.nan
            if yy in ("chain_acc","toy_acc","regular_gain"):
                control="fact_avg" if yy=="chain_acc" else "regular_ref"
                z=rankdata([scores[m][control][0] for m in models])
                z-=z.mean()
                a=rankdata(x);a-=a.mean()
                b=rankdata(y);b-=b.mean()
                a-=z*(z@a)/(z@z);b-=z*(z@b)/(z@z)
                adjusted=np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)) if min(np.linalg.norm(a),np.linalg.norm(b))>1e-9 else np.nan
            results.append(dict(partial_rho=adjusted,speed=xx,outcome=yy,n=len(ix),rho=value,exact_label_p=p,prompt_lo=lo,prompt_hi=hi,base_only=rho(x[mask],y[mask]),family_means=rho(*zip(*averages)),**{"omit_"+f:v for f,v in leftout.items()}))
    primary=[r for r in results if r["speed"] in ("early","t05") and r["outcome"] in ("regular_gain","chain_acc")]
    ceiling=0.0
    for i,r in enumerate(sorted(primary,key=lambda v:v["exact_label_p"])):
        ceiling=max(ceiling,min(1.,(len(primary)-i)*r["exact_label_p"]))
        r["holm_four"]=ceiling
    for r in results:r.setdefault("holm_four",None)
    dump(OUT/"correlations.csv",results)


if __name__=="__main__":main()
