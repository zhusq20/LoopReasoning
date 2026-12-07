"""Generate a compact table for each completed pilot, with raw controls retained."""
import csv
import json
import statistics
from pathlib import Path

import numpy as np
from analyze import interval
from data import ROOT


def summary(dest):
    with (dest/"behavior.csv").open() as f:
        b=list(csv.DictReader(f))
    with (dest/"probes.csv").open() as f:
        p=list(csv.DictReader(f))
    depths=[int(r["depth"]) for r in b if r["task"]=="arc"]
    native=5 if "tml" in dest.name else 32 if "huginn" in dest.name else 4
    out={"depths":depths,"task":{}}
    for task in ("arc","lookup"):
        rr=[r for r in b if r["task"]==task]
        out["task"][task]={"accuracy":[round(float(r["mc"]),4) for r in rr],"deep_delta":[round(float(rr[-1][s]),4) for s in ("native_delta","lo","hi")],"wins_losses":[int(rr[-1][s]) for s in ("improved","regressed")],"unrestricted":[round(float(r["first_token"]),4) for r in rr]}
    out["probe"]={f"{pos}_{hop}":[round(float(r["shared"]),3) for r in p if r["position"]==pos and int(r["hop"])==hop] for pos in ("answer_prefix","query_end") for hop in (1,2,3)}
    stress=[]
    for f in dest.glob("stress_*.json"):
        rr=json.loads(f.read_text())["metrics"]
        stress.append(rr)
    if stress:
        out["stress"]={d:{"median":statistics.median(rr[d-1]["step"] for rr in stress),"count":len(stress),"converged_last_three":{threshold:sum(all(r["step"]<threshold for r in rr[d-3:d]) for rr in stress) for threshold in (.01,.05,.1)}} for d in (16,64,128)}
    iv=dest/"intervention.json"
    if iv.exists():
        z=json.loads(iv.read_text())
        allr=z["rows"]
        out["patch"]=dict(depth=z["depth"],pos=z["position"],dev_acc=z["dev_acc"])
        wins={}
        for arm in ("identity","interchange","orthogonal"):
            wins[arm]=np.array([np.argmax(r["arms"][arm]["logits"][-1])==r["cf"] for r in allr],dtype=float)
            out["patch"][arm]=dict(cf=wins[arm].mean(),donor_decoded=np.mean([r["arms"][arm]["probe"]==r["donor_hop"] for r in allr]),original=np.mean([np.argmax(r["arms"][arm]["logits"][-1])==r["gold"] for r in allr]))
        diff=wins["interchange"]-wins["orthogonal"]
        out["patch"]["specificity"]=[diff.mean(),*interval(diff.reshape(-1,2).mean(1))]
    (dest/"summary.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    for dest in (ROOT/"results").iterdir():
        if (dest/"probes.csv").is_file():
            summary(dest)
