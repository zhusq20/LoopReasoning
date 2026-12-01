"""Known-components and matched-subject controls for original MQuAKE chains."""
import argparse
import json
import numpy as np
from data import ROOT
from analyze import dump


def main(name):
    dst=ROOT/"results"/name
    records=[json.loads(l) for l in (ROOT/"data/natural_chains.jsonl").read_text().splitlines()]
    outs={r["id"]:r for r in map(json.loads,(dst/"natural_chains.jsonl").read_text().splitlines())}
    assert len(outs)==len(records)==1024
    ds=list(map(int,outs[0]["scores"]))
    ref=5 if name.startswith("tml") else 32 if name.startswith("huginn") else 8 if name.startswith("parcae") else 4
    c=np.array([[np.argmax(outs[r["id"]]["scores"][str(d)]["option_logits"])==r["gold"] for d in ds] for r in records]).reshape(128,2,4,len(ds))
    known=c[:,:,0,ds.index(ref)]&c[:,:,1,ds.index(ref)]
    boot=np.random.default_rng(19480).integers(0,128,(2500,128))
    rows=[]
    for label,mask in (("all",np.ones_like(known)),("both_known_at_reference",known)):
        for j,d in enumerate(ds):
            delta=c[:,:,:,j].astype(float)-c[:,:,:,ds.index(ref)]
            sl=mask[boot].sum(axis=(1,2))
            def summarize(v):
                total=(v*mask).sum(1)[boot].sum(1)
                return [float(v[mask].mean()),*np.quantile(total[sl>0]/sl[sl>0],[.025,.975])]
            a=summarize(delta[:,:,2]);interaction=summarize(delta[:,:,2]-delta[:,:,3])
            rows.append(dict(subset=label,depth=d,n=int(mask.sum()),groups=int(mask.any(1).sum()),
                             fact1=c[:,:,0,j][mask].mean(),fact2=c[:,:,1,j][mask].mean(),composed=c[:,:,2,j][mask].mean(),bridge_given=c[:,:,3,j][mask].mean(),
                             delta=a[0],lo=a[1],hi=a[2],composition_specific=interaction[0],specific_lo=interaction[1],specific_hi=interaction[2],
                             both_subjects_correct=c[:,:,2,j][mask.all(1)].all(1).mean() if mask.all(1).any() else None))
    dump(dst/"natural_chains.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model");main(p.parse_args().model)
