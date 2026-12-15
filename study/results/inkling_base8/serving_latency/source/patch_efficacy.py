"""Independently verify the targeted first-hop intervention at its insertion site."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from bank_readout import DEST,D,fit_predict
from bank_patch import train
from analyze import interval,dump


def main():
    obj=json.loads((DEST/"patch200.json").read_text());pairs=obj["pairs"]
    t=D.index(obj["depth"]);p=int(obj["position"]=="answer_prefix")
    def read(file):
        with np.load(file) as a:return a["states"][:,t,p],a["labels"][:,0]
    with ThreadPoolExecutor(8) as pool:bank=list(pool.map(read,sorted(DEST.glob("group_*.npz"))))
    x=torch.tensor(np.concatenate([a for a,b in bank]),device="cuda").float()
    y=np.concatenate([b for a,b in bank])
    yy=torch.from_numpy(np.eye(5,dtype="float32")[y]).cuda()
    w,mu,bias=train(x[:4000],yy[:4000]);u,s,_=torch.linalg.svd(w,full_matrices=False);u=u[:,s>s[0]*1e-5]
    ix=np.array([r["ix"] for r in pairs]);donor=np.array([r["picks"]["change"] for r in pairs])
    tr=np.setdiff1d(np.arange(2500,3000),ix//2)
    tr=np.column_stack((tr*2,tr*2+1)).ravel()
    src=x[ix];delta=((x[donor]-src)@u)@u.T;patched=(src+delta).bfloat16().float()
    pred=fit_predict(x[tr],yy[tr],torch.cat([src,patched])).argmax(-1).cpu().numpy().reshape(2,-1)
    eff=(pred[0]==y[ix])&(pred[1]==y[donor])
    check=dict(training_groups=len(tr)//2,recipient_groups=len(ix),rank=u.shape[1],clean_acc=float((pred[0]==y[ix]).mean()),patched_donor=float((pred[1]==y[donor]).mean()),switched_from_original_to_donor=float(eff.mean()),median_relative_patch=float((delta.norm(dim=1)/src.norm(dim=1)).median()))
    (DEST/"independent_efficacy.json").write_text(json.dumps(check))
    rows=[]
    for d in pairs[0]["arms"]["change"]:
        def hits(arm):return np.array([np.argmax(r["arms"][arm][d]["option_logits"])==r["cf"]["change"] for r in pairs])
        change=hits("change");orth=hits("orthogonal")
        diff=(change.astype(float)-orth)[eff]
        lo,hi=interval(diff)
        rows.append(dict(depth=d,switched=int(eff.sum()),cf_given_switch=change[eff].mean(),specificity_given_switch=diff.mean(),lo=lo,hi=hi))
    dump(DEST/"conditional_patch.csv",rows)


if __name__=="__main__":main()
