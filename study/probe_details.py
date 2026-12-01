"""Held-out paired effects and ranks for a fixed-depth shared readout."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from analyze import dump,interval
from bank_readout import DEST,D,fit_predict


def read(p):
    with np.load(p) as z:return z["states"],z["labels"]


def main():
    with ThreadPoolExecutor(8) as pool: bank=list(pool.map(read,sorted(DEST.glob("group_*.npz"))))
    y=np.concatenate([v[1] for v in bank])
    z=np.concatenate([v[0] for v in bank])
    one=torch.from_numpy(np.eye(5,dtype="float32")[y[:4000]].reshape(4000,15)).cuda()
    rows=[]
    for p,pos in enumerate(("query_end","answer_prefix")):
        x=torch.tensor(z[:,1:,p],device="cuda").float()
        s=fit_predict(x[:4000].reshape(-1,x.shape[-1]),one.repeat_interleave(5,dim=0),x[5000:].reshape(-1,x.shape[-1])).reshape(1000,5,3,5).cpu().numpy()
        for j in range(3):
            gold=y[5000:,j]
            ok=s[:,:,j].argmax(-1)==gold[:,None]
            for t,d in enumerate(D[1:]):
                scores=s[:,t,j].copy()
                a=scores[np.arange(len(gold)),gold]
                scores[np.arange(len(gold)),gold]=-np.inf
                rank=1+(scores>a[:,None]).sum(-1)
                diff=ok[:,t].astype(float)-ok[:,0]
                lo,hi=interval(diff.reshape(500,2).mean(1))
                rows.append(dict(position=pos,hop=j+1,depth=d,n=len(ok),acc=ok[:,t].mean(),diff_1=diff.mean(),lo=lo,hi=hi,mean_rank=rank.mean(),margin=(a-scores.max(1)).mean()))
    dump(DEST/"progress_effects.csv",rows)


if __name__=="__main__":main()
