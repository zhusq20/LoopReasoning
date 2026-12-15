"""Relate activation motion, intermediate accessibility and answer gain on identical held-out items."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata
import torch
from analyze import dump
from bank_readout import DEST,D,fit_predict


def main():
    pairs=json.loads((DEST/"patch200.json").read_text())["pairs"]
    idx=np.array([r["ix"] for r in pairs])
    def read(f):
        with np.load(f) as z:return z["states"][:,:,1],z["labels"]
    with ThreadPoolExecutor(8) as pool:blocks=list(pool.map(read,sorted(DEST.glob("group_*.npz"))))
    raw=torch.from_numpy(np.concatenate([a for a,b in blocks])).cuda().float()
    labels=np.concatenate([b for a,b in blocks])
    yy=torch.from_numpy(np.eye(5,dtype=np.float32)[labels[:4000]].reshape(4000,15)).cuda()
    score=fit_predict(raw[:4000,1:].reshape(-1,raw.shape[-1]),yy.repeat_interleave(5,0),raw[idx].reshape(-1,raw.shape[-1])).reshape(200,len(D),3,5).cpu().numpy()
    margin=np.zeros((200,len(D),3))
    for j in range(3):
        s=score[:,:,j].copy()
        a=s[np.arange(200),:,labels[idx,j]].copy()
        s[np.arange(200),:,labels[idx,j]]=-np.inf
        margin[:,:,j]=a-s.max(-1)
    rng=np.random.default_rng(588);boots=rng.integers(0,200,(2000,200));rows=[]
    def rho(a,b):
        x=rankdata(a,axis=-1);y=rankdata(b,axis=-1)
        x-=x.mean(-1,keepdims=True);y-=y.mean(-1,keepdims=True)
        return (x*y).sum(-1)/np.sqrt((x*x).sum(-1)*(y*y).sum(-1))
    def answer(d):
        s=np.array([r["arms"]["identity"][str(d)]["option_logits"] for r in pairs])
        return s[np.arange(200),[r["gold"] for r in pairs]]-logsumexp(s,axis=1)
    for start,end in ((1,5),(5,10)):
        a,b=D.index(start),D.index(end)
        movement=((raw[idx,b]-raw[idx,a]).norm(dim=-1)/raw[idx,a].norm(dim=-1)).cpu().numpy()
        gain=answer(end)-answer(start)
        variables={"motion":movement,"hop2_margin":margin[:,b,1]-margin[:,a,1],"hop3_margin":margin[:,b,2]-margin[:,a,2],"answer_logp":gain}
        for v,w in (("motion","answer_logp"),("hop2_margin","answer_logp"),("hop3_margin","answer_logp"),("motion","hop2_margin")):
            x,y=variables[v],variables[w]
            lo,hi=np.quantile(rho(x[boots],y[boots]),[.025,.975])
            rows.append(dict(start=start,end=end,n=200,x=v,y=w,rho=rho(x,y),lo=lo,hi=hi))
    dump(DEST/"coupled.csv",rows)


if __name__=="__main__":main()
