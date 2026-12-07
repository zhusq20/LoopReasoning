"""Score a single held-out Ouro-2.6B endpoint and descriptive controls."""
import json
import numpy as np
from scipy.stats import binomtest
from score_base_transfer import outcomes,ARMS
from analyze import interval,dump
from data import ROOT


def main():
    dst=ROOT/"results/ouro-2.6b"
    discovery=[json.loads(l) for l in (dst/"base_map_transfer.jsonl").read_text().splitlines()]
    confirmation=[json.loads(l) for l in (dst/"query_transfer_confirm.jsonl").read_text().splitlines()]
    assert len(confirmation)==len({r["ix"]//2 for r in confirmation})==1000
    assert {r["ix"]//2 for r in discovery}.isdisjoint({r["ix"]//2 for r in confirmation})
    res=[]
    for batch,rows in (("discovery",discovery),("confirmation",confirmation)):
        for scope,(change,sham) in ARMS.items():
            c,p,_=outcomes(rows,4,change);s,q,_=outcomes(rows,4,sham)
            delta=c-s
            wins=int((delta==1).sum());losses=int((delta==-1).sum())
            lo,hi=interval(delta);lp,hp=interval(p-q)
            paired=delta-(outcomes(rows,1,change)[0]-outcomes(rows,1,sham)[0])
            a,b=interval(paired)
            res.append(dict(batch=batch,n=len(c),depth=4,scope=scope,clean_accuracy=outcomes(rows,4,"clean")[2].mean(),
                       changed=c.mean(),sham=s.mean(),wins=wins,losses=losses,delta=delta.mean(),lo=lo,hi=hi,p_exact=binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.,
                       prob_delta=(p-q).mean(),prob_lo=lp,prob_hi=hp,interaction_4_vs_1=paired.mean(),inter_lo=a,inter_hi=b))
    dump(dst/"query_transfer_confirm.csv",res)


if __name__=="__main__":main()
