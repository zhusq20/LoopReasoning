"""Probe the same 3,000 three-hop tables used for Inkling with four base checkpoints."""
import argparse
import json
import math
import os
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from run import ROOT,AutoModelForCausalLM,KVCacheManager
from data import lookup,DOMAINS
from bank_readout import fit_predict,summarize
from analyze import dump,interval


DEPTHS={"ouro-1.4b":[1,2,3,4],"ouro-2.6b":[1,2,3,4],"parcae-770m":[1,2,4,8],"huginn-0125":[1,4,8,16,32]}


@torch.inference_mode()
def main(name,batch,part,parts,reverse=False):
    dest=ROOT/"results"/name/"large_probe"
    dest.mkdir(exist_ok=True)
    path=ROOT.parent.parent/"models"/name
    parcae=name.startswith("parcae")
    hug=name.startswith("huginn")
    if parcae:
        from parcae_prefill import ParcaePrefill
        path=Path("/tmp/lk_parcae")
        model=ParcaePrefill(path)
    else:model=AutoModelForCausalLM.from_pretrained(path,device="cuda",dtype=torch.bfloat16).eval()
    cfg=model.config
    tokenizer=Tokenizer.from_file(str(path/"tokenizer.json"))
    ds=DEPTHS[name]
    groups=range(part*batch,3000,batch*parts)
    for g in (reversed(groups) if reverse else groups):
        file=dest/f"groups_{g:04d}.npz"
        if file.exists():continue
        rows=[r for j in range(g,min(3000,g+batch)) for r in lookup(3,1000+j,True)]
        seqs=[];lens=[];sites=[];letters=[]
        for r in rows:
            e=tokenizer.encode(r["prompt"],add_special_tokens=False)
            seq=([cfg.bos_token_id] if parcae or hug else [])+e.ids
            query=max(i for i,(_,end) in enumerate(e.offsets) if end<=r["query_end"])
            sites.append([len(seqs)+len(seq)-len(e.ids)+query,len(seqs)+len(seq)-1])
            ext=[tokenizer.encode(r["prompt"]+" "+c,add_special_tokens=False).ids for c in "ABCDE"]
            assert all(a[:-1]==e.ids for a in ext)
            letters.append([a[-1] for a in ext]);seqs.extend(seq);lens.append(len(seq))
        cache=KVCacheManager(cfg.num_hidden_layers,cfg.num_key_value_heads,cfg.head_dim,sum(math.ceil(n/16) for n in lens)*max(ds),16,max(ds),device="cuda",dtype=torch.bfloat16,backend="triton",recurrent_layers=getattr(model,"recurrent_kv_layers",None))
        for i,n in enumerate(lens):assert cache.allocate(str(i),n)
        req=[str(i) for i,n in enumerate(lens) for _ in range(n)];pos=[j for n in lens for j in range(n)]
        meta=lambda d:cache._prepare_batch(req,[d]*len(pos),pos)
        ts=torch.tensor(seqs,device="cuda");first=meta(0);ix=torch.tensor(sites,device="cuda")
        torch.cuda.manual_seed(1301)
        if hug:
            generators=[torch.Generator(device="cuda").manual_seed(1301) for _ in lens]
            h=model.prelude_prepared(ts,first,cache,generators=[g for g,n in zip(generators,lens) for _ in range(n)])
        elif parcae:h=model.prelude_prepared(ts,first,cache)
        else:h=model.prelude(ts)
        width=cfg.n_embd if parcae or hug else h.shape[-1]
        x=[];scores=[]
        letters=torch.tensor(letters,device="cuda")
        for d in range(1,max(ds)+1):
            h,_=model.recurrent_prepared(h,first if d==1 else meta(d-1),cache,compute_gate=False)
            if d in ds:
                x.append(h[ix,:width].half())
                z=model.coda_prepared(h,first,cache)[ix[:,1]] if hug or parcae else model.coda(h[ix[:,1]])
                scores.append(z.gather(1,letters).float())
        y=np.array([[DOMAINS[j].index(r["chain"][j]) for j in (1,2,3)] for r in rows])
        temp=file.with_suffix(f".{os.getpid()}.tmp")
        with temp.open("wb") as f:
            np.savez(f,x=torch.stack(x,dim=1).cpu().numpy(),y=y,gold=[r["gold"] for r in rows],scores=torch.stack(scores,dim=1).cpu().numpy())
        temp.replace(file)
        del h,cache,first
        if g%(batch*parts*20)==part*batch:print(g,flush=True)


def score(name):
    dest=ROOT/"results"/name/"large_probe"
    ds=DEPTHS[name]
    blocks=[]
    count=0
    for f in sorted(dest.glob("groups_*.npz")):
        assert int(f.stem.split("_")[1])==count//2
        with np.load(f) as z:
            blocks.append(tuple(z[k] for k in ("x","y","gold","scores")))
        count+=len(blocks[-1][1])
    assert count==6000
    x,y,gold,native=(np.concatenate(a) for a in zip(*blocks))
    del blocks
    assert np.isfinite(x).all()
    one=torch.from_numpy(np.eye(5,dtype="float32")[y[:4000]].reshape(4000,15)).cuda()
    perm=np.random.default_rng(702).permutation(2000)
    null=one.reshape(2000,2,15)[perm].reshape(4000,15)
    bs=np.random.default_rng(187).integers(500,size=(2000,500))
    out=[]
    for p,pos in enumerate(("query_end","answer_prefix")):
        z=torch.tensor(x[:,:,p],device="cuda").float()
        tr=z[:4000].reshape(-1,z.shape[-1]);te=z[5000:].reshape(-1,z.shape[-1])
        for method,labels in (("shared",one),("permuted",null),("depth_specific",one)):
            if method=="depth_specific":
                logits=torch.stack([fit_predict(z[:4000,t],one,z[5000:,t]) for t in range(len(ds))],dim=1)
            else:
                logits=fit_predict(tr,labels.repeat_interleave(len(ds),dim=0),te)
            pred=logits.reshape(1000,len(ds),3,5).cpu().numpy()
            for j in range(3):
                target=y[5000:,j]
                at1=pred[:,0,j].argmax(1)==target
                for t,d in enumerate(ds):
                    diff=(pred[:,t,j].argmax(1)==target).astype(float)-at1
                    lo,hi=interval(diff.reshape(-1,2).mean(1))
                    row=summarize(pred[:,t,j],target,bs)
                    out.append(dict(location=pos,train=method,hop=j+1,depth=d,**row,delta_from_1=diff.mean(),delta_lo=lo,delta_hi=hi,native_acc=(native[5000:,t].argmax(1)==gold[5000:]).mean()))
    dump(dest/"readouts.csv",out)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=DEPTHS);p.add_argument("--batch",type=int,default=12)
    p.add_argument("--part",type=int,default=0);p.add_argument("--parts",type=int,default=1);p.add_argument("--score",action="store_true")
    p.add_argument("--reverse",action="store_true")
    a=p.parse_args()
    if a.score:score(a.model)
    else:main(a.model,a.batch,a.part,a.parts,a.reverse)
