"""Held-out interchange of the first-hop probe subspace and orthogonal control."""
import argparse
import json
import math
import sys

import numpy as np
import torch
from data import ROOT, DOMAINS
from analyze import interval
sys.path.insert(0,str(ROOT.parent/"vllm-rlt"))
from vllm_rlt.models import AutoModelForCausalLM
from vllm_rlt.core.kv_cache_manager import KVCacheManager


def classifier(x,y):
    mean=x.mean(0)
    z=x-mean
    labels=np.eye(5)[y]
    gram=z@z.T
    gram.flat[::len(gram)+1]+=max(.2*gram.diagonal().mean(),1e-7)
    w=z.T@np.linalg.solve(gram,labels-labels.mean(0))
    return w,labels.mean(0)-mean@w


@torch.inference_mode()
def main(name):
    dest=ROOT/"results"/name
    ds=json.loads((dest/"manifest.json").read_text())["grid"]
    hug=name.startswith("huginn")
    ink=name.startswith("tml")
    native=10 if ink else 32 if hug else 4
    rows=[r for r in map(json.loads,(ROOT/"data/pilot.jsonl").read_text().splitlines()) if r["task"]=="probe"]
    x=np.stack([np.load(dest/f"{r['id']}.npz")["states"] for r in rows]).astype(np.float32)
    y=np.array([DOMAINS[1].index(r["chain"][1]) for r in rows])
    # Choose hop-1 decoder on development groups, leaving >=1 native pass.
    choices=[]
    for t,d in enumerate(ds,1):
        if d>=native or (ink and d>3):continue
        for p in (0,1):
            h=x[:,t,p]
            w,b=classifier(h[:96],y[:96])
            acc=((h[96:128]@w+b).argmax(1)==y[96:128]).mean()
            choices.append((acc,-d,-p,t))
    acc,nd,negp,t=max(choices)
    d,p=-nd,-negp
    w,b=classifier(x[:128,t,p],y[:128])
    u,s,_=np.linalg.svd(w,full_matrices=False)
    u=u[:,s>s[0]*1e-8]
    path=ROOT.parent.parent/"models"/name
    if ink:
        from types import SimpleNamespace
        from inkling_prefill import FullPrompt
        model=FullPrompt(path)
    else:
        model=AutoModelForCausalLM.from_pretrained(path,device="cuda",dtype=torch.bfloat16).eval()
    cfg=model.config
    rng=np.random.default_rng(88)
    details=[]
    for ix in range(128,len(rows)):
        r=rows[ix]
        maps=[dict(a.split(" -> ") for a in l.split(", ")) for l in r["prompt"].splitlines()[:3]]
        candidates=[]
        for k in range(128,len(rows)):
            donor=rows[k]
            if r["group"]==donor["group"] or y[k]==y[ix]:continue
            g=maps[2][maps[1][donor["chain"][1]]]
            if len({g,r["chain"][-1],donor["chain"][-1]})==3:
                candidates.append((k,r["options"].index(g)))
        k,cf=candidates[rng.integers(len(candidates))]
        rec=json.loads((dest/f"{r['id']}.json").read_text())
        ids=rec["tokens"]
        n=len(ids)
        cfg=model.config
        ids=torch.tensor(ids,device="cuda")
        if ink:
            cache=None
            metas=[SimpleNamespace(positions=range(n),graph_variant="first" if dd==0 else "later") for dd in range(native)]
            h=model.prefill(ids)
        else:
            cache=KVCacheManager(cfg.num_hidden_layers,cfg.num_key_value_heads,cfg.head_dim,math.ceil(n/16)*native,16,native,device="cuda",dtype=torch.bfloat16,backend="triton",recurrent_layers=getattr(model,"recurrent_kv_layers",None))
            assert cache.allocate("q",n)
            metas=[cache._prepare_batch(["q"]*n,[dd]*n,list(range(n))) for dd in range(native)]
            torch.cuda.manual_seed(1301)
            h=model.prelude_prepared(ids,metas[0],cache) if hug else model.prelude(ids)
        for dd in range(d):
            h,_=model.recurrent_prepared(h,metas[dd],cache,compute_gate=False)
        loc=rec["query_pos"] if p==0 else n-1
        width=x.shape[-1]
        begin=model.prelude_blocks*cfg.width if ink else 0
        target=slice(begin,begin+width)
        raw=h[loc,target].float().cpu().numpy()
        assert np.allclose(raw,x[ix,t,p],rtol=.001,atol=.001)
        delta=u@(u.T@(x[k,t,p]-raw))
        noise=rng.normal(size=width)
        noise-=u@(u.T@noise)
        noise*=np.linalg.norm(delta)/np.linalg.norm(noise)
        arms={}
        for arm,shift in (("identity",delta*0),("interchange",delta),("orthogonal",noise)):
            edited=h.clone()
            edited[loc,target]=torch.as_tensor(raw+shift,device=h.device,dtype=h.dtype)
            probe=int((edited[loc,target].float().cpu().numpy()@w+b).argmax())
            obs=[]
            for depth in range(d,native+1):
                if depth>d:
                    edited,_=model.recurrent_prepared(edited,metas[depth-1],cache,compute_gate=False)
                if ink:
                    state=model.coda_hidden_prepared(edited,metas[0],cache)
                    logits=model.lm.logit_softcap(model.lm.lm_head(state[-1:]).float())[0]
                else:
                    logits=model.coda_prepared(edited,metas[0],cache)[-1] if hug else model.coda(edited[-1:])[0]
                opt=logits[rec["letter_ids"]].float()
                if depth in ds and arm=="identity":
                    assert np.array_equal(opt.cpu().numpy(),rec["scores"][str(depth)]["option_logits"])
                obs.append(opt.tolist())
            arms[arm]=dict(probe=probe,logits=obs)
        details.append(dict(id=r["id"],group=r["group"],donor=rows[k]["id"],gold=r["gold"],donor_final=r["options"].index(rows[k]["chain"][-1]),cf=cf,hop=y[ix].item(),donor_hop=y[k].item(),arms=arms))
    result=dict(depth=d,position=("query_end","answer_prefix")[p],dev_acc=acc,rank=u.shape[1],native=native,rows=details)
    (dest/"intervention.json").write_text(json.dumps(result))
    for arm in arms:
        hit=[z["arms"][arm]["probe"]==z["donor_hop"] for z in details]
        win=[np.argmax(z["arms"][arm]["logits"][-1])==z["cf"] for z in details]
        print(arm,"donor probe",np.mean(hit),"recomposition",np.mean(win))
    diff=np.array([int(np.argmax(z["arms"]["interchange"]["logits"][-1])==z["cf"])-int(np.argmax(z["arms"]["orthogonal"]["logits"][-1])==z["cf"]) for z in details])
    print("paired specificity",diff.mean(),interval(diff.reshape(-1,2).mean(1)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    main(p.parse_args().model)
