"""Batched full-prefix RLT behavior evaluation on fictional 1--10 hop lookup."""
import argparse
import json
import math

import torch
from tokenizers import Tokenizer
from run import ROOT, AutoModelForCausalLM, KVCacheManager


@torch.inference_mode()
def main(name, batch_size, dataset, weights):
    dest=ROOT/"results"/name
    path=weights or ROOT.parent.parent/"models"/name
    tk=Tokenizer.from_file(str(path/"tokenizer.json"))
    parcae=name.startswith("parcae")
    if parcae:
        from parcae_prefill import ParcaePrefill
        model=ParcaePrefill(path)
    else:model=AutoModelForCausalLM.from_pretrained(path,device="cuda",dtype=torch.bfloat16).eval()
    cfg=model.config
    hug=name.startswith("huginn")
    grid=[1,2,4,8,16,32,64] if hug else [1,2,3,4,6,8,12,16]
    if parcae:grid=[1,2,4,8,16,32,64]
    result=dest/(("fictional" if dataset=="fictional1000" else dataset)+".jsonl")
    finished=set()
    if result.exists():
        finished={json.loads(l)["id"] for l in result.read_text().splitlines()}
    tasks=[r for r in map(json.loads,(ROOT/"data"/(dataset+".jsonl")).read_text().splitlines()) if r["id"] not in finished]
    tasks.sort(key=lambda r:r["k"])
    for start in range(0,len(tasks),batch_size):
        rows=tasks[start:start+batch_size]
        token_lists=[]; candidate_lists=[]
        for r in rows:
            ts=tk.encode(r["prompt"],add_special_tokens=False).ids
            ext=[tk.encode(r["prompt"]+" "+s,add_special_tokens=False).ids for s in "ABCDE"]
            assert all(t[:-1]==ts for t in ext)
            candidate_lists.append([t[-1] for t in ext])
            token_lists.append(([cfg.bos_token_id] if hug or parcae else [])+ts)
        lens=list(map(len,token_lists))
        n=sum(lens)
        cache=KVCacheManager(cfg.num_hidden_layers,cfg.num_key_value_heads,cfg.head_dim,sum(math.ceil(l/16) for l in lens)*max(grid),16,max(grid),device="cuda",dtype=torch.bfloat16,backend="triton",recurrent_layers=getattr(model,"recurrent_kv_layers",None))
        names=[str(r["id"]) for r in rows]
        for key,l in zip(names,lens):
            assert cache.allocate(key,l)
        req=[key for key,l in zip(names,lens) for _ in range(l)]
        pos=[j for l in lens for j in range(l)]
        def meta(i):return cache._prepare_batch(req,[i]*n,pos)
        pre=meta(0)
        ts=torch.tensor(sum(token_lists,[]),device="cuda")
        if parcae:
            torch.cuda.manual_seed(1301)
            h=model.prelude_prepared(ts,pre,cache)
        elif hug:
            generators=[torch.Generator(device="cuda").manual_seed(1301) for r in rows]
            h=model.prelude_prepared(ts,pre,cache,generators=[g for g,l in zip(generators,lens) for _ in range(l)])
        else:
            h=model.prelude(ts)
        end=torch.tensor(lens,device="cuda").cumsum(0)-1
        candidates=torch.tensor(candidate_lists,device="cuda")
        results=[dict(id=r["id"],tokens=ids,letters=cs,scores={}) for r,ids,cs in zip(rows,token_lists,candidate_lists)]
        for d in range(1,max(grid)+1):
            h,_=model.recurrent_prepared(h,pre if d==1 else meta(d-1),cache,compute_gate=False)
            if d not in grid:continue
            logits=(model.coda_prepared(h,pre,cache)[end] if hug or parcae else model.coda(h[end])).float()
            opts=logits.gather(1,candidates).tolist()
            top=logits.argmax(-1).tolist()
            norm=logits.logsumexp(-1).tolist()
            for r,res,opt,t,v in zip(rows,results,opts,top,norm):
                res["scores"][d]=dict(option_logits=opt,top_text=tk.decode([t]),gold_logp=opt[r["gold"]]-v)
        with result.open("a") as f:
            f.writelines(json.dumps(v,allow_nan=False)+"\n" for v in results)
        del h,cache,pre
        if start%(batch_size*16)==0:print(start,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--dataset",choices=["fictional1000","csqa","csqa5","natural_chains","natural_khop"],default="fictional1000")
    from pathlib import Path
    p.add_argument("--weights",type=Path)
    a=p.parse_args()
    main(a.model,a.batch,a.dataset,a.weights)
