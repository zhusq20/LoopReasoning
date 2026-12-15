"""Long-horizon sensitivity to inference precision under the same initial direction."""
import argparse
import json
import math
from pathlib import Path

import torch
from run import ROOT,AutoModelForCausalLM,KVCacheManager


@torch.inference_mode()
def main(name,weights):
    dest=ROOT/"results"/name
    pard=name.startswith("parcae")
    hug=name.startswith("huginn")
    results=[]
    for dtype in (torch.bfloat16,torch.float32):
        if pard:
            from parcae_prefill import ParcaePrefill
            model=ParcaePrefill(weights,dtype=dtype)
        else:
            model=AutoModelForCausalLM.from_pretrained(weights,device="cuda",dtype=dtype)
        cfg=model.config
        for i in [0,1,128,129,130]:
            ids=json.loads((dest/f"{i}.json").read_text())["tokens"]
            n=len(ids)
            cache=KVCacheManager(cfg.num_hidden_layers,cfg.num_key_value_heads,cfg.head_dim,math.ceil(n/16)*128,16,128,device="cuda",dtype=dtype,backend="triton",recurrent_layers=getattr(model,"recurrent_kv_layers",None))
            assert cache.allocate("p",n)
            def meta(d):return cache._prepare_batch(["p"]*n,[d]*n,list(range(n)))
            ids=torch.tensor(ids,device="cuda")
            torch.cuda.manual_seed(1301)
            h=model.prelude_prepared(ids,meta(0),cache) if pard or hug else model.prelude(ids)
            if pard or hug:
                # Use the model's default initial state drawn in BF16 in both forward precisions.
                saved=dest/f"precision_init_{i}.pt"
                if dtype==torch.bfloat16:torch.save(h[:,:cfg.n_embd].cpu(),saved)
                else:h[:,:cfg.n_embd]=torch.load(saved,weights_only=True).to("cuda",dtype)
            def state(h):return h[:,:cfg.n_embd].float() if pard or hug else h.float()
            old=state(h)
            for d in range(1,129):
                h,_=model.recurrent_prepared(h,meta(d-1),cache,compute_gate=False)
                cur=state(h)
                if d in (2,4,8,16,32,64,128):
                    results.append(dict(id=i,depth=d,dtype=str(dtype),step=float((cur-old).norm()/old.norm())))
                old=cur
            del cache
        del model
    (dest/"precision.json").write_text(json.dumps(results,allow_nan=False))
    if hug or pard:
        for i in [0,1,128,129,130]:(dest/f"precision_init_{i}.pt").unlink()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name");p.add_argument("path",type=Path)
    a=p.parse_args();main(a.name,a.path)
