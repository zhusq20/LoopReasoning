"""Ouro LAST_EXITED KV, 4/16 context passes crossed with 4/16 final-token passes."""
import json
import math
import torch
from run import ROOT, AutoModelForCausalLM, KVCacheManager


@torch.inference_mode()
def main():
    name="ouro-1.4b"
    dest=ROOT/"results"/name
    model=AutoModelForCausalLM.from_pretrained(ROOT.parent.parent/"models"/name,device="cuda",dtype=torch.bfloat16)
    cfg=model.config
    rows=[]
    for i in list(range(64))+list(range(128,188)):
        o=json.loads((dest/f"{i}.json").read_text())
        ids=torch.tensor(o["tokens"],device="cuda")
        n=len(ids)
        for context_depth in (4,16):
            cache=KVCacheManager(cfg.num_hidden_layers,cfg.num_key_value_heads,cfg.head_dim,math.ceil(n/16)*16,16,16,device="cuda",dtype=torch.bfloat16,backend="triton")
            assert cache.allocate("q",n)
            h=model.prelude(ids[:-1])
            for d in range(context_depth):
                h,_=model.recurrent(h,["q"]*(n-1),[d]*(n-1),list(range(n-1)),cache,compute_gate=False)
            if context_depth<16:
                for t in range(n-1):
                    cache.finalize_token("q",t,context_depth-1)
            h=model.prelude(ids[-1:])
            for d in range(1,17):
                h,_=model.recurrent(h,["q"],[d-1],[n-1],cache,compute_gate=False)
                if d in (4,16):
                    opt=model.coda(h)[0,o["letter_ids"]].float().tolist()
                    rows.append(dict(id=i,context=context_depth,query=d,logits=opt,
                                     whole_prefill=o["scores"][str(d)]["option_logits"]))
    (dest/"localize.json").write_text(json.dumps(rows))


if __name__=="__main__":main()
