"""128-pass stress test, fixed-prefix gold/JS and independent numerical oracle."""
import argparse
import json
import math
import sys
import torch
from data import ROOT
sys.path.insert(0,str(ROOT.parent/"vllm-rlt"))
from vllm_rlt.models import AutoModelForCausalLM
from vllm_rlt.core.kv_cache_manager import KVCacheManager
from tests.reference import dense_reference
from tests.reference.huginn import dense_huginn_reference
from tokenizers import Tokenizer


@torch.inference_mode()
def main(name,path=None):
    path=path or ROOT.parent.parent/"models"/name
    dest=ROOT/"results"/name
    pard=name.startswith("parcae")
    if pard:
        from parcae_prefill import ParcaePrefill
        model=ParcaePrefill(path)
    else:model=AutoModelForCausalLM.from_pretrained(path,device="cuda",dtype=torch.bfloat16).eval()
    tk=Tokenizer.from_file(str(path/"tokenizer.json"))
    hug=name.startswith("huginn")
    cfg=model.config
    anchored=hug or pard
    native=8 if pard else 32 if hug else 4
    def execute(ids,loops,gold=None):
        n=len(ids)
        cache=KVCacheManager(cfg.num_hidden_layers,cfg.num_key_value_heads,cfg.head_dim,math.ceil(n/16)*loops,16,loops,device="cuda",dtype=torch.bfloat16,backend="triton",recurrent_layers=getattr(model,"recurrent_kv_layers",None))
        assert cache.allocate("p",n)
        def meta(d):
            return cache._prepare_batch(["p"]*n,[d]*n,list(range(n)))
        pre=meta(0)
        tokens=torch.tensor(ids,device="cuda")
        torch.cuda.manual_seed(1301)
        h=model.prelude_prepared(tokens,pre,cache) if anchored else model.prelude(tokens)
        def mutable(h):return h[:,:cfg.n_embd] if anchored else h
        prev=mutable(h).float()
        if gold is None:
            if pard:
                torch.cuda.manual_seed(1301)
                oracle=model.m(tokens[None],num_steps_pair=torch.tensor([native,0]),return_logits=True)["logits"][0]
            elif hug:
                _,oracle=dense_huginn_reference(model,tokens,prev.to(h.dtype))
            else:
                oracle=dense_reference(model,tokens,loops)[-1][-1]
        hist=[]; metrics=[]
        oldlog=None
        for d in range(1,loops+1):
            h,_=model.recurrent_prepared(h,meta(d-1),cache,compute_gate=False)
            cur=mutable(h).float()
            logits=(model.coda_prepared(h,pre,cache)[-1] if anchored else model.coda(h[-1:])[0]).float()
            if gold is not None:
                lp=logits.log_softmax(-1)
                js=None
                if oldlog is not None:
                    mix=torch.logaddexp(lp,oldlog)-math.log(2)
                    js=float(.5*((lp.exp()*(lp-mix)).sum()+(oldlog.exp()*(oldlog-mix)).sum()))
                metrics.append(dict(depth=d,step=float((cur-prev).norm()/prev.norm()),norm=float(cur.norm()),last_step=float((cur[-1]-prev[-1]).norm()/prev[-1].norm()),gold_logp=float(lp[gold]),js=js))
                hist.append(cur[-1].clone())
                oldlog=lp
            prev=cur
        if gold is None:
            ref=oracle[-1].float()
            return dict(max_diff=float((logits-ref).abs().max()),rms_diff=float((logits-ref).square().mean().sqrt()),relative_l2=float((logits-ref).norm()/ref.norm()),cos=float(torch.nn.functional.cosine_similarity(logits[None],ref[None])),rlt_top=int(logits.argmax()),reference_top=int(ref.argmax()))
        H=torch.stack(hist)
        return dict(metrics=metrics,distances_last=(torch.cdist(H,H)/H.norm(dim=-1)[:,None]).cpu().tolist())
    ids=([cfg.bos_token_id] if anchored else [])+tk.encode("The capital of France is",add_special_tokens=False).ids
    (dest/"oracle.json").write_text(json.dumps(execute(ids,native),indent=2))
    allrows=[json.loads(l) for l in (ROOT/"data/pilot.jsonl").read_text().splitlines()]
    for i in [0,1,2,3,128,129,130,131,132,133,134,135,136,137]:
        r=allrows[i]
        ids=([cfg.bos_token_id] if anchored else [])+tk.encode(r["prompt"],add_special_tokens=False).ids
        gold=tk.encode(r["prompt"]+" "+chr(65+r["gold"]),add_special_tokens=False).ids[-1]
        (dest/f"stress_{i}.json").write_text(json.dumps(execute(ids,128,gold),allow_nan=False))
        print(i,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    from pathlib import Path
    p.add_argument("--weights",type=Path)
    a=p.parse_args();main(a.model,a.weights)
