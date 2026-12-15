"""Within-checkpoint dose response for Parcae's learned carry attenuation."""
import argparse
import json
import math
from unittest.mock import patch
import torch
from run import ROOT, KVCacheManager
from parcae_prefill import ParcaePrefill


@torch.inference_mode()
def main(path):
    dest=ROOT/"results/parcae-770m"
    model=ParcaePrefill(path)
    a=model.m.transformer.adapter
    dt=torch.nn.functional.softplus(a.dt_bias)
    decay=torch.exp(-dt*a.A_log.exp())
    results=[]
    for i in list(range(16))+list(range(128,148)):
        rec=json.loads((dest/f"{i}.json").read_text())
        ids=torch.tensor(rec["tokens"],device="cuda")
        n=len(ids)
        cache=KVCacheManager(18,10,128,math.ceil(n/16)*64,16,64,device="cuda",dtype=torch.bfloat16,backend="triton",recurrent_layers=model.recurrent_kv_layers)
        assert cache.allocate("q",n)
        metas=[cache._prepare_batch(["q"]*n,[d]*n,list(range(n))) for d in range(64)]
        torch.cuda.manual_seed(1301)
        h=model.prelude_prepared(ids,metas[0],cache)
        for d in range(8):h,_=model.recurrent_prepared(h,metas[d],cache)
        ref=h[:,:1280].float()
        eps=torch.randn_like(ref)
        eps*=.01*ref.norm()/eps.norm()
        for alpha in (0,.5,1):
            retained=decay+alpha*(1-decay)
            def adapter(s,e):return s*retained+dt*(e@a.B.T)
            observations={}
            clean_hist={}
            for perturbed in (False,True):
                state=h.clone()
                if perturbed:state[:,:1280]=(ref+eps).to(state.dtype)
                old=state[:,:1280].float()
                with patch.object(a,"forward",adapter):
                    for d in range(9,65):
                        state,_=model.recurrent_prepared(state,metas[d-1],cache)
                        cur=state[:,:1280].float()
                        if d in (9,12,16,32,64):
                            if not perturbed:
                                clean_hist[d]=cur.clone()
                                out=model.coda_prepared(state,metas[0],cache)[-1,rec["letter_ids"]].tolist()
                                observations[d]=dict(step=float((cur-old).norm()/old.norm()),anchored_step=float((cur-old).norm()/ref.norm()),norm_ratio=float(cur.norm()/ref.norm()),option_logits=out)
                            else:
                                observations[d]["perturbation_gain"]=float((cur-clean_hist[d]).norm()/eps.norm())
                        old=cur
                if alpha==0 and not perturbed:
                    for d in (16,32,64):
                        assert observations[d]["option_logits"]==rec["scores"][str(d)]["option_logits"]
            results.append(dict(id=i,alpha=alpha,observations=observations))
    (dest/"decay.json").write_text(json.dumps(dict(quantiles=decay.float().quantile(torch.tensor([0,.25,.5,.75,1],device="cuda")).tolist(),results=results),allow_nan=False))


if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    main(p.parse_args().path)
