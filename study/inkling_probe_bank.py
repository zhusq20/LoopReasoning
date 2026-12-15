"""Batched extraction on 3,000 fresh paired tables for varloop intermediate probes."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer
from data import ROOT,lookup,DOMAINS
from inkling_batch import PackedPrompt


@torch.inference_mode()
def main(args):
    path=args.model_path or ROOT.parent.parent/"models"/args.model
    dest=ROOT/"results"/args.model/"probe_bank"
    dest.mkdir(exist_ok=True, parents=True)
    tk=AutoTokenizer.from_pretrained(path)
    model=PackedPrompt(path)
    for group in range(args.shard*args.groups,3000,args.shards*args.groups):
        outfile=dest/f"group_{group:04d}.npz"
        if outfile.exists():continue
        rr=[r for g in range(group,min(group+args.groups,3000)) for r in lookup(3,1000+g,True)]
        seqs=[]
        query=[]
        for r in rr:
            question=r["prompt"].removesuffix("\nAnswer:")+"\nReply with the letter only."
            if args.model == "inkling-2-mini-base":
                text=question+"\nAnswer:"
            else:
                text=tk.apply_chat_template([dict(role="user",content=question)],tokenize=False,reasoning_effort="none")+"<|message_model|><|content_text|>"
            enc=tk(text,add_special_tokens=False,return_offsets_mapping=True)
            seqs.append(enc.input_ids)
            stop=text.index(question)+r["query_end"]
            query.append(max(j for j,(_,e) in enumerate(enc.offset_mapping) if 0<e<=stop))
        n=max(map(len,seqs))
        tokens=torch.tensor([z+[tk.eos_token_id]*(n-len(z)) for z in seqs],device="cuda")
        ix=torch.tensor([[j*n+q,j*n+len(z)-1] for j,(q,z) in enumerate(zip(query,seqs))],device="cuda")
        h=model.prefill(tokens)
        begin=model.prelude_blocks*model.config.width
        states=[h[ix,:begin]]  # Both prelude residual components, a separate input-conditioned baseline.
        for d in range(1,11):
            meta=SimpleNamespace(positions=range(tokens.numel()),graph_variant="first" if d==1 else "later")
            h,_=model.recurrent_prepared(h,meta,None)
            if d in (1,2,3,5,10):states.append(h[ix,begin:-1])
        x=torch.stack(states,dim=1).half().cpu().numpy()
        assert np.isfinite(x).all()
        y=np.array([[DOMAINS[j].index(r["chain"][j]) for j in (1,2,3)] for r in rr])
        meta=dict(seeds=[r["seed"] for r in rr],tokens=seqs,query=query,chains=[r["chain"] for r in rr],options=[r["options"] for r in rr])
        with outfile.with_suffix(".tmp").open("wb") as f:
            np.savez(f,states=x,labels=y,metadata=json.dumps(meta))
        outfile.with_suffix(".tmp").replace(outfile)
        if group%(args.groups*args.shards*10)==args.shard*args.groups:print(group,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=["inkling-2-mini-base","tml-d24-varloop-research","inkling-2-mini"],default="tml-d24-varloop-research")
    p.add_argument("--model-path",type=Path)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--groups",type=int,default=8)
    main(p.parse_args())
