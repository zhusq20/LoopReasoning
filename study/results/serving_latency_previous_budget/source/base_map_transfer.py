"""Matched first-table edits and first-pass boundary transfers in four frozen base models."""
import argparse
import json
import math
import random
from contextlib import nullcontext
from unittest.mock import patch
import torch
from tokenizers import Tokenizer
from run import ROOT, AutoModelForCausalLM, KVCacheManager
from data import DOMAINS,lookup

ARMS=("clean","change","sham","all_change","all_sham","query_change","query_sham")
REF={"ouro-1.4b":4,"ouro-2.6b":4,"huginn-0125":32,"parcae-770m":8}


def inputs(pair):
    idx=pair["ix"]
    rec=list(lookup(3,1000+idx//2,True))[idx%2]
    lines=rec["prompt"].splitlines()
    pairs=[v.split(" -> ") for v in lines[0].split(", ")]
    a=next(i for i,(k,v) in enumerate(pairs) if k==rec["chain"][0])
    mid=DOMAINS[1][pair["donor_hops"][0]]
    b=next(i for i,(k,v) in enumerate(pairs) if v==mid)
    others=[i for i in range(len(pairs)) if i not in (a,b)]
    texts={"clean":rec["prompt"]}
    for arm,(i,j) in (("change",(a,b)),("sham",others[:2])):
        rows=[v.copy() for v in pairs]
        rows[i][1],rows[j][1]=rows[j][1],rows[i][1]
        text=", ".join(" -> ".join(v) for v in rows)
        texts[arm]="\n".join([text,*lines[1:]])
        z=rec["chain"][0]
        for line in texts[arm].splitlines()[:3]:
            z=dict(x.split(" -> ") for x in line.split(", "))[z]
        assert rec["options"].index(z)==(pair["cf"]["change"] if arm=="change" else pair["gold"])
    return texts


def fresh_pairs():
    rng=random.Random(298513)
    pairs=[]
    for g in range(10000,11000):
        side=rng.randrange(2)
        rec=list(lookup(3,1000+g,True))[side]
        mid=rng.choice([v for v in DOMAINS[1] if v!=rec["chain"][1]])
        entity=mid
        for line in rec["prompt"].splitlines()[1:3]:
            entity=dict(v.split(" -> ") for v in line.split(", "))[entity]
        pairs.append(dict(ix=2*g+side,gold=rec["gold"],cf={"change":rec["options"].index(entity)},donor_hops=[DOMAINS[1].index(mid)]))
    return pairs


@torch.inference_mode()
def main(name,batch_size,relax=0.0,confirm=False,after=8):
    dest=ROOT/"results"/name
    parcae=name=="parcae-770m"
    anchored=parcae or name=="huginn-0125"
    path=ROOT.parent.parent/"models"/name
    if parcae:
        from parcae_prefill import ParcaePrefill
        from pathlib import Path
        path=Path("/tmp/lk_parcae")
        model=ParcaePrefill(path)
    else:model=AutoModelForCausalLM.from_pretrained(path,device="cuda",dtype=torch.bfloat16).eval()
    tokenizer=Tokenizer.from_file(str(path/"tokenizer.json"))
    cfg=model.config
    depths=json.loads((dest/"manifest.json").read_text())["grid"]
    pairs=json.loads((ROOT/"results/tml-d24-varloop-research/probe_bank/patch200.json").read_text())["pairs"]
    out=dest/"base_map_transfer.jsonl"
    if confirm:
        if name!="ouro-2.6b" or relax:raise ValueError("Confirmation uses Ouro-2.6B at 4 passes")
        pairs=fresh_pairs()
        depths=[1,4]
        out=dest/"query_transfer_confirm.jsonl"
    if relax:
        if not parcae:raise ValueError("Retention intervention requires Parcae")
        out=dest/(f"transfer_retention_{relax}.jsonl" if after==8 else f"transfer_after_{after}_retention_{relax}.jsonl")
        adapter=model.m.transformer.adapter
        dt=torch.nn.functional.softplus(adapter.dt_bias)
        learned=torch.exp(-dt*adapter.A_log.exp())
        retained=learned+relax*(1-learned)
        def modified(state,embedding):
            return state*retained+dt*(embedding@adapter.B.T)
    done=set() if not out.exists() else {json.loads(l)["ix"] for l in out.read_text().splitlines()}
    pairs=[p for p in pairs if p["ix"] not in done]
    for start in range(0,len(pairs),batch_size):
        batch=pairs[start:start+batch_size]
        seqs=[];requests=[];positions=[];items=[];lengths=[];letters=[];offset=0
        for p in batch:
            texts=inputs(p); slices={}
            for arm in ARMS:
                word=texts.get(arm,texts["clean"])
                enc=tokenizer.encode(word,add_special_tokens=False)
                bos=[cfg.bos_token_id] if anchored else []
                ids=bos+enc.ids
                if arm=="clean":
                    clean=ids
                    q=len(bos)+next(i for i,(_,e) in enumerate(enc.offsets) if e>word.index("Follow the mappings"))
                elif arm in ("change","sham"):
                    assert len(ids)==len(clean) and ids[q:]==clean[q:]
                seqs.extend(ids);requests.extend([str(len(lengths))]*len(ids))
                positions.extend(range(len(ids)));lengths.append(len(ids))
                slices[arm]=slice(offset,offset+len(ids));offset+=len(ids)
                options=[tokenizer.encode(word+" "+c,add_special_tokens=False).ids for c in "ABCDE"]
                assert all(z[:-1]==enc.ids for z in options)
                letters.append([z[-1] for z in options])
            items.append((slices,q))
        cache=KVCacheManager(cfg.num_hidden_layers,cfg.num_key_value_heads,cfg.head_dim,sum(math.ceil(n/16) for n in lengths)*max(depths),16,max(depths),device="cuda",dtype=torch.bfloat16,backend="triton",recurrent_layers=getattr(model,"recurrent_kv_layers",None))
        for i,n in enumerate(lengths):assert cache.allocate(str(i),n)
        ts=torch.tensor(seqs,device="cuda")
        ends=torch.tensor(lengths,device="cuda").cumsum(0)-1
        letters=torch.tensor(letters,device="cuda")
        meta=lambda d:cache._prepare_batch(requests,[d]*len(seqs),positions)
        first=meta(0)
        torch.cuda.manual_seed(1301)
        h=model.prelude_prepared(ts,first,cache) if anchored else model.prelude(ts)
        width=cfg.n_embd if anchored else h.shape[-1]
        if anchored:
            for slices,q in items:
                for arm in ARMS[1:]:h[slices[arm],:width]=h[slices["clean"],:width].clone()
        records=[dict(ix=p["ix"],gold=p["gold"],cf=p["cf"]["change"],scores={}) for p in batch]
        for d in range(1,max(depths)+1):
            override=patch.object(adapter,"forward",modified) if relax and d>after else nullcontext()
            with override:
                h,_=model.recurrent_prepared(h,first if d==1 else meta(d-1),cache,compute_gate=False)
            if d==1:
                for slices,q in items:
                    for scope in ("all","query"):
                        for src in ("change","sham"):
                            donor=slices[src];recipient=slices[scope+"_"+src]
                            off=q if scope=="query" else 0
                            h[recipient.start+off:recipient.stop,:width]=h[donor.start+off:donor.stop,:width]
            if d in depths:
                logit=(model.coda_prepared(h,first,cache)[ends] if anchored else model.coda(h[ends])).float()
                options=logit.gather(1,letters).reshape(len(batch),len(ARMS),5).tolist()
                for r,v in zip(records,options):r["scores"][d]=dict(zip(ARMS,v))
        with out.open("a") as f:f.writelines(json.dumps(r,allow_nan=False)+"\n" for r in records)
        del cache,h,first
        if start%(batch_size*10)==0:print(start,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=REF);p.add_argument("--batch",type=int,default=3)
    p.add_argument("--relax",choices=[0.,.5,1.],type=float,default=0.)
    p.add_argument("--confirm",action="store_true")
    p.add_argument("--after",type=int,choices=[1,8],default=8)
    a=p.parse_args();main(a.model,a.batch,a.relax,a.confirm,a.after)
