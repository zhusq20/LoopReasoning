"""Recipient-rule recomposition on 200 independent unseen three-hop tables."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer
from data import DOMAINS, ROOT, lookup
from inkling_batch import PackedPrompt
from bank_readout import DEST,D


def train(x,y):
    mu=x.mean(0)
    x=x-mu
    gram=x@x.T
    gram.diagonal().add_(.2*x.square().sum()/len(x))
    bias=y.mean(0)
    return x.T@torch.linalg.solve(gram,y-bias),mu,bias


@torch.inference_mode()
def main():
    dev=list(csv.DictReader((DEST/"readouts.csv").open()))
    valid=[r for r in dev if r["split"]=="dev" and r["groups"]=="2000" and r["hop"]=="1" and r["train_depth"]==r["test_depth"] and r["test_depth"] in ("1","2","3")]
    best=max(valid,key=lambda r:(float(r["acc"]),float(r["assignment"]),-int(r["test_depth"])))
    depth=int(best["test_depth"]);pos=int(best["position"]=="answer_prefix");t=D.index(depth)
    files=sorted(DEST.glob("group_*.npz"))
    def read(p):
        with np.load(p) as f:return f["states"][:,:,pos],f["labels"]
    with ThreadPoolExecutor(8) as pool:bank=list(pool.map(read,files))
    x=torch.tensor(np.concatenate([s[0] for s in bank]),device="cuda").float()
    y=np.concatenate([s[1] for s in bank]);del bank
    yy=torch.from_numpy(np.eye(5,dtype=np.float32)[y].reshape(len(y),15)).cuda()
    weights={d:train(x[:4000,D.index(d)],yy[:4000]) for d in D[1:]}
    w,mu,b=weights[depth]
    u,s,_=torch.linalg.svd(w[:,:5],full_matrices=False)
    u=u[:,s>s[0]*1e-5]
    shape=[r for g in range(3000) for r in lookup(3,1000+g,True)]
    model_path=ROOT.parent.parent/"models/tml-d24-varloop-research"
    tk=AutoTokenizer.from_pretrained(model_path)
    model=PackedPrompt(model_path)
    rng=np.random.default_rng(1108)
    # One recipient per test table. Independent groups are never reused as donors in an arm.
    recipients=2*rng.choice(np.arange(2500,3000),200,replace=False)+rng.integers(2,size=200)
    available={k:set(range(2000,2500)) for k in ("change","same","alternate")}
    pairs=[]
    for ix0 in recipients:
        ix=int(ix0);r=shape[ix]
        suffix=[dict(line.split(" -> ") for line in table.split(", ")) for table in r["prompt"].splitlines()[1:3]]
        def continue_with(entity):return suffix[1][suffix[0][entity]]
        picks={}
        for k in available:
            for g in rng.permutation(sorted(available[k])):
                donor=2*int(g)+int(rng.integers(2))
                z=shape[donor]["chain"][1];j=shape[donor]["chain"][-1];cf=continue_with(z)
                if k=="same":
                    if z!=r["chain"][1] or j==r["chain"][-1]:continue
                else:
                    if len({j,cf,r["chain"][-1]})!=3:continue
                    if k=="alternate" and z==shape[picks["change"]]["chain"][1]:continue
                picks[k]=donor;available[k].remove(g);break
            assert k in picks
        pairs.append(dict(ix=ix,picks=picks,cf={k:r["options"].index(continue_with(shape[di]["chain"][1])) for k,di in picks.items()},donor_final=r["options"].index(shape[picks["change"]]["chain"][-1])))
    outcomes=[]
    for a in range(0,200,8):
        subset=pairs[a:a+8]
        rr=[shape[r["ix"]] for r in subset]
        prompts=[];seqs=[];qends=[]
        for r in rr:
            question=r["prompt"].removesuffix("\nAnswer:")+"\nReply with the letter only."
            prompt=tk.apply_chat_template([dict(role="user",content=question)],tokenize=False,reasoning_effort="none")+"<|message_model|><|content_text|>"
            enc=tk(prompt,add_special_tokens=False,return_offsets_mapping=True)
            qend=prompt.index(question)+r["query_end"]
            qends.append(max(j for j,(_,e) in enumerate(enc.offset_mapping) if 0<e<=qend))
            prompts.append(prompt);seqs.append(enc.input_ids)
        n=max(map(len,seqs))
        ids=torch.tensor([z+[tk.eos_token_id]*(n-len(z)) for z in seqs],device="cuda")
        loc=torch.tensor([j*n+(len(z)-1 if pos else qends[j]) for j,z in enumerate(seqs)],device="cuda")
        end=torch.tensor([j*n+len(z)-1 for j,z in enumerate(seqs)],device="cuda")
        letters=torch.tensor([[tk.encode(prompt+c,add_special_tokens=False)[-1] for c in "ABCDE"] for prompt in prompts],device="cuda")
        metas=[SimpleNamespace(positions=range(ids.numel()),graph_variant="first" if d==0 else "later") for d in range(10)]
        h=model.prefill(ids)
        for d in range(depth):h,_=model.recurrent_prepared(h,metas[d],None)
        target=slice(model.prelude_blocks*model.config.width,-1)
        raw=h[loc,target].float()
        def donor(k):return x[[r["picks"][k] for r in subset],t]
        def proj(z):return (z@u)@u.T
        delta=proj(donor("change")-raw)
        orth=torch.tensor(rng.normal(size=raw.shape),device="cuda",dtype=raw.dtype)
        orth-=proj(orth)
        orth*=delta.norm(dim=-1,keepdim=True)/orth.norm(dim=-1,keepdim=True)
        erase=proj(mu-raw)
        changed={"identity":raw,"change":raw+delta,"same":raw+proj(donor("same")-raw),
                 "alternate":raw+proj(donor("alternate")-raw),"orthogonal":raw+orth,
                 "erase":raw+erase,"rescue":raw+erase-erase,"whole":donor("change")}
        records=[dict(**z,gold=r["gold"],original_hops=y[z["ix"]].tolist(),donor_hops=y[z["picks"]["change"]].tolist(),arms={}) for z,r in zip(subset,rr)]
        for arm,patch in changed.items():
            state=h.clone()
            state[loc,target]=patch.to(h.dtype)
            if arm=="rescue":assert torch.equal(h,state)
            for d in range(depth,11):
                if d>depth:state,_=model.recurrent_prepared(state,metas[d-1],None)
                if d not in weights:continue
                wc,mc,bc=weights[d]
                semantic=((state[loc,target].float()-mc)@wc+bc).reshape(-1,3,5)
                hidden=model.coda_hidden_prepared(state,metas[d-1],None)[end]
                logits=model.lm.logit_softcap(model.lm.lm_head(hidden).float()).gather(1,letters)
                for j,rec in enumerate(records):
                    rec["arms"].setdefault(arm,{})[d]=dict(option_logits=logits[j].tolist(),probe=semantic[j].argmax(-1).tolist())
        for role in ("original","counterfactual"):
            shortened=[]
            for r,rec in zip(rr,records):
                mid=r["chain"][1] if role=="original" else shape[rec["picks"]["change"]]["chain"][1]
                lines=r["prompt"].splitlines()
                question="\n".join(lines[1:3]+[f"Follow the mappings in order. Where does {mid} end up?"]+lines[4:-1]+["Reply with the letter only."])
                text=tk.apply_chat_template([dict(role="user",content=question)],tokenize=False,reasoning_effort="none")+"<|message_model|><|content_text|>"
                shortened.append(tk.encode(text,add_special_tokens=False))
            length=max(map(len,shortened))
            ts=torch.tensor([z+[tk.eos_token_id]*(length-len(z)) for z in shortened],device="cuda")
            last=[j*length+len(z)-1 for j,z in enumerate(shortened)]
            state=model.prefill(ts)
            for d in range(5):
                meta=SimpleNamespace(positions=range(ts.numel()),graph_variant="first" if d==0 else "later")
                state,_=model.recurrent_prepared(state,meta,None)
            hidden=model.coda_hidden_prepared(state,meta,None)[last]
            logits=model.lm.lm_head(hidden).float().gather(1,letters)
            for j,rec in enumerate(records):
                rec.setdefault("explicit_suffix",{})[role]=logits[j].tolist()
                if role=="original":
                    # Positive control at the readout only. Move the target above all four distractors.
                    head=model.lm.lm_head.weight[letters[j]].float()
                    target=rec["cf"]["change"]
                    desired=torch.zeros_like(logits[j])
                    desired[target]=logits[j].max()-logits[j,target]+2.
                    shift=head.T@torch.linalg.solve(head@head.T,desired)
                    steered=model.lm.lm_head((hidden[j]+shift).to(hidden.dtype)[None]).float()[0,letters[j]]
                    rec["direct_readout_target"]=int(steered.argmax())==target
        outcomes.extend(records)
        print(a,flush=True)
    (DEST/"patch200.json").write_text(json.dumps(dict(depth=depth,position=best["position"],rank=u.shape[1],selector=best,pairs=outcomes),allow_nan=False))


if __name__=="__main__":main()
