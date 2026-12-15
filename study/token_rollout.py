"""Compare loop endpoints on prefixes actually sampled from the reference-depth model."""
import argparse
import json
import random
from pathlib import Path

import torch
from token_positions import DEPTH, input_dir, ROOT, dory_steps, ink_steps, load, prompt_text, records, rlt_steps


@torch.inference_mode()
def run(name, path, batch, loaded=None):
    model,tk = loaded if loaded is not None else load(name,path)
    backend = getattr(tk,"backend_tokenizer",tk)
    depth = DEPTH[name]
    gen = torch.Generator(device="cuda").manual_seed(17892)
    examples = random.Random(219).sample(list(records()),32)
    dest = input_dir(name)/(name+"_rollout.jsonl")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((path/"config.json").read_text())
    # Use the published generation EOS list when present, plus tokenizer EOS for chat models.
    generation = path/"generation_config.json"
    eos = (json.loads(generation.read_text()).get("eos_token_id") if generation.exists() else None)
    if eos is None:
        eos = cfg.get("eos_token_id",cfg.get("text_config",{}).get("eos_token_id"))
    stops = set(eos if isinstance(eos,list) else [eos])
    stops.update([getattr(tk,"eos_token_id",None),backend.token_to_id("<|return|>"),backend.token_to_id("<|endoftext|>"),backend.token_to_id("<|eos|>")])
    with dest.with_suffix(".tmp").open("w") as f:
        for i in range(0,len(examples),batch):
            rows = []
            for r in examples[i:i+batch]:
                prompt = prompt_text(r["question"],"worked",name,tk)
                ids = backend.encode(prompt,add_special_tokens=False).ids
                rows.append(dict(id=r["id"],ids=ids,steps=[]))
            active = rows.copy()
            for _ in range(32):
                if not active:
                    break
                if name.startswith(("inkling","tml")):
                    steps = ink_steps(model,active,depth,tk.eos_token_id,False,read_depths=(1,depth))
                elif name.startswith("dory"):
                    # Use the same full-head projection as the teacher-forced measurements.
                    steps = dory_steps(model,active,depth,tk.eos_token_id)
                else:
                    steps = rlt_steps(model,active,depth,name.startswith(("parcae","huginn")),read_depths=(1,depth))
                endpoints = []
                for logits,_ in steps:
                    if name.startswith("dory"):
                        ends = torch.tensor([len(r["ids"]) for r in active],device="cuda").cumsum(0)-1
                        logits = logits[ends]
                    endpoints.append(logits.float().softmax(-1))
                p,q = endpoints
                draws = torch.stack([torch.multinomial(x,1,generator=gen)[:,0] for x in (p,q)],dim=-1).tolist()
                tops = torch.stack([x.argmax(-1) for x in (p,q)],dim=-1).tolist()
                remaining = []
                for r,(a,b),top,collision in zip(active,draws,tops,(p*q).sum(-1).tolist(),strict=True):
                    r["steps"].append(dict(top=top,draws=[a,b],text=backend.decode([b],skip_special_tokens=False),
                                           collision=collision,stop=b in stops))
                    r["ids"].append(b)
                    if b not in stops:
                        remaining.append(r)
                active = remaining
            for r in rows:
                f.write(json.dumps(r,allow_nan=False)+"\n")
            print(i+len(rows),len(examples),flush=True)
    dest.with_suffix(".tmp").replace(dest)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=DEPTH)
    p.add_argument("--weights",type=Path)
    p.add_argument("--batch",type=int,default=4)
    a=p.parse_args()
    path = a.weights or (Path("/tmp/lk_parcae") if a.model.startswith("parcae") else
                         Path("/dev/shm/siqizhu4-loopstudy/inkling-2-mini") if a.model=="inkling-2-mini" else
                         ROOT.parent.parent/"models"/a.model)
    run(a.model,path,a.batch)
