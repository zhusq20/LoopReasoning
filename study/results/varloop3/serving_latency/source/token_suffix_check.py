"""Re-read matched positions after replacing every future token with the same filler."""
import argparse
import csv
import gzip
import json
from itertools import islice
from pathlib import Path

import torch
from token_positions import DEPTH, input_dir, dory_steps, ink_steps, load, rlt_steps


@torch.inference_mode()
def run(name,path,batch,loaded=None):
    model,tk=loaded if loaded is not None else load(name,path)
    anchored=name.startswith(("huginn","parcae"))
    filler=getattr(tk,"eos_token_id",None)
    if filler is None:
        filler=0
    with gzip.open(input_dir(name)/(name+".jsonl.gz"),"rt") as f:
        data=list(islice((r for line in f if (r:=json.loads(line))["mode"]=="worked"),
                         ((24+batch-1)//batch)*batch))
    assert len(data)>=24
    checks=[]
    for role in ("mid_result","word_after_mid","final_result"):
        for i in range(0,24,batch):
            rows=[]
            targets=[]
            ix=[]
            offset=0
            for r in data[i:i+batch]:
                mid=next(t for t in r["targets"] if t["role"]=="mid_result")
                if role=="word_after_mid":
                    t=next(t for t in r["targets"] if t["role"] in ("solution_word","solution_math_word") and t["at"]>mid["at"])
                else:
                    t=next(t for t in r["targets"] if t["role"]==role)
                end=t["at"]+1-int(anchored)
                ids=r["ids"]
                rows.append(dict(ids=ids[:end]+[filler]*(len(ids)-end)))
                targets.append(t)
                ix.append(offset+t["at"])
                offset+=len(ids)+int(anchored)
            depth=DEPTH[name]
            if name.startswith(("inkling","tml")):
                steps=ink_steps(model,rows,depth,filler,False,all_positions=True,read_depths=(1,depth))
            elif name.startswith("dory"):
                steps=dory_steps(model,rows,depth,filler)
            else:
                steps=rlt_steps(model,rows,depth,anchored,all_positions=True,read_depths=(1,depth))
            for d,(full,_) in zip((1,depth),steps,strict=True):
                z=full[ix]
                top=z.argmax(-1).tolist()
                probs=z.softmax(-1)[range(len(rows)),[t["target"] for t in targets]].tolist()
                for r,t,k,p in zip(data[i:min(i+batch,24)],targets,top,probs):
                    checks.append(dict(id=r["id"],role=role,loop=d,top_equal=k==t["top"][d-1],
                                       prob_change=p-t["target_p"][d-1],replaced=len(r["ids"])-(t["at"]+1-int(anchored))))
    with (input_dir(name)/(name+"_suffix_check.csv")).open("w") as f:
        w=csv.DictWriter(f,fieldnames=checks[0])
        w.writeheader()
        w.writerows(checks)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=DEPTH)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--batch",type=int,required=True)
    a=p.parse_args()
    run(a.model,a.weights,a.batch)
