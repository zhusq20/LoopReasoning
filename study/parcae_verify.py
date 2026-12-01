"""Independently check long-run dynamics through the public Parcae forward method."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from parcae_prefill import ParcaePrefill
from data import ROOT


@torch.inference_mode()
def main(path):
    dest=ROOT/"results/parcae-770m"
    model=ParcaePrefill(path).m
    rows=[]
    for i in [0,1,2,3,*range(128,138)]:
        rec=json.loads((dest/f"{i}.json").read_text())
        ids=torch.tensor(rec["tokens"],device="cuda")[None]
        trace=json.loads((dest/f"stress_{i}.json").read_text())["metrics"]
        for d in (1,8,64,128):
            history=[]
            def hook(module,args,state):
                history.append(state.detach().float())
                del history[:-2]
            handle=model.transformer.core_block[-1].register_forward_hook(hook)
            torch.cuda.manual_seed(1301)
            try:out=model(ids,num_steps_pair=torch.tensor([d,0]),return_logits=True)["logits"][0,-1].float()
            finally:handle.remove()
            row=dict(id=i,depth=d)
            if d>1:
                row["reference_step"]=float((history[1]-history[0]).norm()/history[0].norm())
                row["engine_step"]=trace[d-1]["step"]
            if d!=128:
                score=rec["scores"][str(d)]
                row["argmax_agrees"]=int(out.argmax())==score["argmax"]
                opt=out[rec["letter_ids"]]
                row["candidate_agrees"]=int(opt.argmax())==int(np.argmax(score["option_logits"]))
                row["max_candidate_diff"]=float((opt-opt.new_tensor(score["option_logits"])).abs().max())
            rows.append(row)
    (dest/"official_dynamics.json").write_text(json.dumps(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("weights",type=Path)
    main(p.parse_args().weights)
