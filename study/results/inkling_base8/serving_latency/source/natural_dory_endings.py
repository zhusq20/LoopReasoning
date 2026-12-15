"""Follow the same Dory answers beyond 128 tokens to measure the user-visible numeric endings."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import GenerationConfig
from latent_positions import DEST, LIMIT, collect, dory_steps, load, save_npz
from natural_layers import LayerMovement
from natural_roles import generated_number_starts, label, output_stages


@torch.inference_mode()
def run(root,weights):
    model,tk=load("dory1.0-4b-bf16",weights)
    backend=tk.backend_tokenizer
    name="dory1.0-4b-bf16"
    base=root/name
    out=root/"dory_endings"
    out.mkdir(exist_ok=True)
    rows=[json.loads(s) for f in sorted(base.glob("batch_*/responses.jsonl")) for s in f.read_text().splitlines()]
    assert len(rows)==48 and all(not r["stopped"] and len(r["pieces"])==LIMIT for r in rows)
    for first in range(0,len(rows),4):
        batch=rows[first:first+4]
        dest=out/f"batch_{first//4:02d}"
        dest.mkdir(exist_ok=True)
        fp=dest/"responses.jsonl"
        if not fp.exists():
            torch.cuda.manual_seed(97018+first)
            model.model.config.n_recurrent_loops=2
            n=max(len(r["ids"]) for r in batch)
            ids=torch.tensor([[tk.pad_token_id]*(n-len(r["ids"]))+r["ids"] for r in batch],device="cuda")
            mask=torch.tensor([[0]*(n-len(r["ids"]))+[1]*len(r["ids"]) for r in batch],device="cuda")
            cfg=GenerationConfig(max_new_tokens=768-LIMIT,do_sample=True,temperature=1.,top_p=1.,top_k=0,
                                 eos_token_id=batch[0]["stop_ids"],pad_token_id=tk.pad_token_id,use_cache=True,
                                 return_dict_in_generate=True,output_scores=True)
            generated=model.generate(input_ids=ids,attention_mask=mask,generation_config=cfg)
            seqs=generated.sequences[:,n:].tolist()
            tops=torch.stack([x.argmax(-1) for x in generated.scores],dim=1).tolist()
            del generated
            for r,seq,top in zip(batch,seqs,tops,strict=True):
                end=next((i+1 for i,t in enumerate(seq) if t in r["stop_ids"]),len(seq))
                r["ids"]=r["ids"]+seq[:end]
                r["extra_top"]=top[:end]
                r["stopped"]=seq[end-1] in r["stop_ids"]
                tokens=r["ids"][r["prompt_len"]:]
                r["text"]=backend.decode(tokens,skip_special_tokens=False)
                r["pieces"]=[backend.decode([t],skip_special_tokens=False) for t in tokens]
            tmp=fp.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in batch))
            tmp.replace(fp)
        if (dest/"extra.npz").exists():
            continue
        batch=[json.loads(s) for s in fp.read_text().splitlines()]
        all_stats=defaultdict(list)
        for r in batch:
            tagged=[s for s in label(r,backend,False) if s[1]>=LIMIT]
            read,pos,emitted,role,kind=zip(*tagged,strict=True)
            ix=torch.tensor(read,device="cuda");target=torch.tensor(emitted,device="cuda")
            inputs=[dict(ids=r["ids"][:-1])]
            def steps():
                for z,h in dory_steps(model,inputs,2,tk.eos_token_id,False):
                    yield z[ix],h[ix]
            # Record each physical layer at both visits to the native recurrent core.
            with LayerMovement(name,model,inputs,ix) as layers:
                scores,_,_=collect(steps(),target)
            layer_steps=torch.stack([values[0] for values in layers.values],dim=1).cpu().numpy()
            stages=list(output_stages(r))
            starts={p:v for p,v,_,_ in generated_number_starts(r,backend)}
            scores.update(qid=np.full(len(pos),r["id"]),pos=np.array(pos),emitted=np.array(emitted),
                          role=np.array(role),channel=np.array(kind),stage=np.array(stages)[list(pos)],
                          actual_top=np.array(r["extra_top"]),number=np.array([starts.get(i,"") for i in pos]),
                          layer_step=layer_steps)
            for k,v in scores.items():
                all_stats[k].append(v)
        save_npz(dest/"extra.npz",{k:np.concatenate(v) for k,v in all_stats.items()})
        print("Dory completed",first+4,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=DEST)
    ap.add_argument("--weights",type=Path,required=True)
    a=ap.parse_args()
    run(a.root,a.weights)
