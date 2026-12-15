"""Full-prompt vllm-rlt native recurrent executor, with intermediate boundary readouts."""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from data import ROOT
sys.path.insert(0, str(ROOT.parent/"vllm-rlt"))
from vllm_rlt.models import AutoModelForCausalLM
from vllm_rlt.core.kv_cache_manager import KVCacheManager


@torch.inference_mode()
def run(args):
    path = Path(args.weights)/args.model
    dest = ROOT/"results"/args.model
    dest.mkdir(exist_ok=True)
    tokenizer = Tokenizer.from_file(str(path/"tokenizer.json"))
    parcae = args.model.startswith("parcae")
    if parcae:
        from parcae_prefill import ParcaePrefill
        model = ParcaePrefill(path)
    else:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device="cuda").eval()
    cfg = model.config
    hug = args.model.startswith("huginn")
    grid = [1,2,4,8,16,32,64] if hug else [1,2,3,4,6,8,12,16]
    if parcae: grid = [1,2,4,8,16,32,64]
    anchored = hug or parcae
    revision = model.checkpoint if parcae else (path/".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0]
    (dest/"manifest.json").write_text(json.dumps(dict(engine=subprocess.check_output(["git","-C",str(ROOT.parent/"vllm-rlt"),"rev-parse","HEAD"],text=True).strip(),checkpoint=revision,grid=grid,config=cfg.to_dict(),torch=torch.__version__,gpu=torch.cuda.get_device_name(),precision="bf16",backend="triton",state="mutable recurrent boundary, no static injection",initial_seed=1301),indent=2))
    for line in (ROOT/"data/pilot.jsonl").read_text().splitlines():
        r = json.loads(line)
        i = r["id"]
        if i % args.shards != args.shard or (dest/f"{i}.json").exists():
            continue
        enc = tokenizer.encode(r["prompt"], add_special_tokens=False)
        tokens = enc.ids
        bos = [cfg.bos_token_id] if anchored else []
        query = max(j for j, (a,b) in enumerate(enc.offsets) if b <= r["query_end"])
        ids = bos + tokens
        n = len(ids)
        limit = max(grid)
        cache = KVCacheManager(cfg.num_hidden_layers,cfg.num_key_value_heads,cfg.head_dim,
                math.ceil(n/16)*limit,16,limit,device="cuda",dtype=torch.bfloat16,backend="triton",
                recurrent_layers=getattr(model,"recurrent_kv_layers",None))
        assert cache.allocate("q", n)
        requests = ["q"]*n
        pos = list(range(n))
        def batch(depth):
            return cache._prepare_batch(requests,[depth]*n,pos)
        pre = batch(0)
        ts = torch.tensor(ids,device="cuda")
        torch.cuda.manual_seed(1301)
        h = model.prelude_prepared(ts,pre,cache) if anchored else model.prelude(ts)
        def mutable(h):
            return h[:,:cfg.n_embd] if anchored else h
        last = mutable(h).float()
        states = [last[[query+len(bos),-1]].cpu().half().numpy()] if r["task"]=="probe" else []
        letters = []
        for j in range(len(r["options"])):
            ext = tokenizer.encode(r["prompt"]+" "+chr(65+j),add_special_tokens=False).ids
            assert ext[:-1] == tokens
            letters.append(ext[-1])
        scores, steps = {}, []
        for depth in range(1,limit+1):
            h,_ = model.recurrent_prepared(h,pre if depth==1 else batch(depth-1),cache,compute_gate=False)
            cur = mutable(h).float()
            delta = cur-last
            steps.append(torch.stack([delta.norm()/last.norm(),delta[-1].norm()/last[-1].norm(),torch.nn.functional.cosine_similarity(cur[-1:],last[-1:])[0]]))
            last = cur
            if depth in grid:
                if states:
                    states.append(cur[[query+len(bos),-1]].cpu().half().numpy())
                logits = (model.coda_prepared(h,pre,cache)[-1] if anchored else model.coda(h[-1:])[0]).float()
                top = int(logits.argmax())
                scores[depth] = dict(option_logits=logits[letters].tolist(),argmax=top,top_text=tokenizer.decode([top]),gold_logp=float(logits[letters[r["gold"]]]-logits.logsumexp(0)))
        if parcae and i==0:
            torch.cuda.manual_seed(1301)
            ref=model.m(ts[None],num_steps_pair=torch.tensor([8,0]),return_logits=True)["logits"][0,-1].float()
            sc=scores[8]
            validation=dict(top_match=int(ref.argmax())==sc["argmax"],option_max_diff=float((ref[letters]-ref.new_tensor(sc["option_logits"])).abs().max()))
            (dest/"reference.json").write_text(json.dumps(validation))
            if not validation["top_match"] or validation["option_max_diff"]>0.5: raise ValueError(validation)
        if states:
            np.savez_compressed(dest/f"{i}.npz",states=np.stack(states))
        record=dict(id=i,tokens=ids,query_pos=query+len(bos),letter_ids=letters,scores=scores,steps=torch.stack(steps).cpu().tolist())
        tmp=dest/f"{i}.tmp"
        tmp.write_text(json.dumps(record,allow_nan=False))
        tmp.replace(dest/f"{i}.json")
        if i%10==0: print(i,flush=True)
        del cache,h,pre

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--weights",default=str(ROOT.parent.parent/"models"))
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    run(p.parse_args())
