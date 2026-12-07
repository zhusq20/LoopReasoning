"""Greedy direct answers on the same 1,000 fictional prompts as the depth sweep."""
import argparse
import json
from collections import defaultdict
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer
from data import ROOT
from inkling_batch import PackedPrompt


@torch.inference_mode()
def run(shard,shards,batch):
    model_name="tml-d24-varloop-research"
    path=ROOT.parent.parent/"models"/model_name
    dest=ROOT/"results"/model_name
    tok=AutoTokenizer.from_pretrained(path)
    model=PackedPrompt(path)
    stops={tok.eos_token_id,tok.convert_tokens_to_ids("<|end_message|>"),tok.convert_tokens_to_ids("<|content_model_end_sampling|>")}
    gold={r["id"]:chr(65+r["gold"]) for r in map(json.loads,(ROOT/"data/fictional1000.jsonl").read_text().splitlines())}
    rows=[r for r in map(json.loads,(dest/"fictional.jsonl").read_text().splitlines()) if r["id"]%shards==shard]
    file=dest/f"fictional_greedy_{shard}_of_{shards}.jsonl"
    done=set() if not file.exists() else {(r["id"],r["depth"]) for r in map(json.loads,file.read_text().splitlines())}
    # Invert singleton decodings exactly. Ambiguous first-token text requires a new forward.
    inverse=defaultdict(list)
    for i,t in enumerate(tok.batch_decode([[i] for i in range(len(tok))])):inverse[t].append(i)
    def step(seqs,d):
        width=max(map(len,seqs))
        ids=torch.tensor([s+[tok.eos_token_id]*(width-len(s)) for s in seqs],device="cuda")
        head=[i*width+len(s)-1 for i,s in enumerate(seqs)]
        h=model.prefill(ids)
        for n in range(d):
            ctx=SimpleNamespace(positions=range(ids.numel()),graph_variant="later" if n else "first")
            h,_=model.recurrent_prepared(h,ctx,None)
        z=model.coda_hidden_prepared(h,ctx,None)[head]
        return model.lm.logit_softcap(model.lm.lm_head(z).float()).argmax(-1).tolist()
    for d in (1,2,3,5,10):
        active_rows=sorted((r for r in rows if (r["id"],d) not in done),key=lambda r:len(r["tokens"]))
        for start in range(0,len(active_rows),batch):
            rr=active_rows[start:start+batch]
            ids=[r["tokens"] for r in rr]
            cached=[inverse[r["scores"][str(d)]["top_text"]] for r in rr]
            ambiguous=[i for i,t in enumerate(cached) if len(t)!=1]
            if ambiguous:
                for i,t in zip(ambiguous,step([ids[i] for i in ambiguous],d)):cached[i]=[t]
            output=[[x[0]] for x in cached]
            for _ in range(5):
                active=[i for i,z in enumerate(output) if z[-1] not in stops]
                if not active:break
                for i,t in zip(active,step([ids[i]+output[i] for i in active],d)):output[i].append(t)
            with file.open("a") as f:
                for r,z in zip(rr,output):
                    ended=z[-1] in stops
                    text=tok.decode(z[:-1] if ended else z).strip()
                    f.write(json.dumps(dict(id=r["id"],depth=d,tokens=z,text=text,ended=ended,exact=text==gold[r["id"]]))+"\n")
        print(d,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,default=0);p.add_argument("--shards",type=int,default=1);p.add_argument("--batch",type=int,default=12)
    args=p.parse_args();run(args.shard,args.shards,args.batch)
