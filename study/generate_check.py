"""Greedy direct answers and top-token parity through the public RLT engine."""
from dataclasses import replace
import argparse
import json
import sys
import torch
from tokenizers import Tokenizer

from data import ROOT
sys.path.insert(0,str(ROOT.parent/"vllm-rlt"))
from vllm_rlt import LLM, SamplingParams
from vllm_rlt.config import CacheConfig, SchedulerConfig, ExecutionConfig
from vllm_rlt.models import AutoModelForCausalLM


def main(name):
    dest=ROOT/"results"/name
    path=ROOT.parent.parent/"models"/name
    tk=Tokenizer.from_file(str(path/"tokenizer.json"))
    hug=name.startswith("huginn")
    depths=[8,32,64] if hug else [2,4,16]
    data=[json.loads(l) for l in (ROOT/"data/pilot.jsonl").read_text().splitlines()]
    model=AutoModelForCausalLM.from_pretrained(path,device="cuda",dtype=torch.bfloat16)
    res=[]
    # Single request and single prefill chunk preserve Huginn initialization.
    base_config=model.config
    for d in depths:
        # The public scheduler reads prefill depth from the model instance.
        model.config=replace(base_config,**({"mean_recurrence":d} if hug else {"total_ut_steps":d}))
        with LLM(model,device="cuda",attention_backend="triton",cache_config=CacheConfig(num_blocks=d*64),
                 scheduler_config=SchedulerConfig(max_num_seqs=1,max_num_batched_tokens=1024,prefill_chunk_size=1024),
                 execution_config=ExecutionConfig(packed_prefill=False,multi_stream=False)) as llm:
            for i in list(range(12))+list(range(128,148)):
                r=data[i]
                out=json.loads((dest/f"{i}.json").read_text())
                params=SamplingParams(max_tokens=6,min_loops=d,max_loops=d,temperature=0,seed=1301)
                ans=llm.generate([out["tokens"]],params)[0]
                text=tk.decode(list(ans.token_ids)).strip()
                # First whitespace-delimited answer token with optional terminal punctuation.
                field=text.split()[0].strip(".,)") if text else ""
                res.append(dict(id=i,depth=d,text=text,first_token=int(ans.token_ids[0]),
                                parity=int(ans.token_ids[0])==out["scores"][str(d)]["argmax"],
                                correct=field==chr(65+r["gold"]),exact=text==chr(65+r["gold"])))
    (dest/"generation.json").write_text(json.dumps(res,indent=2))
    print(sum(r["parity"] for r in res),"/",len(res),"first-token agreement")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    main(p.parse_args().model)
