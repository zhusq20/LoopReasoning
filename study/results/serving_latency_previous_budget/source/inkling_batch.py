"""Right-padded full-prefill batches, each sequence has an independent causal mask."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer
from transformers.models.inkling2_loop import modeling_inkling2_loop as hf
from inkling_prefill import FullPrompt, ROOT


class PackedPrompt(FullPrompt):
    def prefill(self,ids):
        self.bs,self.length=ids.shape
        emb=self.tm.embed_tokens(ids)
        pos=torch.arange(self.length,device=ids.device)[None]
        kw=dict(config=self.tm.config,inputs_embeds=emb,attention_mask=None,cache=None,position_ids=pos)
        self.context={k:dict(attention_mask=m,position_ids=pos,cache=None,conv_mask=hf.create_recurrent_attention_mask(**kw),
                             relative_distance=hf.get_relative_distance(emb,None,is_sliding=sl))
                      for k,m,sl in (("full_attention",hf.create_causal_mask(**kw),False),("sliding_attention",hf.create_sliding_window_causal_mask(**kw),True))}
        pre=self._run_layers(emb.view(-1,1,self.config.width),range(self.config.core_start),self.context)
        return torch.nn.functional.pad(pre.flatten(1),(0,self.config.hidden_size-pre.shape[1]*pre.shape[2]))

    def _run_layers(self,blocks,indices,batch,bank=None,has_message=None,*,final=False):
        packed=blocks.unflatten(0,(self.bs,self.length))
        h,past=packed[:,:,-1],packed[:,:,:-1]
        if bank is not None: bank=bank.unflatten(0,(self.bs,self.length))
        for i in indices:
            layer=self.tm.layers[i]
            msg=() if bank is None else (self.tm.message_input(bank[:,:,:-1],bank[:,:,-1],i-self.config.core_start),)
            new=layer(h,past,*msg,**batch[layer.attention_type])
            if layer.is_block_boundary:past=torch.cat((past,h.unsqueeze(-2)),dim=-2)
            h=new
        if final:return self.tm.norm(self.tm.final_input(past,h)[0]).flatten(0,1).to(getattr(self,"readout_dtype",torch.bfloat16))
        return torch.cat((past,h.unsqueeze(-2)),dim=-2).flatten(0,1)


@torch.inference_mode()
def main(args):
    name=args.model
    path=args.model_path or ROOT.parent.parent/"models"/name
    dest=ROOT/"results"/name
    fixed=name=="inkling-2-mini"
    grid=(1,2,3,5,6,10,16) if fixed else (1,2,3,5,10)
    if args.dataset=="regular_check":grid=(3,6)
    if fixed:
        dest=dest/"depth_association"
        dest.mkdir(exist_ok=True)
    tk=AutoTokenizer.from_pretrained(path)
    model=PackedPrompt(path)
    # Native head comparisons are made at identical matrix shapes.
    source="pilot" if args.dataset=="pilot_arc" else args.dataset
    if source=="regular_check":
        arc=[json.loads(l) for l in (ROOT/"data/pilot.jsonl").read_text().splitlines()]
        csqa=[json.loads(l) for l in (ROOT/"data/csqa.jsonl").read_text().splitlines()]
        tasks=[dict(r,id=i) for i,r in enumerate([r for r in arc if r["task"]=="arc"]+csqa)]
    else:
        tasks=[json.loads(l) for l in (ROOT/"data"/(source+".jsonl")).read_text().splitlines()]
    if args.dataset=="pilot_arc":tasks=[r for r in tasks if r["task"]=="arc"]
    out=dest/(("fictional" if args.dataset=="fictional1000" else args.dataset)+".jsonl")
    done=set() if not out.exists() else {json.loads(l)["id"] for l in out.read_text().splitlines()}
    tasks=[r for r in tasks if r["id"] not in done and r["id"]%args.shards==args.shard]
    tasks.sort(key=lambda r:r["k"])
    for start in range(0,len(tasks),args.batch):
        rows=tasks[start:start+args.batch]
        prompts=[tk.apply_chat_template([dict(role="user",content=r["prompt"].removesuffix("\nAnswer:")+"\nReply with the letter only.")],tokenize=False,reasoning_effort="none")+"<|message_model|><|content_text|>" for r in rows]
        prompts=[s+r.get("answer_lead","") for s,r in zip(prompts,rows)]
        seqs=[tk.encode(s,add_special_tokens=False) for s in prompts]
        letters=[]
        for r,s,ids in zip(rows,prompts,seqs):
            ext=[tk.encode(s+(" " if r.get("answer_lead") else "")+c,add_special_tokens=False) for c in "ABCDE"[:len(r["options"])]]
            assert all(z[:-1]==ids for z in ext)
            letters.append([z[-1] for z in ext])
        L=max(map(len,seqs))
        ts=torch.tensor([s+[tk.eos_token_id]*(L-len(s)) for s in seqs],device="cuda")
        ends=torch.tensor([j*L+len(s)-1 for j,s in enumerate(seqs)],device="cuda")
        h=model.prefill(ts)
        results=[dict(id=r["id"],tokens=s,letters=c,scores={}) for r,s,c in zip(rows,seqs,letters)]
        for d in range(1,max(grid)+1):
            meta=SimpleNamespace(positions=range(ts.numel()),graph_variant="first" if d==1 else "later")
            h,_=model.recurrent_prepared(h,meta,None)
            if d not in grid:continue
            state=model.coda_hidden_prepared(h,meta,None)
            logits=model.lm.logit_softcap(model.lm.lm_head(state[ends]).float())
            if start==0:
                model.tm.config.loop_num_passes=d
                expected=model.lm(input_ids=ts,use_cache=False).logits.flatten(0,1)[ends]
                actual=model.lm.logit_softcap(model.lm.lm_head(state.view(len(rows),L,-1)).float()).flatten(0,1)[ends]
                torch.testing.assert_close(expected,actual,rtol=1e-5,atol=1e-5)
            for r,rec,c,l in zip(rows,results,letters,logits):
                rec["scores"][d]=dict(option_logits=l[c].tolist(),top_text=tk.decode([int(l.argmax())]),gold_logp=float(l[c[r["gold"]]]-l.logsumexp(0)))
        with out.open("a") as f:f.writelines(json.dumps(r,allow_nan=False)+"\n" for r in results)
        print(start,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=["tml-d24-varloop-research","inkling-2-mini"],default="tml-d24-varloop-research")
    p.add_argument("--model-path",type=Path)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--dataset",choices=["fictional1000","csqa","pilot_arc","regular_check","sensitivity","natural_chains","natural_khop","fixed_budget_confirm"],default="fictional1000")
    main(p.parse_args())
