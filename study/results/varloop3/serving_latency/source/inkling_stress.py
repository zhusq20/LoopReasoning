"""Complete recurrent bank stress trace and full-message removal, on paired questions."""
import json
import math
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer
from inkling_batch import PackedPrompt, ROOT


def greedy_subset(m,tk,data,dest):
    stops={tk.eos_token_id,tk.convert_tokens_to_ids("<|end_message|>"),tk.convert_tokens_to_ids("<|content_model_end_sampling|>")}
    ids=list(range(12))+list(range(128,148))
    output=[]
    for a in range(0,len(ids),8):
        rr=[data[i] for i in ids[a:a+8]]
        texts=[tk.apply_chat_template([dict(role="user",content=r["prompt"].removesuffix("\nAnswer:")+"\nReply with the letter only.")],tokenize=False,reasoning_effort="none")+"<|message_model|><|content_text|>" for r in rr]
        base=[tk.encode(s,add_special_tokens=False) for s in texts]
        for depth in (1,3,5,10):
            new=[[] for r in rr]
            done=[False for r in rr]
            for _ in range(6):
                seqs=[s+g for s,g in zip(base,new)]
                length=max(map(len,seqs))
                ts=torch.tensor([z+[tk.eos_token_id]*(length-len(z)) for z in seqs],device="cuda")
                h=m.prefill(ts)
                for step in range(depth):
                    meta=SimpleNamespace(positions=range(ts.numel()),graph_variant="first" if step==0 else "later")
                    h,_=m.recurrent_prepared(h,meta,None)
                end=[j*length+len(z)-1 for j,z in enumerate(seqs)]
                next_token=m.lm.lm_head(m.coda_hidden_prepared(h,meta,None)[end]).argmax(-1).tolist()
                for j,t in enumerate(next_token):
                    if done[j]:continue
                    if t in stops:done[j]=True
                    else:new[j].append(t)
                if all(done):break
            for r,g in zip(rr,new):
                text=tk.decode(g).strip()
                output.append(dict(id=r["id"],depth=depth,text=text,exact=text==chr(65+r["gold"]),first_token=g[0] if g else None))
    (dest/"generation.json").write_text(json.dumps(output))


@torch.inference_mode()
def main(name="tml-d24-varloop-research",path=None):
    path=path or ROOT.parent.parent/"models"/name
    dest=ROOT/"results"/name
    tk=AutoTokenizer.from_pretrained(path)
    m=PackedPrompt(path)
    data=list(map(json.loads,(ROOT/"data/pilot.jsonl").read_text().splitlines()))
    greedy_subset(m,tk,data,dest)
    selected=[0,1,2,3,128,129,130,131,132,133,134,135,136,137]
    for a in range(0,len(selected),3):
        rr=[data[i] for i in selected[a:a+3]]
        texts=[tk.apply_chat_template([dict(role="user",content=r["prompt"].removesuffix("\nAnswer:")+"\nReply with the letter only.")],tokenize=False,reasoning_effort="none")+"<|message_model|><|content_text|>" for r in rr]
        letters=[tk.encode(s+chr(65+r["gold"]),add_special_tokens=False)[-1] for s,r in zip(texts,rr)]
        ids=[tk.encode(s,add_special_tokens=False) for s in texts]
        n=max(map(len,ids))
        tokens=torch.tensor([z+[tk.eos_token_id]*(n-len(z)) for z in ids],device="cuda")
        ends=torch.tensor([j*n+len(z)-1 for j,z in enumerate(ids)],device="cuda")
        h=m.prefill(tokens)
        first=SimpleNamespace(positions=range(tokens.numel()),graph_variant="first")
        later=SimpleNamespace(positions=first.positions,graph_variant="later")
        history=[]
        per=[[] for _ in rr]
        last_lp=None
        for d in range(1,129):
            h,_=m.recurrent_prepared(h,first if d==1 else later,None)
            cur=h[:,m.prelude_blocks*m.config.width:-1].float().unflatten(0,(len(rr),n))
            if d==1: first_h=h.clone()
            read=d in (1,2,3,4,5,8,10,16,32,64,128)
            if read:
                state=m.coda_hidden_prepared(h,later,None)[ends]
                logp=m.lm.logit_softcap(m.lm.lm_head(state).float()).log_softmax(-1)
            for j,z in enumerate(ids):
                u=cur[j,:len(z)]
                def dist(ref):
                    v=ref[j,:len(z)]
                    return float((u-v).norm()/v.norm())
                row=dict(depth=d,step=dist(history[-1]) if history else None,norm=float(u.norm()),
                         lag3=dist(history[-3]) if len(history)>=3 else None)
                if history:
                    v=history[-1][j,len(z)-1]
                    row["last_step"]=float((u[-1]-v).norm()/v.norm())
                if read:
                    row["gold_logp"]=float(logp[j,letters[j]])
                    if last_lp is not None:
                        mix=torch.logaddexp(logp[j],last_lp[j])-math.log(2)
                        row["js_to_previous_readout"]=float(.5*((logp[j].exp()*(logp[j]-mix)).sum()+(last_lp[j].exp()*(last_lp[j]-mix)).sum()))
                per[j].append(row)
            if d==10:
                muted,_=m.recurrent_prepared(h,first,None)
                assert torch.equal(muted,first_h)
            history=(history+[cur])[-3:]
            if read:last_lp=logp
        for r,metrics in zip(rr,per):
            (dest/f"stress_{r['id']}.json").write_text(json.dumps(dict(metrics=metrics,all_messages_removed_equals_first=True),allow_nan=False))
        print([r["id"] for r in rr],flush=True)


if __name__=="__main__":
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",default="tml-d24-varloop-research")
    parser.add_argument("--path",type=Path)
    a=parser.parse_args()
    main(a.name,a.path)
