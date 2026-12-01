"""Open-answer coda readouts on disjoint longer GSM8K problems and SVAMP expressions."""
import argparse
import ast
import hashlib
import json
import operator
import re
from fractions import Fraction
from pathlib import Path

import torch
from tokenizers import Tokenizer

from coda_trajectory import GSM_SHA, ROOT, answer_prefix, ink_steps, rlt_steps

DEST = ROOT/"results/coda_more_math"
OPS = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul, ast.Div:operator.truediv}


def calc(node, trace):
    if isinstance(node, ast.Constant):
        return Fraction(str(node.value))
    a, b = calc(node.left,trace), calc(node.right,trace)
    value = OPS[type(node.op)](a,b)
    trace.append((ast.unparse(node),value))
    return value


def load_items():
    gsm = ROOT/"data/gsm8k_test.jsonl"
    assert hashlib.sha256(gsm.read_bytes()).hexdigest()==GSM_SHA
    for i,line in enumerate(gsm.read_text().splitlines()):
        r=json.loads(line)
        eqs=re.findall(r"<<([^<>]+)>>",r["answer"])
        if len(eqs)<3:
            continue
        exprs,values=zip(*(e.rsplit("=",1) for e in eqs))
        if len(set(values))!=len(values) or not all(re.fullmatch(r"\d{1,3}",s) for s in values):
            continue
        if values[-1]!=r["answer"].split("#### ")[-1].strip():
            continue
        if not all(s in re.findall(r"\d+(?:\.\d+)?",e) for s,e in zip(values,exprs[1:])):
            continue
        try:
            valid=all(calc(ast.parse(expr,mode="eval").body,[])==int(value) for expr,value in zip(exprs,values))
        except (SyntaxError,KeyError,AttributeError,ValueError,ZeroDivisionError):
            valid=False
        if valid:
            yield dict(dataset="GSM8K",id=i,question=r["question"],values=list(values),exprs=list(exprs))
    path=ROOT/"data/svamp.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e"
    for r in json.loads(path.read_text()):
        trace=[]
        calc(ast.parse(r["Equation"].strip(),mode="eval").body,trace)
        if len(trace)!=2:
            continue
        exprs,values=zip(*trace)
        if len(set(values))!=len(values) or any(v.denominator!=1 or not 0<=v<=999 for v in values):
            continue
        if values[-1]!=Fraction(str(r["Answer"])):
            continue
        yield dict(dataset="SVAMP",id=r["ID"],body=r["Body"],question=r["Body"].strip()+" "+r["Question"].strip(),
                   values=list(map(str,values)),exprs=list(exprs))


def encode_data(tk,ink):
    for r in load_items():
        encode,q,ids=answer_prefix(r["question"],True,tk,ink)
        exts=[encode(q+v) for v in r["values"]]
        if all(z[:-1]==ids for z in exts):
            yield dict(**r,ids=ids,target_ids=[z[-1] for z in exts])


@torch.inference_mode()
def run(name, batch):
    ink=name.startswith("tml")
    parcae=name=="parcae-770m"
    path=ROOT.parent.parent/"models"/name
    if ink:
        from inkling_batch import PackedPrompt
        from transformers import AutoTokenizer
        tk=AutoTokenizer.from_pretrained(path)
        model=PackedPrompt(path)
    elif parcae:
        from parcae_prefill import ParcaePrefill
        path=Path("/tmp/lk_parcae")
        tk=Tokenizer.from_file(str(path/"tokenizer.json"))
        model=ParcaePrefill(path)
    else:
        from run import AutoModelForCausalLM
        tk=Tokenizer.from_file(str(path/"tokenizer.json"))
        model=AutoModelForCausalLM.from_pretrained(path,device="cuda",dtype=torch.bfloat16).eval()
    data=list(encode_data(tk,ink))
    DEST.mkdir(exist_ok=True)
    target=DEST/(name+".jsonl")
    with target.with_suffix(".tmp").open("w") as f:
        for start in range(0,len(data),batch):
            rows=data[start:start+batch]
            prev=[]
            steps=[]
            def observe(states):
                cur=[x.float() for x in states]
                steps[:]=[(x-y).norm().item()/y.norm().item() for x,y in zip(cur,prev)] if prev else [None]*len(cur)
                prev[:]=cur
            loops=(ink_steps(model,rows,10,tk.eos_token_id,start==0,observe) if ink else
                   rlt_steps(model,rows,16 if parcae else 8,parcae,observe))
            prev_p=None
            scores=[[] for _ in rows]
            for d,(logits,_) in enumerate(loops,1):
                lp=logits.log_softmax(-1)
                p=lp.exp()
                entropy=(-(p*lp).sum(-1)).tolist()
                tv=(.5*(p-prev_p).abs().sum(-1)).tolist() if prev_p is not None else [None]*len(rows)
                prev_p=p
                top=lp.argmax(-1).tolist()
                for j,r in enumerate(rows):
                    values=lp[j,r["target_ids"]]
                    rank=(lp[j,:,None]>values).sum(0)+1
                    scores[j].append(dict(loop=d,top=tk.decode([top[j]]),top_id=top[j],p=values.exp().tolist(),
                                          rank=rank.tolist(),entropy=entropy[j],prefix_step=steps[j],tv=tv[j]))
            for r,s in zip(rows,scores):
                f.write(json.dumps({**{k:v for k,v in r.items() if k!="ids"},"scores":s},allow_nan=False)+"\n")
            print(start,len(data),flush=True)
    target.with_suffix(".tmp").replace(target)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=["tml-d24-varloop-research","parcae-770m","ouro-2.6b"])
    parser.add_argument("--batch",type=int,default=8)
    args=parser.parse_args()
    run(args.model,args.batch)
