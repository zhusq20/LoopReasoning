"""Controlled input edits and matched first-pass message transfers on the same 200 recipients."""
import json
from types import SimpleNamespace
import numpy as np
import torch
from transformers import AutoTokenizer
from data import DOMAINS,ROOT,lookup
from inkling_batch import PackedPrompt
from bank_readout import DEST
from analyze import dump,interval


def edit(r,mid,sham):
    lines=r["prompt"].removesuffix("\nAnswer:").splitlines()
    pairs=[v.split(" -> ") for v in lines[0].split(", ")]
    original=next(i for i,a in enumerate(pairs) if a[0]==r["chain"][0])
    counter=next(i for i,a in enumerate(pairs) if a[1]==mid)
    assert original!=counter
    if sham:
        alternatives=[i for i in range(len(pairs)) if i not in (original,counter)]
        a,b=alternatives[:2]
    else:a,b=original,counter
    pairs[a][1],pairs[b][1]=pairs[b][1],pairs[a][1]
    lines[0]=", ".join(" -> ".join(v) for v in pairs)
    assert dict(pairs)[r["chain"][0]]==(r["chain"][1] if sham else mid)
    return "\n".join(lines)+"\nReply with the letter only."


@torch.inference_mode()
def main():
    pairs=json.loads((DEST/"patch200.json").read_text())["pairs"]
    path=ROOT.parent.parent/"models/tml-d24-varloop-research"
    tk=AutoTokenizer.from_pretrained(path)
    m=PackedPrompt(path)
    out=[]
    for a in range(0,len(pairs),8):
        batch=pairs[a:a+8]
        records=[];prompts={k:[] for k in ("identity","input_change","input_sham")}
        split=[]
        for pair in batch:
            r=list(lookup(3,1000+pair["ix"]//2,True))[pair["ix"]%2]
            mid=DOMAINS[1][pair["donor_hops"][0]]
            records.append(dict(ix=pair["ix"],gold=pair["gold"],cf=pair["cf"]["change"],pred={}))
            for arm in prompts:
                q=r["prompt"].removesuffix("\nAnswer:")+"\nReply with the letter only." if arm=="identity" else edit(r,mid,arm=="input_sham")
                text=tk.apply_chat_template([dict(role="user",content=q)],tokenize=False,reasoning_effort="none")+"<|message_model|><|content_text|>"
                encoded=tk(text,add_special_tokens=False,return_offsets_mapping=True)
                prompts[arm].append(encoded.input_ids)
                if arm=="identity":
                    start=text.index(q)
                    ends=[end for _,end in encoded.offset_mapping]
                    ix1=[i for i,e in enumerate(ends) if start<e<=start+len(q.splitlines()[0])]
                    qstart=next(i for i,e in enumerate(ends) if e>start+q.index("Follow the mappings"))
                    split.append((ix1,qstart))
                    records[-1]["letters"]=[tk.encode(text+c,add_special_tokens=False)[-1] for c in "ABCDE"]
            assert len({len(prompts[k][-1]) for k in prompts})==1
            for arm in ("input_change","input_sham"):
                differences=[i for i,(s,t) in enumerate(zip(prompts["identity"][-1],prompts[arm][-1])) if s!=t]
                assert len(differences)==2 and set(differences)<=set(split[-1][0])
        n=max(map(len,prompts["identity"]))
        toks=lambda pp:torch.tensor([s+[tk.eos_token_id]*(n-len(s)) for s in pp],device="cuda")
        end=[j*n+len(seq)-1 for j,seq in enumerate(prompts["identity"])]
        letters=torch.tensor([r["letters"] for r in records],device="cuda")
        ctx=[SimpleNamespace(positions=range(len(batch)*n),graph_variant=k) for k in ("first","later")]
        first={}
        for arm,seq in prompts.items():
            state=m.prefill(toks(seq))
            first[arm]=m.recurrent_prepared(state,ctx[0],None)[0]
        begin=m.prelude_blocks*m.config.width
        all_ix=[j*n+i for j,seq in enumerate(prompts["identity"]) for i in range(len(seq))]
        table=[j*n+i for j,(ids,_) in enumerate(split) for i in ids]
        query=[j*n+i for j,(_,q) in enumerate(split) for i in range(q,len(prompts["identity"][j]))]
        for arm,idx,source in (("graft_all",all_ix,"input_change"),("graft_table1",table,"input_change"),("graft_query",query,"input_change"),("graft_sham",all_ix,"input_sham")):
            first[arm]=first["identity"].clone()
            first[arm][idx,begin:-1]=first[source][idx,begin:-1]
        for arm,h in first.items():
            for d in range(1,11):
                if d>1:h,_=m.recurrent_prepared(h,ctx[1],None)
                if d in (1,2,3,5,10):
                    z=m.coda_hidden_prepared(h,ctx[d>1],None)[end]
                    logits=m.lm.logit_softcap(m.lm.lm_head(z).float()).gather(1,letters)
                    for j,v in enumerate(logits.argmax(-1).tolist()):records[j]["pred"].setdefault(arm,{})[d]=v
        out.extend(records)
        print(a,flush=True)
    (DEST/"map_edit.json").write_text(json.dumps(out))
    rows=[]
    for d in (1,2,3,5,10):
        cf=np.array([r["cf"] for r in out])
        res={arm:np.array([r["pred"][arm][d] for r in out]) for arm in out[0]["pred"]}
        for arm,v in res.items():
            baseline="input_sham" if arm=="input_change" else "graft_sham" if arm.startswith("graft") else "identity"
            diff=(v==cf).astype(float)-(res[baseline]==cf)
            lo,hi=interval(diff)
            rows.append(dict(depth=d,arm=arm,n=len(out),cf=(v==cf).mean(),original=(v==[r["gold"] for r in out]).mean(),control=baseline,diff=diff.mean(),lo=lo,hi=hi))
    dump(DEST/"map_edit.csv",rows)


if __name__=="__main__":main()
