"""Decode the same answer position after each loop on open-answer, two-step questions."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer

from data import ROOT

GSM_SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"


def items(gsm):
    assert hashlib.sha256(gsm.read_bytes()).hexdigest() == GSM_SHA
    for i, line in enumerate(gsm.read_text().splitlines()):
        r = json.loads(line)
        eqs = re.findall(r"<<([^<>]+)>>", r["answer"])
        if len(eqs) != 2:
            continue
        _, mid = eqs[0].rsplit("=", 1)
        op, final = eqs[1].rsplit("=", 1)
        if (mid == final or not all(re.fullmatch(r"[0-9]{1,3}", x) for x in [mid, final])
                or final != r["answer"].split("#### ")[-1].strip()
                or mid not in re.findall(r"\d+(?:\.\d+)?", op)):
            continue
        yield dict(task="GSM8K", id=i, question=r["question"], mid=mid, final=final, equations=eqs)
    for line in (ROOT/"data/natural_chains.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["arm"] == "composed":
            yield dict(task="MQuAKE", id=r["case_id"], question=r["prompt"][:r["query_end"]],
                       group=r["group"], mid=r["chain"][0][-1], final=r["chain"][1][-1])


def candle_items(gsm):
    # Exploratory crossed operand check after noticing the original trajectory.
    original = next(r for r in items(gsm) if r["task"]=="GSM8K" and r["id"]==23)
    yield original
    for start in (1,2):
        for hours in (2,3):
            for rate in (2,3):
                q = original["question"].replace("2 centimeters",f"{rate} centimeters")
                q = q.replace("1:00 PM to 5:00 PM",f"{start}:00 PM to {start+hours}:00 PM")
                yield dict(task="GSM8K", id=f"{start}-{hours}-{rate}", question=q,
                           mid=str(hours), final=str(hours*rate), start=start, rate=rate)


def answer_prefix(question, math_task, tk, ink):
    encode = (lambda s: tk.encode(s, add_special_tokens=False)) if ink else (
        lambda s: tk.encode(s, add_special_tokens=False).ids)
    q = question + ("\nGive only the final number." if math_task else "\nGive only the short answer.")
    if ink:
        q = tk.apply_chat_template([dict(role="user", content=q)], tokenize=False, reasoning_effort="none") + "<|message_model|><|content_text|>"
    else:
        q += "\n"
    q += "The answer is" + (" " if math_task else "")
    ids = encode(q)
    return encode, q, ids


def encode_items(gsm, tk, ink, candle=False):
    for r in (candle_items(gsm) if candle else items(gsm)):
        math_task = r["task"] == "GSM8K"
        encode, q, ids = answer_prefix(r["question"],math_task,tk,ink)
        ext = [encode(q + ("" if math_task else " ") + r[k]) for k in ("mid", "final")]
        if all(z[:-1] == ids for z in ext) and ext[0] != ext[1]:
            yield dict(**r, ids=ids, target_ids=[z[-1] for z in ext])


def rlt_steps(model, rows, depth, parcae=False, observe=None, all_positions=False, read_depths=None):
    from run import KVCacheManager
    cfg = model.config
    ids = [([cfg.bos_token_id] if parcae else []) + r["ids"] for r in rows]
    lens = list(map(len,ids))
    cache = KVCacheManager(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                           sum(math.ceil(n/16) for n in lens)*depth, 16, depth,
                           device="cuda", dtype=torch.bfloat16, backend="triton",
                           recurrent_layers=getattr(model, "recurrent_kv_layers", None))
    req, positions = [], []
    for i, n in enumerate(lens):
        assert cache.allocate(str(i), n)
        req.extend([str(i)]*n)
        positions.extend(range(n))
    ends = torch.tensor(lens, device="cuda").cumsum(0)-1
    tokens = torch.tensor([t for seq in ids for t in seq], device="cuda")
    pre = cache._prepare_batch(req,[0]*len(req),positions)
    if parcae:
        torch.cuda.manual_seed(1301)
        h = model.prelude_prepared(tokens,pre,cache)
    else:
        h = model.prelude(tokens)
    for i in range(depth):
        meta = cache._prepare_batch(req, [i]*len(req), positions)
        h, _ = model.recurrent_prepared(h, meta, cache, compute_gate=False)
        if observe is not None:
            mutable = h[:,:cfg.n_embd] if parcae else h
            observe(mutable.split(lens))
        if read_depths is not None and i+1 not in read_depths:
            continue
        select = slice(None) if all_positions else ends
        if parcae:
            yield model.coda_prepared(h,pre,cache)[select].float(), h[ends,:cfg.n_embd].float()
        else:
            yield model.coda(h[select]).float(), h[ends].float()


def ink_steps(model, rows, depth, pad, validate, observe=None, all_positions=False, read_depths=None):
    n = max(len(r["ids"]) for r in rows)
    ids = torch.tensor([r["ids"]+[pad]*(n-len(r["ids"])) for r in rows], device="cuda")
    ends = [i*n+len(r["ids"])-1 for i,r in enumerate(rows)]
    h = model.prefill(ids)
    begin = model.prelude_blocks * model.config.width
    for i in range(depth):
        meta = SimpleNamespace(positions=range(ids.numel()), graph_variant="first" if i == 0 else "later")
        h, _ = model.recurrent_prepared(h, meta, None)
        if read_depths is not None and i+1 not in read_depths:
            continue
        hidden = model.coda_hidden_prepared(h, meta, None)
        validation_depth = min(depth, 5) if all_positions else 5
        check = validate and i+1 == validation_depth
        if all_positions or check or read_depths is not None:
            full = model.lm.logit_softcap(model.lm.lm_head(hidden.view(len(rows),n,-1)).float())
            if check:
                model.tm.config.loop_num_passes = i+1
                ref = model.lm(input_ids=ids,use_cache=False).logits.float()
                if all_positions:
                    torch.testing.assert_close(full, ref, rtol=1e-5, atol=1e-5)
                else:
                    torch.testing.assert_close(full.flatten(0,1)[ends], ref.flatten(0,1)[ends], rtol=1e-5, atol=1e-5)
        if all_positions:
            logits = torch.cat([v[:len(r["ids"])] for v,r in zip(full, rows)])
        elif read_depths is not None:
            logits = full.flatten(0,1)[ends]
        else:
            logits = model.lm.logit_softcap(model.lm.lm_head(hidden[ends]).float())
        if observe is not None:
            messages = h[:,begin:-1].reshape(len(rows),n,-1)
            observe([v[:len(r["ids"])] for v,r in zip(messages,rows)])
        yield logits, h[ends,begin:-1].float()


def dist_metrics(logits, earlier):
    """KL(current || earlier) before/after best positive power rescaling of earlier."""
    p = logits.softmax(-1)
    expected = (p*earlier).sum(-1, keepdim=True)
    lo, hi = torch.full_like(expected, 0.02), torch.full_like(expected, 10)
    for _ in range(14):
        beta = (lo+hi)/2
        below = ((beta*earlier).softmax(-1)*earlier).sum(-1,keepdim=True) < expected
        lo, hi = torch.where(below,beta,lo), torch.where(below,hi,beta)
    beta = (hi+lo)/2
    logp = logits.log_softmax(-1)
    def kl(pred):
        return (p*(logp-pred.log_softmax(-1))).sum(-1).clamp_min(0)
    return torch.stack([kl(earlier),kl(beta*earlier),beta[:,0]],dim=-1).tolist()


@torch.inference_mode()
def main(args):
    path = ROOT.parent.parent/"models"/args.model
    ink = args.model.startswith("tml")
    parcae = args.model.startswith("parcae")
    if parcae:
        from parcae_prefill import ParcaePrefill
        path = args.weights or Path("/tmp/lk_parcae")
        model = ParcaePrefill(path)
        tk = Tokenizer.from_file(str(path/"tokenizer.json"))
    elif ink:
        from inkling_batch import PackedPrompt
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(path)
        model = PackedPrompt(path)
    else:
        from run import AutoModelForCausalLM
        tk = Tokenizer.from_file(str(path/"tokenizer.json"))
        model = AutoModelForCausalLM.from_pretrained(path,device="cuda",dtype=torch.bfloat16).eval()
    data = list(encode_items(args.gsm,tk,ink,args.candle_check))
    target = ROOT/"results/coda_trajectory"
    target.mkdir(exist_ok=True)
    dest = target/(args.model+("_candle" if args.candle_check else "")+".jsonl")
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w") as f:
        for start in range(0,len(data),args.batch):
            rows = data[start:start+args.batch]
            targets = torch.tensor([r["target_ids"] for r in rows],device="cuda")
            steps = ink_steps(model,rows,10,tk.eos_token_id,start==0) if ink else rlt_steps(model,rows,16 if parcae else 8,parcae)
            scores = [[] for r in rows]
            previous_h = None
            for d,(z,h) in enumerate(steps,1):
                lp = z.log_softmax(-1)
                entropy = (-(lp.exp()*lp).sum(-1)).tolist()
                target_lp = lp.gather(1,targets)
                ranks = (lp[:,:,None]>target_lp[:,None,:]).sum(1)+1
                top = lp.topk(10)
                if d == 1:
                    first_logits = z
                temp = dist_metrics(z,first_logits) if d in (4,5,8,10) else [None]*len(rows)
                motion = [None]*len(rows) if previous_h is None else ((h-previous_h).norm(dim=-1)/previous_h.norm(dim=-1)).tolist()
                previous_h = h
                for j,(indices,top_lp,labels,rank) in enumerate(zip(top.indices.tolist(),top.values.tolist(),target_lp.tolist(),ranks.tolist())):
                    # argmax uses a deterministic vocabulary-index tie break.
                    top1 = int(z[j].argmax())
                    scores[j].append(dict(loop=d, entropy=entropy[j], top_id=top1, top_text=tk.decode([top1]),
                                          mid_logp=labels[0], final_logp=labels[1], mid_rank=rank[0], final_rank=rank[1],
                                          top10_ids=indices, top10_logp=top_lp, motion=motion[j], from_first_kl_fit=temp[j]))
            for r,sc in zip(rows,scores):
                f.write(json.dumps(dict(**{k:v for k,v in r.items() if k!="ids"},position=len(r["ids"])-1+int(parcae),scores=sc), allow_nan=False)+"\n")
            print(start,len(data),flush=True)
    tmp.replace(dest)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=["ouro-2.6b","parcae-770m","tml-d24-varloop-research"])
    parser.add_argument("--candle-check",action="store_true",help="Post-hoc natural-language variants of GSM8K test item 23")
    parser.add_argument("--weights",type=Path,help="Parcae checkpoint path")
    parser.add_argument("--gsm",default=ROOT/"data/gsm8k_test.jsonl",type=Path)
    parser.add_argument("--batch",type=int,default=8)
    main(parser.parse_args())
