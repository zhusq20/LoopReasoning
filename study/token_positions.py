"""Paired native coda distributions on direct answers and teacher-forced GSM8K text."""
import argparse
import gzip
import json
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer

from paper_depths import DEFAULTS as DEPTH, VAR, BASE
from coda_trajectory import ROOT, items, ink_steps, rlt_steps

DEST = ROOT / "results/token_positions"


def input_dir(name):
    return DEST.parent / "varloop3/token_positions" if name == VAR else DEST



MATH_WORDS = set("total altogether each every per more less fewer left remaining remainder twice double triple half sum difference times plus minus divide divided multiply multiplied subtract subtracted add added equals equal".split())


def records():
    path = ROOT / "data/gsm8k_test.jsonl"
    source = [json.loads(l) for l in path.read_text().splitlines()]
    for r in items(path):
        if r["task"] != "GSM8K":
            continue
        raw = source[r["id"]]["answer"].split("#### ")[0].strip()
        chunks = []
        spans = []
        end = 0
        for tag, value in zip(re.finditer(r"<<[^<>]+>>", raw), (r["mid"], r["final"]), strict=True):
            chunks.append(raw[end:tag.start()])
            end = tag.end()
            assert re.match(re.escape(value) + r"(?!\d)", raw[end:])
            start = sum(map(len, chunks))
            spans.append((start, start+len(value)))
        yield dict(**r, solution="".join(chunks)+raw[end:], result_spans=spans)


def prompt_text(question, mode, name, tk):
    direct = mode == "direct"
    instruction = "Give only the final number." if direct else "Solve the problem step by step."
    content = question + "\n" + instruction
    if name == BASE:
        prompt = content + "\n"
    elif name.startswith(("tml", "inkling")):
        prompt = tk.apply_chat_template([dict(role="user", content=content)], tokenize=False,
                    reasoning_effort="none") + "<|message_model|><|content_text|>"
    elif name.startswith("dory"):
        prompt = tk.apply_chat_template([dict(role="user", content=content)], tokenize=False,
                    enable_thinking=False, add_generation_prompt=True) + "\n"
    else:
        prompt = content + "\n"
    if direct:
        prompt += "The answer is "
    return prompt


def prepare(r, mode, name, tk, bos):
    question = r["question"]
    direct = mode == "direct"
    prompt = prompt_text(question, mode, name, tk)
    body = r["final"] if direct else r["solution"]
    text = prompt + body
    backend = getattr(tk, "backend_tokenizer", tk)
    enc = backend.encode(text, add_special_tokens=False)
    offset = len(prompt)
    left = prompt.index(question)
    spans = [(left, left+len(question), "question"), (offset, len(text), "solution")]
    results = [(offset+a, offset+b, role) for (a,b), role in
               zip(r["result_spans"], ("mid_result", "final_result"))] if not direct else [(offset, len(text), "direct_answer")]
    targets = []
    for j,(a,b) in enumerate(enc.offsets):
        pos = j + int(bos)
        if pos == 0 or b <= a:
            continue
        s = text[a:b]
        start = a + (len(s)-len(s.lstrip()) if s.strip() else 0)
        region = next((v for lo,hi,v in spans if lo <= start and b <= hi), None)
        if region is None or (direct and region == "question"):
            continue
        match = next(((lo,hi,v) for lo,hi,v in results if start < hi and b > lo), None)
        if direct and (match is None or start > offset):
            continue
        if match:
            lo,hi,role = match
            whole = start == lo and b == hi and s.strip() == text[lo:hi]
        else:
            val = s.strip()
            whole = False
            if not val:
                kind = "space"
            elif val.isalpha():
                kind = "math_word" if val.lower() in MATH_WORDS else "word"
            elif val.isdecimal():
                kind = "number"
            elif val in ("+", "-", "*", "/", "=", "×", "÷"):
                kind = "operator"
            else:
                kind = "other"
            role = region+"_"+kind
        targets.append(dict(at=pos-1, target=enc.ids[j], token=s, role=role, whole=whole))
    if direct:
        assert len(targets) == 1 and targets[0]["role"] == "direct_answer", (name, r["id"], targets)
    else:
        assert {"mid_result", "final_result"} <= {t["role"] for t in targets}
    # The final scored token is never needed as input. BOS is added by rlt_steps.
    stop = targets[-1]["at"]+1-int(bos)
    return dict(id=r["id"], mode=mode, mid=r["mid"], final=r["final"], text=text,
                ids=enc.ids[:stop], targets=targets)


def load(name, path):
    if name.startswith(("inkling","tml","dory")):
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(path)
        if name.startswith("dory"):
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
        else:
            from inkling_batch import PackedPrompt
            model = PackedPrompt(path)
    else:
        tk = Tokenizer.from_file(str(path/"tokenizer.json"))
        if name.startswith("parcae"):
            from parcae_prefill import ParcaePrefill
            model = ParcaePrefill(path)
        else:
            from run import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(path, device="cuda", dtype=torch.bfloat16).eval()
    return model, tk


def dory_steps(model, rows, depth, pad):
    seqs = [r["ids"] for r in rows]
    n = max(map(len,seqs))
    ids = torch.tensor([s+[pad]*(n-len(s)) for s in seqs], device="cuda")
    for d in range(1, depth+1):
        model.model.config.n_recurrent_loops = d
        z = model(input_ids=ids, use_cache=False).logits
        yield torch.cat([v[:len(s)] for v,s in zip(z,seqs)]).float(), None


def score(rows, steps, bos, depth, rng):
    targets = [t for r in rows for t in r["targets"]]
    positions = []
    offset = 0
    for r in rows:
        positions.extend(offset+t["at"] for t in r["targets"])
        offset += len(r["ids"])+int(bos)
    ix = torch.tensor(positions, device="cuda")
    gold = torch.tensor([t["target"] for t in targets], device="cuda")[:,None]
    ids, probs, ents = [], [], []
    for d,(full,_) in enumerate(steps,1):
        z = full[ix]
        assert full.shape[0] == offset
        p = z.softmax(-1)
        ids.append(z.argmax(-1))
        probs.append(p.gather(1,gold)[:,0])
        if d in (1, depth):
            ents.append(torch.special.entr(p).sum(-1))
            sample = torch.multinomial(p, 1, generator=rng)[:,0]
            if d == 1:
                start, draw = p, sample
            else:
                endpoint = torch.stack([(p*start).sum(-1), (p-start).abs().sum(-1)/2,
                                        ents[0], ents[1]], dim=1).tolist()
                sampled = torch.stack([draw,sample],dim=1).tolist()
    paths = torch.stack(ids,dim=1).tolist()
    goldp = torch.stack(probs,dim=1).tolist()
    for t,path,prob,draws,metrics in zip(targets,paths,goldp,sampled,endpoint,strict=True):
        t.update(top=path, target_p=prob, draws=draws, collision=metrics[0], tv=metrics[1],
                 entropy1=metrics[2], entropyR=metrics[3])


@torch.inference_mode()
def run(name, path, batch, with_rollout=False, *, loaded=None, out=None):
    path = path or (Path("/tmp/lk_parcae") if name.startswith("parcae") else
                    Path("/dev/shm/siqizhu4-loopstudy/inkling-2-mini") if name=="inkling-2-mini" else
                    ROOT.parent.parent/"models"/name)
    model,tk = loaded if loaded is not None else load(name,path)
    bos = name.startswith(("parcae", "huginn"))
    depth = DEPTH[name]
    rng = torch.Generator(device="cuda").manual_seed(230819)
    decode = getattr(tk,"backend_tokenizer",tk).decode
    data = list(records())
    assert len(data) == len({r["id"] for r in data}) == 264
    if out is None:
        out = input_dir(name)
    dest = out/(name+".jsonl.gz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    vocab = {}
    with gzip.open(dest.with_suffix(".tmp"), "wt", compresslevel=2) as f:
        for mode in ("direct", "worked"):
            inputs = [prepare(r,mode,name,tk,bos) for r in data]
            for i in range(0,len(inputs),batch):
                rows = inputs[i:i+batch]
                if name.startswith(("inkling", "tml")):
                    steps = ink_steps(model, rows, depth, tk.eos_token_id, i==0, all_positions=True)
                elif name.startswith("dory"):
                    steps = dory_steps(model,rows,depth,tk.eos_token_id)
                else:
                    steps = rlt_steps(model,rows,depth,bos,all_positions=True)
                score(rows, steps, bos, depth, rng)
                for r in rows:
                    for t in r["targets"]:
                        for k in t["top"]:
                            if k not in vocab:
                                vocab[k] = decode([k], skip_special_tokens=False)
                    f.write(json.dumps(r,allow_nan=False)+"\n")
                if i % (batch*8) == 0:
                    print(mode, i, len(inputs), flush=True)
    (out/(name+"_tokens.json")).write_text(json.dumps(vocab,ensure_ascii=False))
    dest.with_suffix(".tmp").replace(dest)
    if with_rollout:
        from token_rollout import run as rollout
        rollout(name,path,4,loaded=(model,tk))
        from token_suffix_check import run as check
        check(name,path,batch,loaded=(model,tk))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model",choices=DEPTH)
    p.add_argument("--weights",type=Path)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--with-rollout",action="store_true")
    a = p.parse_args()
    run(a.model,a.weights,a.batch,a.with_rollout)
