"""First-pass state transfers on matched SVAMP variants. Outputs are open-vocabulary."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer

from arithmetic_pairs import DEST, NUMBER, ROOT

REF = {"parcae-770m":8, "ouro-2.6b":4, "huginn-0125":32, "dory1.0-4b-bf16":2,
       "tml-d24-varloop-research":5}
ARMS = ("clean", "donor", "sham", "crossed", "explicit", "site_donor", "site_sham",
        "prefix_donor", "prefix_sham", "identity")
SOURCES = ("clean", "donor", "sham")


def encode_group(row, tk, name):
    group = {}
    for arm, question in row["prompts"].items():
        content = question + "\nGive only the final number."
        if name.startswith("tml"):
            text = tk.apply_chat_template([dict(role="user",content=content)], tokenize=False,
                                          reasoning_effort="none") + "<|message_model|><|content_text|>"
        elif name.startswith("dory"):
            text = tk.apply_chat_template([dict(role="user",content=content)], tokenize=False,
                                          enable_thinking=False, add_generation_prompt=True) + "\n"
        else:
            text = content + "\n"
        # Huginn encodes the space and following digit as a single token.
        digit_prefix = " " if name == "huginn-0125" else ""
        text += "The answer is" if digit_prefix else "The answer is "
        backend = getattr(tk, "backend_tokenizer", tk)
        enc = backend.encode(text, add_special_tokens=False)
        ids = enc.ids
        digit_ids = []
        for d in range(10):
            ext = backend.encode(text+digit_prefix+str(d), add_special_tokens=False).ids
            if ext[:-1] != ids:
                raise ValueError(f"Unaligned number token: {row['id']} {name} {d}")
            digit_ids.append(ext[-1])
        bos = [0] if name == "parcae-770m" else [huginn_bos()] if name == "huginn-0125" else []
        if arm == "explicit":
            site = None
        else:
            matches = list(NUMBER.finditer(question))
            start = text.index(question) + matches[2].start()
            # Keep the last non-whitespace token before the outer operand, with both inner operands visible.
            positions = [j for j,(a,b) in enumerate(enc.offsets) if 0 < b <= start and text[a:b].strip()]
            site = positions[-1] + len(bos)
            assert enc.offsets[positions[-1]][1] >= text.index(question)+matches[1].end()
        group[arm] = dict(ids=bos + ids, site=site, digits=digit_ids)
    clean = group["clean"]
    for arm in ("donor","sham","crossed"):
        src = group[arm]
        assert src["site"] == clean["site"] and len(src["ids"]) == len(clean["ids"])
        site = clean["site"]
        assert src["ids"][site] == clean["ids"][site], (row["id"], name)
    assert group["crossed"]["ids"][:site+1] == group["donor"]["ids"][:site+1]
    assert group["crossed"]["ids"][site+1:] == clean["ids"][site+1:]
    for arm in ARMS[5:]:
        group[arm] = clean
    return [group[arm] for arm in ARMS]


@cache
def huginn_bos():
    # Same BOS as the checkpoint's native full-prefix runner.
    return json.loads((ROOT.parent.parent/"models/huginn-0125/config.json").read_text())["bos_token_id"]


def transplant(states, groups):
    """Each entry is an unpadded [positions, mutable channels] view."""
    features = []
    for i, group in enumerate(groups):
        views = dict(zip(ARMS, states[i*len(ARMS):(i+1)*len(ARMS)]))
        site = group[0]["site"]
        # At this causal boundary, donor and crossed prompts have the same visible input.
        torch.testing.assert_close(views["donor"][:site+1], views["crossed"][:site+1], atol=0, rtol=0)
        features.append(torch.stack([views[src][site].clone() for src in SOURCES]))
        for source in ("donor","sham"):
            views["site_"+source][site] = views[source][site]
            views["prefix_"+source][:site+1] = views[source][:site+1]
            assert torch.equal(views["site_"+source][site], views[source][site])
        views["identity"][site] = views["clean"][site]
    return torch.stack(features).float().cpu().numpy()


def score(logits, groups):
    logits = logits.float()
    logp = logits.log_softmax(-1)
    keys = torch.tensor([s["digits"] for g in groups for s in g], device=logits.device)
    top = logits.argmax(-1).tolist()
    digit_lp = logp.gather(1, keys).tolist()
    result = []
    for j, group in enumerate(groups):
        arms = {}
        for k, (arm, spec) in enumerate(zip(ARMS, group)):
            idx = j*len(ARMS)+k
            arms[arm] = dict(top_id=top[idx], digit=spec["digits"].index(top[idx]) if top[idx] in spec["digits"] else None,
                             digit_logp=digit_lp[idx])
        result.append(arms)
    return result


def rlt_batch(name, model, groups):
    from run import KVCacheManager
    seqs = [s["ids"] for g in groups for s in g]
    lens = list(map(len, seqs))
    cfg = model.config
    depth = REF[name]
    cache = KVCacheManager(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                           sum(math.ceil(n/16) for n in lens)*depth, 16, depth, device="cuda",
                           dtype=torch.bfloat16, backend="triton", recurrent_layers=getattr(model,"recurrent_kv_layers",None))
    request, positions = [], []
    for i,n in enumerate(lens):
        assert cache.allocate(str(i),n)
        request.extend([str(i)]*n)
        positions.extend(range(n))
    def meta(d):
        return cache._prepare_batch(request,[d]*len(request),positions)
    first = meta(0)
    tokens = torch.tensor([t for seq in seqs for t in seq], device="cuda")
    ends = torch.tensor(lens,device="cuda").cumsum(0)-1
    random_initial = name in ("parcae-770m","huginn-0125")
    torch.cuda.manual_seed(1301)
    h = model.prelude_prepared(tokens,first,cache) if random_initial else model.prelude(tokens)
    width = cfg.n_embd if random_initial else h.shape[-1]
    if random_initial:
        parts = h[:,:width].split(lens)
        for i in range(0,len(parts),len(ARMS)):
            for k, arm in enumerate(ARMS[1:],1):
                if arm != "explicit":
                    parts[i+k].copy_(parts[i])
    scores = {}
    for d in range(1,depth+1):
        h,_ = model.recurrent_prepared(h, first if d==1 else meta(d-1), cache, compute_gate=False)
        if d==1:
            feats = transplant(h[:,:width].split(lens), groups)
        if d in (1,2,depth):
            logits = model.coda_prepared(h, first, cache)[ends] if random_initial else model.coda(h[ends])
            scores[d] = score(logits, groups)
    return scores, feats


def padded(groups, pad):
    seqs = [s["ids"] for g in groups for s in g]
    n = max(map(len,seqs))
    ids = torch.tensor([s+[pad]*(n-len(s)) for s in seqs],device="cuda")
    ends = torch.tensor([len(s)-1 for s in seqs],device="cuda")
    return ids, ends


def ink_batch(model, groups, pad, validate, boundary_checks, truncate_sources=False):
    # Run each arm separately. Changing neighboring routed tokens can change
    # the BF16 expert GEMM shapes even for an untouched prompt in a mixed batch.
    n = max(len(spec["ids"]) for group in groups for spec in group)
    width = model.prelude_blocks*model.config.width
    first = {}
    ends = {}
    inputs = {}
    for k,arm in enumerate(ARMS[:5]):
        seqs = [g[k]["ids"] for g in groups]
        inputs[arm] = torch.tensor([seq+[pad]*(n-len(seq)) for seq in seqs],device="cuda")
        ends[arm] = torch.tensor([len(seq)-1 for seq in seqs],device="cuda")
        h = model.prefill(inputs[arm])
        meta = SimpleNamespace(positions=range(h.shape[0]),graph_variant="first")
        first[arm] = model.recurrent_prepared(h,meta,None)[0]
    # Each arm has the same right-padded shape. The context contains causal masks
    # and relative positions for that shape, independent of token identity.
    shape = (len(groups),n)
    messages = {arm:h.unflatten(0,shape)[:,:,width:-1] for arm,h in first.items()}
    for i,g in enumerate(groups):
        stop = g[0]["site"]+1
        donor = messages["donor"][i,:stop].float()
        delta = donor-messages["crossed"][i,:stop].float()
        boundary_checks.append(dict(prefix_relative=float(delta.norm()/donor.norm()),
                                    site_relative=float(delta[-1].norm()/donor[-1].norm())))
    if truncate_sources:
        # Mechanically remove the entire future suffix in both source conditions.
        # EOS fillers keep matrix shapes and position indices fixed.
        for arm in SOURCES:
            ids = inputs[arm].clone()
            for i,g in enumerate(groups):
                ids[i,g[0]["site"]+1:] = pad
            initial = model.prefill(ids)
            layer = model.recurrent_prepared(initial,meta,None)[0]
            messages[arm] = layer.unflatten(0,shape)[:,:,width:-1]
    feats = torch.stack([torch.stack([messages[src][i,g[0]["site"]] for src in SOURCES])
                         for i,g in enumerate(groups)]).float().cpu().numpy()
    arm_logits = {d:[] for d in (1,2,5)}
    for arm in ARMS:
        baseline = arm if arm in first else "clean"
        h = first[baseline].clone()
        if arm not in first:
            m = h.unflatten(0,shape)[:,:,width:-1]
            src = "clean" if arm=="identity" else arm.split("_")[1]
            for i,g in enumerate(groups):
                site = g[0]["site"]
                region = slice(0,site+1) if arm.startswith("prefix") else site
                source = first["clean"].unflatten(0,shape)[:,:,width:-1] if arm=="identity" else messages[src]
                m[i,region] = source[i,region]
                assert torch.equal(m[i,region],source[i,region])
        for d in range(1,6):
            meta.graph_variant = "first" if d==1 else "later"
            if d>1:
                h = model.recurrent_prepared(h,meta,None)[0]
            if d not in arm_logits:
                continue
            hidden = model.coda_hidden_prepared(h,meta,None).unflatten(0,shape)
            logits = model.lm.logit_softcap(model.lm.lm_head(hidden).float())
            rows = torch.arange(len(groups),device="cuda")
            answer = logits[rows,ends[baseline]]
            arm_logits[d].append(answer)
            if validate and arm=="clean" and d==5:
                model.tm.config.loop_num_passes = d
                ref = model.lm(input_ids=inputs[baseline],use_cache=False).logits[rows,ends[baseline]]
                torch.testing.assert_close(answer,ref,rtol=1e-5,atol=1e-5)
    scores = {d:score(torch.stack(v,dim=1).flatten(0,1),groups) for d,v in arm_logits.items()}
    return scores, feats


def dory_batch(model, groups, pad, validate):
    ids, ends = padded(groups,pad)
    rows = torch.arange(len(ids),device="cuda")
    inner = model.model
    last = inner.layers[inner.config.n_input_layers + inner.config.n_recurrent_layers - 1]
    scores = {}
    for d in (1,2,4):
        calls = []
        def replace_first(module, args, out):
            if not calls:
                calls.append(transplant(out, groups))
            else:
                calls.append(None)
        inner.config.n_recurrent_loops = d
        handle = last.register_forward_hook(replace_first)
        try:
            hidden = inner(input_ids=ids,use_cache=False).last_hidden_state
        finally:
            handle.remove()
        assert len(calls)==d
        logits = model.lm_head(hidden[rows,ends])
        scores[d] = score(logits,groups)
        if validate and d==2:
            ref = model(input_ids=ids,use_cache=False).logits[rows,ends]
            actual = model.lm_head(hidden)[rows,ends]
            torch.testing.assert_close(actual[:5],ref[:5],rtol=1e-5,atol=1e-5)
    return scores, calls[0]


@torch.inference_mode()
def run(name,batch,truncate_sources=False):
    if truncate_sources and not name.startswith("tml"):
        raise ValueError("Suffix-removal sensitivity is implemented for Inkling")
    path = ROOT.parent.parent/"models"/name
    if name.startswith(("tml","dory")):
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(path)
        if name.startswith("tml"):
            from inkling_batch import PackedPrompt
            model = PackedPrompt(path)
        else:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda").eval()
    else:
        from run import AutoModelForCausalLM
        if name=="parcae-770m":
            from parcae_prefill import ParcaePrefill
            path = Path("/tmp/lk_parcae")
            model = ParcaePrefill(path)
        else:
            model = AutoModelForCausalLM.from_pretrained(path,device="cuda",dtype=torch.bfloat16).eval()
        tk = Tokenizer.from_file(str(path/"tokenizer.json"))
    source = DEST/"pairs.jsonl"
    dataset = source.read_bytes()
    rows = list(map(json.loads,dataset.splitlines()))
    encoded = [encode_group(r,tk,name) for r in rows]
    states = []
    boundary_checks = []
    stem = name+"_truncated" if truncate_sources else name
    dest = DEST/(stem+".jsonl")
    with dest.with_suffix(".tmp").open("w") as f:
        for start in range(0,len(rows),batch):
            groups = encoded[start:start+batch]
            if name.startswith("dory"):
                scores, features = dory_batch(model,groups,tk.eos_token_id,start==0)
            elif name.startswith("tml"):
                scores, features = ink_batch(model,groups,tk.eos_token_id,start==0,boundary_checks,truncate_sources)
            else:
                scores, features = rlt_batch(name,model,groups)
            states.append(features.astype(np.float16))
            for j,group in enumerate(groups):
                rec = dict(id=rows[start+j]["id"],site=group[0]["site"],digits=group[0]["digits"],
                           scores={d:s[j] for d,s in scores.items()})
                f.write(json.dumps(rec,allow_nan=False)+"\n")
            print(start+len(groups),len(rows),flush=True)
    dest.with_suffix(".tmp").replace(dest)
    np.save(DEST/(stem+"_sites.npy"),np.concatenate(states))
    if boundary_checks and not truncate_sources:
        assert len(boundary_checks)==len(rows)
        with (DEST/"inkling_prefix_check.csv").open("w") as f:
            writer = csv.DictWriter(f,fieldnames=["id","prefix_relative","site_relative"])
            writer.writeheader()
            writer.writerows(dict(id=r["id"],**diag) for r,diag in zip(rows,boundary_checks))
    revision = (path/".cache/huggingface/download/config.json.metadata")
    meta = dict(model=name,reference=REF[name],batch=batch,pairs_sha256=hashlib.sha256(dataset).hexdigest(),
                checkpoint=revision.read_text().splitlines()[0] if revision.exists() else model.checkpoint,
                engine=subprocess.check_output(["git","-C",str(ROOT.parent/"vllm-rlt"),"rev-parse","HEAD"],text=True).strip(),
                torch=torch.__version__,gpu=torch.cuda.get_device_name(),site_features=list(SOURCES))
    (DEST/(stem+"_meta.json")).write_text(json.dumps(dict(**meta,truncate_sources=truncate_sources),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model",choices=REF)
    parser.add_argument("--batch",type=int,default=2)
    parser.add_argument("--truncate-sources",action="store_true")
    args = parser.parse_args()
    run(args.model,args.batch,args.truncate_sources)
