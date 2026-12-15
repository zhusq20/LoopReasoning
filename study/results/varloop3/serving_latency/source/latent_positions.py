"""Record every loop while a frozen model answers a bare GSM8K question in its own words."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from token_positions import DEPTH, ROOT, load, records, ink_steps, rlt_steps
from paper_depths import BASE, VAR

DEST = ROOT / "results/natural_profile"
COUNT = 48
LIMIT = 128
SEED = 4608


def dory_steps(model, rows, depth, pad, verify):
    """Replay the native output layers on each recorded boundary, with the same masks and shapes."""
    base = model.model
    cfg = base.config
    n = max(len(r["ids"]) for r in rows)
    ids = torch.tensor([r["ids"] + [pad] * (n-len(r["ids"])) for r in rows], device="cuda")
    layers = base.layers[-cfg.n_output_layers:]
    boundary = base.layers[cfg.n_input_layers+cfg.n_recurrent_layers-1]
    states, contexts = [], []
    def save_state(module, args, output):
        states.append(output)
    def save_context(module, args, kwargs):
        contexts.append(dict(kwargs))
    hooks = [boundary.register_forward_hook(save_state)]
    hooks += [layer.register_forward_pre_hook(save_context, with_kwargs=True) for layer in layers]
    cfg.n_recurrent_loops = depth
    try:
        final = model(input_ids=ids, use_cache=False).logits
    finally:
        for hook in hooks:
            hook.remove()
    assert len(states) == depth and len(contexts) == len(layers)
    def flatten(t):
        return torch.cat([v[:len(r["ids"])] for v,r in zip(t, rows, strict=True)])
    for i, state in enumerate(states, 1):
        x = state
        for layer, context in zip(layers, contexts, strict=True):
            x = layer(x, **context)
        z = model.lm_head(base.norm(x))
        if verify and i in {1, 2, depth}:
            cfg.n_recurrent_loops = i
            ref = final if i == depth else model(input_ids=ids, use_cache=False).logits
            torch.testing.assert_close(z, ref, atol=0, rtol=0)
        yield flatten(z).float(), flatten(state)


def prompt_for(question, name, tk):
    if name == BASE:
        return question+"\n"
    messages = [dict(role="user",content=question)]
    if name.startswith(("tml","inkling","dory")):
        return tk.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if name.startswith("huginn"):
        # BOS is inserted by rlt_steps, as in the checkpoint's chat template.
        return "<|begin_header|>user<|end_header|>\n\n"+question+"<|end_turn|><|begin_header|>Huginn<|end_header|>\n\n"
    return question+"\n"


def native_steps(name, model, rows, depth, tk, all_positions, verify=False):
    ends = torch.tensor([len(r["ids"]) for r in rows],device="cuda").cumsum(0)-1
    if name.startswith("dory"):
        for z,h in dory_steps(model,rows,depth,tk.eos_token_id,verify):
            yield (z,h) if all_positions else (z[ends],h[ends])
        return
    captured = []
    def observe(states):
        captured.append(torch.cat(states))
    observer = observe if all_positions else None
    if name.startswith(("inkling","tml")):
        steps = ink_steps(model,rows,depth,tk.eos_token_id,verify,observer,all_positions=all_positions)
    else:
        steps = rlt_steps(model,rows,depth,name.startswith(("huginn","parcae")),observer,all_positions=all_positions)
    for z,h in steps:
        yield z, captured.pop() if all_positions else h


def collect(steps, target=None, generator=None, keep=None):
    # Return real boundary vectors, logits summaries, and probabilities for the emitted token.
    fields, saved, log_probs = defaultdict(list), [], []
    previous = None
    for z,h in steps:
        h=h.float()
        if keep is not None:
            saved.append(h[keep].to(torch.bfloat16).view(torch.int16).cpu().numpy())
        lp=z.float().log_softmax(-1)
        top=lp.topk(2).values
        measures=dict(top=z.argmax(-1), top_p=top[:,0].exp(), margin=top[:,0]-top[:,1],
                      entropy=-(lp.exp()*lp).sum(-1), norm=h.norm(dim=-1))
        if target is None:
            log_probs.append(lp)
        else:
            measures["emitted_p"]=lp.gather(1,target[:,None])[:,0].exp()
        if previous is not None:
            absolute=(h-previous).norm(dim=-1)
            measures.update(step=absolute/previous.norm(dim=-1).clamp_min(1e-12),
                            absolute=absolute,cosine=torch.nn.functional.cosine_similarity(h,previous))
        for k,v in measures.items():
            fields[k].append(v.cpu().numpy())
        previous=h
    if target is None:
        target=torch.multinomial(log_probs[-1].exp(),1,generator=generator)[:,0]
        fields["emitted_p"]=[v.gather(1,target[:,None])[:,0].exp().cpu().numpy() for v in log_probs]
    return ({k:np.stack(v,axis=1) for k,v in fields.items()}, target.cpu().tolist(),
            np.stack(saved,axis=1) if saved else None)


def save_npz(path, fields):
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,**fields)
    path.with_suffix(".tmp").replace(path)


def stops_for(tk,backend,path):
    cfg=json.loads((path/"config.json").read_text())
    generation=path/"generation_config.json"
    value=(json.loads(generation.read_text()).get("eos_token_id") if generation.exists() else None)
    if value is None:
        value=cfg.get("eos_token_id",cfg.get("text_config",{}).get("eos_token_id"))
    stop=set(value if isinstance(value,list) else [value])
    stop.update(backend.token_to_id(t) for t in
                ("<|endoftext|>","<|end_text|>","<|end_turn|>","<|eos|>","<|return|>"))
    stop.add(getattr(tk,"eos_token_id",None))
    return sorted(v for v in stop if v is not None)


def generate(name, model, tk, rows, stops, path, batch_no):
    backend=getattr(tk,"backend_tokenizer",tk)
    rng=torch.Generator(device="cuda").manual_seed(81031+batch_no)
    active=rows.copy()
    fields=defaultdict(list)
    for step in range(LIMIT):
        if not active:
            break
        stats,draw,_=collect(native_steps(name,model,active,DEPTH[name],tk,False),generator=rng)
        stats.update(qid=np.array([r["id"] for r in active]),pos=np.full(len(active),step),emitted=np.array(draw))
        for k,v in stats.items():
            fields[k].append(v)
        remaining=[]
        for r,t in zip(active,draw,strict=True):
            r["ids"].append(t)
            if t not in stops:
                remaining.append(r)
        active=remaining
    save_npz(path/"online.npz",{k:np.concatenate(v) for k,v in fields.items()})
    for r in rows:
        out=r["ids"][r["prompt_len"]:]
        r.update(text=backend.decode(out,skip_special_tokens=False),stopped=out[-1] in stops,
                 pieces=[backend.decode([t],skip_special_tokens=False) for t in out],stop_ids=stops)
    tmp=path/"responses.tmp"
    tmp.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    tmp.replace(path/"responses.jsonl")


def replay(name, model, tk, rows, path, verify):
    # Same self-generated IDs. The entire sequence can be evaluated in one causal forward pass.
    from natural_roles import label
    backend=getattr(tk,"backend_tokenizer",tk)
    bos=int(name.startswith(("parcae","huginn")))
    offset=0
    fields=defaultdict(list)
    read=[]
    for r in rows:
        r=r.copy()
        r["ids"]=r["ids"].copy()
        roles=label(r,backend,bos)
        for at,pos,token,role,channel in roles:
            read.append(offset+at)
            for k,v in (("qid",r["id"]),("pos",pos),("emitted",token),("role",role),("channel",channel)):
                fields[k].append(v)
        offset += bos+len(r["ids"])-1
    rows=[dict(ids=r["ids"][:-1]) for r in rows]
    ix=torch.tensor(read,device="cuda")
    targets=torch.tensor(fields["emitted"],device="cuda")
    # Preserve up to four full-vector trajectories per question and role for PCA.
    groups=defaultdict(list)
    for i,(qid,role) in enumerate(zip(fields["qid"],fields["role"],strict=True)):
        groups[qid,role].append(i)
    keep=[]
    for key,idx in groups.items():
        rng=random.Random(str((SEED,*key)))
        keep.extend(rng.sample(idx,min(4,len(idx))))
    keep=np.asarray(sorted(keep))
    if verify and name.startswith(("dory","tml","inkling")):
        for _ in native_steps(name,model,rows,DEPTH[name],tk,True,True):
            pass
    from natural_layers import LayerMovement
    def selected():
        for z,h in native_steps(name,model,rows,32,tk,True):
            yield z[ix],h[ix]
    with LayerMovement(name,model,rows,ix) as layers:
        stats,_,states=collect(selected(),targets,keep=torch.tensor(keep,device="cuda"))
    layers.save(path/"layers.npz")
    save_npz(path/"replay.npz",{**fields,**stats,"keep":keep})
    with (path/"states.tmp").open("wb") as f:
        np.save(f,states)
    (path/"states.tmp").replace(path/"states.npy")


@torch.inference_mode()
def run(a, *, loaded=None, out=DEST):
    if out == DEST and a.model == VAR:
        out = DEST.parent / "varloop3/natural_profile"
    model,tk=loaded if loaded is not None else load(a.model,a.weights)
    backend=getattr(tk,"backend_tokenizer",tk)
    stops=stops_for(tk,backend,a.weights)
    samples=random.Random(SEED).sample(list(records()),COUNT)
    for j in range(0,COUNT,a.batch):
        batch_no=j//a.batch
        path=out/a.model/f"batch_{batch_no:02d}"
        path.mkdir(parents=True,exist_ok=True)
        if not (path/"responses.jsonl").exists():
            rows=[]
            for ex in samples[j:j+a.batch]:
                prompt=prompt_for(ex["question"],a.model,tk)
                ids=backend.encode(prompt,add_special_tokens=False).ids
                rows.append(dict(id=ex["id"],question=ex["question"],mid=ex["mid"],final=ex["final"],
                                 prompt=prompt,prompt_len=len(ids),ids=ids))
            generate(a.model,model,tk,rows,stops,path,batch_no)
            print("generated",batch_no,flush=True)
        if a.phase=="both" and (not (path/"states.npy").exists() or not (path/"layers.npz").exists()):
            rows=[json.loads(s) for s in (path/"responses.jsonl").read_text().splitlines()]
            replay(a.model,model,tk,rows,path,batch_no==0)
            print("profiled",batch_no,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=DEPTH)
    ap.add_argument("--weights",type=Path,required=True)
    ap.add_argument("--batch",type=int,default=8)
    ap.add_argument("--phase",choices=("generate","both"),default="both")
    run(ap.parse_args())
