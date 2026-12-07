"""Experiments 1, 2 and 4 of LOOP_ROLES_PROTOCOL_zh.md: every loop at the direct-answer position.

Pass A reads the prompt: the answer position and every question position, plus the answer-position
state. Pass B writes the answer with k loops at every position, for every k up to K (greedy tree).
Pass C scores each candidate number c by P_k(c), its tokens followed by a non-digit token.
Pass D stores the model's own representation of every number 0-999 for the probes.
"""
import argparse
import gzip
import json
from collections import defaultdict

import numpy as np
import torch

from loop_roles_data import ROOT, answer_tokens, load_items
from loop_roles_engine import Engine
from token_positions import prompt_text

import os
DEST = ROOT/os.environ.get("LR_DEST","results/loop_roles")
MAX_TOKENS = 6


def build(e):
    rows = []
    for idx, r in enumerate(load_items()):
        prompt = prompt_text(r["question"], "direct", e.name, e.tk)
        enc = e.backend.encode(prompt+r["values"][-1], add_special_tokens=False)
        prefix, _ = answer_tokens(e.backend, prompt, r["values"][-1])
        left = prompt.index(r["question"])
        right = left+len(r["question"])
        offsets = enc.offsets[:len(prefix)]
        # Position p predicts token p+1; keep positions whose next token lies inside the question.
        qpos = [p for p in range(len(prefix)-1) if left <= offsets[p+1][0] and offsets[p+1][1] <= right]
        cands = {}
        for c in dict.fromkeys(r["values"]+r["numbers"]):
            pfx, ids = answer_tokens(e.backend, prompt, c)
            if pfx == prefix:
                cands[c] = ids
        rows.append(dict(**r, index=idx, seed=1301+idx, prompt=prompt, ids=prefix, qpos=qpos, cands=cands))
    return rows


def batches(rows, size):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    for s in range(0, len(order), size):
        yield [rows[i] for i in order[s:s+size]]


def pass_a(e, rows, batch, out):
    K = e.K
    states = None
    q = defaultdict(list)
    recs = {}
    for chunk in batches(rows, batch):
        seqs = [r["ids"] for r in chunk]
        read = [r["qpos"]+[len(r["ids"])-1] for r in chunk]
        truth = [torch.tensor([r["ids"][p+1] for p in r["qpos"]], device="cuda") for r in chunk]
        first = [torch.tensor([c[0] for c in r["cands"].values()], device="cuda") for r in chunk]
        per = [defaultdict(list) for _ in chunk]
        qa = [defaultdict(list) for _ in chunk]
        prev_lp = [None]*len(chunk)
        prev_top5 = [None]*len(chunk)
        first_top5 = [None]*len(chunk)
        prev_h = None
        hs = []
        for k, (z, h) in enumerate(e.run(seqs, K, read, [r["seed"] for r in chunk]), 1):
            hs.append(h.to(torch.bfloat16).cpu())
            step = [None]*len(chunk) if prev_h is None else ((h-prev_h).norm(dim=-1)/prev_h.norm(dim=-1)).tolist()
            norm = h.norm(dim=-1).tolist()
            prev_h = h
            for i, zi in enumerate(z):
                lp = zi.log_softmax(-1)
                p = lp.exp()
                top5 = lp.topk(5).indices
                top1 = top5[:, 0]
                ent = -(p*lp).sum(-1)
                if prev_lp[i] is None:
                    kl = torch.full_like(ent, float("nan"))
                    tv = kl
                    inprev = torch.zeros_like(top1, dtype=torch.bool)
                    first_top5[i] = top5
                else:
                    kl = (p*(lp-prev_lp[i])).sum(-1).clamp_min(0)
                    tv = .5*(p-prev_lp[i].exp()).abs().sum(-1)
                    inprev = (prev_top5[i] == top1[:, None]).any(-1)
                infirst = (first_top5[i] == top1[:, None]).any(-1)
                prev_lp[i], prev_top5[i] = lp, top5
                nq = len(chunk[i]["qpos"])
                if nq:
                    qa[i]["top1"].append(top1[:nq].cpu())
                    qa[i]["logp_true"].append(lp[torch.arange(nq), truth[i]].cpu())
                    qa[i]["entropy"].append(ent[:nq].cpu())
                    qa[i]["kl"].append(kl[:nq].cpu())
                    qa[i]["in_prev_top5"].append(inprev[:nq].cpu())
                    qa[i]["in_first_top5"].append(infirst[:nq].cpu())
                a = lp[-1]
                t10 = a.topk(10)
                cf = a[first[i]]
                rank = (a[None, :] > cf[:, None]).sum(-1)+1
                d = per[i]
                d["top10"].append(t10.indices.tolist())
                d["logp10"].append([round(x, 5) for x in t10.values.tolist()])
                d["entropy"].append(float(ent[-1]))
                d["kl"].append(None if k == 1 else float(kl[-1]))
                d["tv"].append(None if k == 1 else float(tv[-1]))
                d["top1_in_prev_top5"].append(bool(inprev[-1]))
                d["top1_in_first_top5"].append(bool(infirst[-1]))
                d["cand_first_logp"].append([round(x, 5) for x in cf.tolist()])
                d["cand_first_rank"].append(rank.tolist())
                d["state_step"].append(step[i])
                d["state_norm"].append(norm[i])
        hs = torch.stack(hs, 1)
        if states is None:
            states = np.zeros((len(rows), K, hs.shape[-1]), dtype=np.int16)
        for i, r in enumerate(chunk):
            states[r["index"]] = hs[i].view(torch.int16).numpy()
            recs[r["key"]] = dict(per[i])
            for name, v in qa[i].items():
                q[name].append(torch.stack(v, 1).numpy())
            if qa[i]:
                q["item"].append(np.full(len(r["qpos"]), r["index"]))
                q["pos"].append(np.asarray(r["qpos"]))
        print("A", len(recs), len(rows), flush=True)
    np.save(out/"states.npy", states)
    np.savez_compressed(out/"question.npz", **{k: np.concatenate(v) for k, v in q.items()})
    return recs


def pass_b(e, rows, batch, first_tokens):
    """Greedy answers written with k loops at every position, for k = 1..K."""
    K = e.K
    # paths[key][k] = generated token list; done[key][k] = finished.
    paths = {r["key"]: {k: [first_tokens[r["key"]][k-1]] for k in range(1, K+1)} for r in rows}
    state = {r["key"]: {} for r in rows}
    for r in rows:
        for k, toks in paths[r["key"]].items():
            if not bool(e.first_digit[toks[0]]):
                state[r["key"]][k] = "nonnumeric"
    by_key = {r["key"]: r for r in rows}
    for step in range(1, MAX_TOKENS+1):
        groups = defaultdict(list)
        for key, ks in paths.items():
            for k, toks in ks.items():
                if k not in state[key]:
                    groups[key, tuple(toks)].append(k)
        if not groups:
            break
        work = sorted(groups.items(), key=lambda kv: len(by_key[kv[0][0]]["ids"]))
        for s in range(0, len(work), batch):
            chunk = work[s:s+batch]
            seqs = [by_key[key]["ids"]+list(toks) for (key, toks), _ in chunk]
            kmax = max(max(ks) for _, ks in chunk)
            read = [[len(x)-1] for x in seqs]
            nxt = [{} for _ in chunk]
            for k, (z, _) in enumerate(e.run(seqs, kmax, read, [by_key[key]["seed"] for (key, _), _ in chunk]), 1):
                for i, ((key, toks), ks) in enumerate(chunk):
                    if k in ks:
                        nxt[i][k] = int(z[i][0].argmax())
            for i, ((key, toks), ks) in enumerate(chunk):
                for k in ks:
                    t = nxt[i][k]
                    if not bool(e.digit_start[t]) if t < len(e.digit_start) else True:
                        state[key][k] = "done"
                        paths[key][k] = list(toks)+[t]
                    elif step == MAX_TOKENS:
                        state[key][k] = "truncated"
                        paths[key][k] = list(toks)+[t]
                    else:
                        paths[key][k] = list(toks)+[t]
        print("B", step, len(groups), flush=True)
    out = {}
    for key, ks in paths.items():
        res = []
        for k in range(1, K+1):
            toks = ks[k]
            how = state[key][k]
            body = toks[:1] if how == "nonnumeric" else toks[:-1] if how == "done" else toks
            text = e.backend.decode(body).strip()
            digits = ""
            for ch in text:
                if not ch.isdigit():
                    break
                digits += ch
            res.append(dict(answer=digits or None, text=e.backend.decode(toks), how=how))
        out[key] = res
    return out


def pass_c(e, rows, batch):
    """log P_k(c) for every candidate: its tokens, then a token that does not start with a digit."""
    K = e.K
    work = [(r, c, ids) for r in rows for c, ids in r["cands"].items()]
    work.sort(key=lambda w: len(w[0]["ids"])+len(w[2]))
    out = defaultdict(dict)
    stop = ~e.digit_start
    for s in range(0, len(work), batch):
        chunk = work[s:s+batch]
        seqs = [r["ids"]+ids for r, c, ids in chunk]
        read = [list(range(len(r["ids"])-1, len(r["ids"])+len(ids))) for r, c, ids in chunk]
        logs = [[] for _ in chunk]
        for k, (z, _) in enumerate(e.run(seqs, K, read, [r["seed"] for r, _, _ in chunk]), 1):
            for i, (r, c, ids) in enumerate(chunk):
                lp = z[i].log_softmax(-1)
                V = min(lp.shape[-1], len(stop))
                tok = lp[torch.arange(len(ids)), torch.tensor(ids, device="cuda")].sum()
                end = torch.logsumexp(lp[-1, :V][stop[:V]], 0)
                logs[i].append(round(float(tok+end), 5))
        for i, (r, c, ids) in enumerate(chunk):
            out[r["key"]][c] = logs[i]
        if s//batch % 20 == 0:
            print("C", s, len(work), flush=True)
    return out


def pass_d(e, batch, out):
    """State at the last token of w in 'The number is w', after loop R, for w = 0..999."""
    seqs = []
    for w in range(1000):
        pfx, ids = answer_tokens(e.backend, "The number is ", str(w))
        seqs.append(pfx+ids)
    reps = []
    for s in range(0, 1000, batch):
        chunk = seqs[s:s+batch]
        for k, (z, h) in enumerate(e.run(chunk, e.R, [[len(x)-1] for x in chunk], [99991+s+i for i in range(len(chunk))]), 1):
            if k == e.R:
                reps.append(h.to(torch.bfloat16).cpu())
    reps = torch.cat(reps)
    np.save(out/"numreps.npy", reps.view(torch.int16).numpy())


def main(a):
    e = Engine(a.model)
    out = DEST/a.model
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        rows = build(e)
        if a.limit:
            rows = rows[:a.limit]
        meta = dict(model=a.model, R=e.R, K=e.K, items=len(rows), batch=a.batch,
                    skipped_candidates={r["key"]: sorted(set(r["values"]+r["numbers"])-set(r["cands"])) for r in rows
                                        if set(r["values"]+r["numbers"])-set(r["cands"])})
        (out/"meta.json").write_text(json.dumps(meta, indent=1))
        if not (out/"answer_pos.json.gz").exists():
            recs = pass_a(e, rows, a.batch, out)
            with gzip.open(out/"answer_pos.json.gz", "wt") as f:
                json.dump(recs, f)
        recs = json.load(gzip.open(out/"answer_pos.json.gz", "rt"))
        if not (out/"greedy.json.gz").exists():
            first = {k: [v[0] for v in d["top10"]] for k, d in recs.items()}
            greedy = pass_b(e, rows, a.batch, first)
            with gzip.open(out/"greedy.json.gz", "wt") as f:
                json.dump(greedy, f)
        if not (out/"cands.json.gz").exists():
            cands = pass_c(e, rows, a.batch)
            with gzip.open(out/"cands.json.gz", "wt") as f:
                json.dump(cands, f)
        if not (out/"numreps.npy").exists():
            pass_d(e, a.batch, out)
        if a.verify:
            verify(e, rows, out)


def verify(e, rows, out):
    """Plain sequential greedy decoding at R loops for 16 items agrees with pass B."""
    greedy = json.load(gzip.open(out/"greedy.json.gz", "rt"))
    agree = 0
    for r in rows[:16]:
        toks = []
        for _ in range(MAX_TOKENS):
            seq = r["ids"]+toks
            z = [zz[0][0] for zz, _ in e.run([seq], e.R, [[len(seq)-1]], [r["seed"]])][-1]
            t = int(z.argmax())
            ok = e.first_digit[t] if not toks else e.digit_start[t]
            if not bool(ok):
                break
            toks.append(t)
        text = e.backend.decode(toks).strip()
        digits = "".join(ch for ch in text[:len(text)] if ch.isdigit()) if toks else None
        agree += (digits or None) == greedy[r["key"]][e.R-1]["answer"]
    print("verify greedy at R:", agree, "/ 16", flush=True)
    (out/"verify.json").write_text(json.dumps(dict(greedy_R_agree=f"{agree}/16")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    main(ap.parse_args())
