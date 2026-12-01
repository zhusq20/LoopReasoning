"""Experiment 3 of LOOP_ROLES_PROTOCOL_zh.md: push the answer-position state from a toward a' on loop k.

Eligible items: the answer written with R loops is correct, the protocol replacement exists, and the
first answer token of a' differs from that of a. alpha is fixed on the dev split before any test run.
"""
import argparse
import gzip
import json

import torch

from loop_roles import DEST, MAX_TOKENS, build
from loop_roles_data import answer_tokens, replacement
from loop_roles_engine import Engine

# Protocol grid {0.25, 0.5, 1, 2}, extended downward after the manipulation check failed on Inkling
# (pushes along a local exit gradient only stay in the linear regime when small). Same rule for all models.
ALPHAS = (0.03, 0.06, 0.125, 0.25, 0.5, 1.0, 2.0)


def k_grid(e):
    if e.R <= 8:
        return list(range(1, e.R+1))
    return [k for k in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32) if k <= e.R]


def head_rows(e):
    m = e.model
    if e.family == "ink":
        return m.lm.lm_head.weight
    if e.name.startswith("parcae"):
        return m.m.lm_head.weight
    return m.lm_head.weight


def word_direction(e, tok_a, tok_b, d):
    w = head_rows(e)
    u = (w[tok_b]-w[tok_a]).float()
    if u.shape[0] == d:
        return u
    # Inkling's loop state holds several block-boundary residuals; the last block is the pass output.
    v = torch.zeros(d, device=u.device)
    v[-u.shape[0]:] = u
    return v


def greedy(e, conds, batch):
    """conds: dicts with ids, seed, k, vec. Returns the answer written with R loops under each push."""
    R = e.R
    toks = [[] for _ in conds]
    status = [None]*len(conds)
    for step in range(MAX_TOKENS):
        live = [i for i in range(len(conds)) if status[i] is None]
        if not live:
            break
        for s in range(0, len(live), batch):
            idx = live[s:s+batch]
            seqs = [conds[i]["ids"]+toks[i] for i in idx]
            steer = {}
            for j, i in enumerate(idx):
                c = conds[i]
                if c["vec"] is not None:
                    steer.setdefault(c["k"], []).append((j, len(c["ids"])-1, c["vec"]))
            z = None
            for k, (zz, _) in enumerate(e.run(seqs, R, [[len(x)-1] for x in seqs], [conds[i]["seed"] for i in idx], steer), 1):
                if k == R:
                    z = zz
            for j, i in enumerate(idx):
                t = int(z[j][0].argmax())
                ok = e.first_digit[t] if step == 0 else e.digit_start[t]
                if t >= len(e.digit_start) or not bool(ok):
                    status[i] = "done" if step else "nonnumeric"
                    if step == 0:
                        toks[i].append(t)
                else:
                    toks[i].append(t)
                    if step == MAX_TOKENS-1:
                        status[i] = "truncated"
    out = []
    for i in range(len(conds)):
        if status[i] == "nonnumeric":
            out.append(None)
            continue
        text = e.backend.decode(toks[i]).strip()
        digits = ""
        for ch in text:
            if not ch.isdigit():
                break
            digits += ch
        out.append(digits or None)
    return out


def exit_top(e, conds, batch):
    """Top-1 token at the exit of loop k right after pushing at loop k (manipulation check)."""
    res = []
    for s in range(0, len(conds), batch):
        chunk = conds[s:s+batch]
        seqs = [c["ids"] for c in chunk]
        steer = {}
        for j, c in enumerate(chunk):
            steer.setdefault(c["k"], []).append((j, len(c["ids"])-1, c["vec"]))
        kmax = max(c["k"] for c in chunk)
        tops = [None]*len(chunk)
        for k, (z, _) in enumerate(e.run(seqs, kmax, [[len(x)-1] for x in seqs], [c["seed"] for c in chunk], steer), 1):
            for j, c in enumerate(chunk):
                if c["k"] == k:
                    tops[j] = int(z[j][0].argmax())
        res.extend(tops)
    return res


def category(ans, r, a2, f2):
    if ans == f2:
        return "used"
    if ans == a2:
        return "copied"
    if ans == r["values"][-1]:
        return "unaffected"
    return "other"


def main(a):
    e = Engine(a.model)
    out = DEST/a.model
    greedy0 = json.load(gzip.open(out/"greedy.json.gz", "rt"))
    with torch.inference_mode():
        rows = [r for r in build(e) if r["key"] in greedy0]
    items = []
    for r in rows:
        rep = replacement(r)
        if rep is None or greedy0[r["key"]][e.R-1]["answer"] != r["values"][-1]:
            continue
        a0, a2, f2 = rep
        p1, ids_a = answer_tokens(e.backend, r["prompt"], a0)
        p2, ids_b = answer_tokens(e.backend, r["prompt"], a2)
        if p1 != r["ids"] or p2 != r["ids"] or ids_a[0] == ids_b[0]:
            continue
        items.append(dict(r=r, a=a0, a2=a2, f2=f2, tok_a=ids_a[0], tok_b=ids_b[0]))
    ks = k_grid(e)
    print("eligible", len(items), "dev", sum(x["r"]["dev"] for x in items), flush=True)
    # Directions: exit gradient at loop k, word difference, seeded random, each at alpha*||h||.
    for x in items:
        r = x["r"]
        x["dirs"] = {}
        for k in ks:
            g, h = e.exit_grad(r["ids"], k, r["seed"], x["tok_a"], x["tok_b"])
            gen = torch.Generator(device="cuda").manual_seed(r["seed"]*100+k)
            rnd = torch.randn(g.shape[0], device="cuda", generator=gen)
            x["dirs"][k] = dict(norm=h.norm(), grad=g/g.norm(),
                                word=(lambda u: u/u.norm())(word_direction(e, x["tok_a"], x["tok_b"], g.shape[0])),
                                random=rnd/rnd.norm())
    with torch.inference_mode():
        alpha_path = out/"alpha.json"
        if not alpha_path.exists():
            dev = [x for x in items if x["r"]["dev"]]
            shares = {}
            for al in ALPHAS:
                conds = [dict(ids=x["r"]["ids"], seed=x["r"]["seed"], k=e.R,
                              vec=al*x["dirs"][e.R]["norm"]*x["dirs"][e.R]["grad"]) for x in dev]
                tops = exit_top(e, conds, a.batch)
                shares[al] = sum(t == x["tok_b"] for t, x in zip(tops, dev))/max(1, len(dev))
            best = max(shares.values())
            chosen = next((al for al in ALPHAS if shares[al] >= 0.5), next(al for al in ALPHAS if shares[al] == best))
            alpha_path.write_text(json.dumps(dict(shares=shares, alpha=chosen, dev_items=len(dev),
                                                  rule="smallest alpha whose loop-R push makes the loop-R exit read a' on >=50% of dev items; if none, the alpha with the highest rate")))
        alpha = json.loads(alpha_path.read_text())["alpha"]
        test = [x for x in items if not x["r"]["dev"]]
        conds, meta = [], []
        for x in test:
            r = x["r"]
            meta.append(dict(key=r["key"], k=None, direction="none", alpha=0.0))
            conds.append(dict(ids=r["ids"], seed=r["seed"], k=1, vec=None))
            for k in ks:
                dd = x["dirs"][k]
                for name in ("grad", "word", "random"):
                    for al in ((alpha,) if name != "grad" else ALPHAS):
                        meta.append(dict(key=r["key"], k=k, direction=name, alpha=al))
                        conds.append(dict(ids=r["ids"], seed=r["seed"], k=k, vec=al*dd["norm"]*dd[name]))
        answers = greedy(e, conds, a.batch)
        by_key = {x["r"]["key"]: x for x in test}
        with gzip.open(out/"steer.jsonl.gz", "wt") as f:
            for m, ans in zip(meta, answers):
                x = by_key[m["key"]]
                f.write(json.dumps(dict(**m, a=x["a"], a2=x["a2"], f2=x["f2"], final=x["r"]["values"][-1],
                                        answer=ans, category=category(ans, x["r"], x["a2"], x["f2"]),
                                        chosen_alpha=m["alpha"] == alpha))+"\n")
        print("steer rows", len(meta), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--batch", type=int, default=16)
    main(ap.parse_args())
