"""Follow-up to experiment 3: push where the hidden step is formed, not only at the answer position.

twohop: MQuAKE two-hop questions (pre-edit facts). Push the subject's last token, or the answer position,
from the bridge entity b toward the bridge b' of a paired question with the same two relations. Success:
the answer names the paired question's answer.
math: two-step GSM8K/SVAMP items whose first-step operands are all written as digits. Push the position
right after the last of those operands from intermediate a toward a'. Success: the answer equals f(a').

Directions, each scaled to alpha*||h||: the exit gradient of log p(b') - log p(b) at that position and
loop (lens direction), the output-embedding difference (word), the real state difference to the paired
question at the same position and loop (twohop only), and a seeded random direction. Patching replaces
the state with the paired question's state (twohop only). alpha is chosen on dev items by the
manipulation rule; every alpha in the grid is also run on test items and reported.
"""
import argparse
import gzip
import hashlib
import json
import random
import re
from collections import defaultdict

import torch

from loop_roles import DEST, build
from loop_roles_data import ROOT, replacement
from loop_roles_engine import Engine
from loop_steer import word_direction

ALPHAS = (0.03, 0.06, 0.125, 0.25, 0.5, 1.0, 2.0)
REPORT = (0.25, 0.5, 1.0, 2.0)
MQUAKE = ROOT.parent.parent/"LoopKnowledge/data/mquake/MQuAKE-CF-3k-v2.json"
import os
CAP = int(os.environ.get("STEER2_CAP", 150))


def k_grid(e):
    return list(range(1, e.R+1)) if e.R <= 8 else [1, 2, 4, 8, 16, 32]


def dev(key):
    return int(hashlib.sha256(key.encode()).hexdigest(), 16)/2**256 < 0.2


def twohop_prompt(question, name, tk):
    content = question+"\nGive only the short answer."
    if name != "inkling-2-mini-base" and name.startswith(("tml", "inkling")):
        return tk.apply_chat_template([dict(role="user", content=content)], tokenize=False,
                                      reasoning_effort="none")+"<|message_model|><|content_text|>The answer is"
    if name.startswith("dory"):
        return tk.apply_chat_template([dict(role="user", content=content)], tokenize=False,
                                      enable_thinking=False, add_generation_prompt=True)+"\nThe answer is"
    return content+"\nThe answer is"


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def mentions(text, names):
    t = " "+" ".join(norm(text))+" "
    return any(n and (" "+" ".join(norm(n))+" ") in t for n in names)


def token_end(offsets, char_end):
    return next(i for i, (a, b) in enumerate(offsets) if b >= char_end and b > a)


def twohop_items(e, source=MQUAKE):
    with source.open() as stream:
        data = json.load(stream)
    rows = []
    for c in data:
        tri = c["orig"]["triples_labeled"]
        if len(tri) != 2:
            continue
        q = c["questions"][0]
        subj, bridge, final = tri[0][0], tri[0][2], c["answer"]
        if subj not in q or bridge.lower() in q.lower():
            continue
        rel = tuple(t[1] for t in c["orig"]["triples"])
        prompt = twohop_prompt(q, e.name, e.tk)
        enc = e.backend.encode(prompt, add_special_tokens=False)
        start = prompt.index(q)+q.rindex(subj)+len(subj)
        lo = start-len(subj)
        span = [i for i, (x, y) in enumerate(enc.offsets) if y > lo and x < start and y > x]
        rows.append(dict(key=f"MQuAKE:{c['case_id']}", question=q, subject=subj, bridge=bridge, final=final, pos_span=span,
                         aliases=[x for x in [final]+c["answer_alias"] if len(re.sub(r"[^A-Za-z0-9]", "", x)) >= 3], rel=rel, ids=enc.ids, prompt=prompt,
                         pos_subject=token_end(enc.offsets, start), pos_answer=len(enc.ids)-1,
                         bridge_tok=e.backend.encode(" "+bridge, add_special_tokens=False).ids[0],
                         seed=7000+c["case_id"], dev=dev(f"MQuAKE:{c['case_id']}")))
    by_rel = defaultdict(list)
    for r in rows:
        by_rel[r["rel"]].append(r)
    out = []
    for r in rows:
        rng = random.Random(r["key"])
        donors = [d for d in by_rel[r["rel"]] if d["bridge"] != r["bridge"] and d["bridge_tok"] != r["bridge_tok"]
                  and not mentions(d["final"], r["aliases"]) and not mentions(r["final"], d["aliases"])]
        if donors:
            r["donor"] = rng.choice(donors)["key"]
            out.append(r)
    return out


def math_items(e):
    rows = []
    for r in build(e):
        if r["steps"] != 2:
            continue
        rep = replacement(r)
        if rep is None:
            continue
        ops = re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])", r["exprs"][0])
        q = r["question"]
        ends = []
        for o in ops:
            m = re.search(rf"(?<![\d.,]){re.escape(o)}(?![\d.,]\d)", q)
            if m is None:
                break
            ends.append(m.end())
        if len(ends) != len(ops) or not ops:
            continue
        enc = e.backend.encode(r["prompt"], add_special_tokens=False)
        start = r["prompt"].index(q)+max(ends)
        if enc.ids[:len(r["ids"])] != r["ids"]:
            continue
        a, a2, f2 = rep
        ta = e.backend.encode(r["prompt"]+a, add_special_tokens=False).ids[len(r["ids"])]
        tb = e.backend.encode(r["prompt"]+a2, add_special_tokens=False).ids[len(r["ids"])]
        if ta == tb:
            continue
        rows.append(dict(key=r["key"], ids=r["ids"], prompt=r["prompt"], seed=r["seed"], dev=r["dev"],
                         pos_operand=token_end(enc.offsets, start), a=a, a2=a2, f2=f2, final=r["values"][-1],
                         tok_a=ta, tok_b=tb))
    return rows


def greedy(e, conds, batch, max_tokens, stop_text):
    """Answer written with R loops at every position, under each condition's pushes."""
    toks = [[] for _ in conds]
    live = list(range(len(conds)))
    for step in range(max_tokens):
        if not live:
            break
        nxt = []
        for s in range(0, len(live), batch):
            idx = live[s:s+batch]
            seqs = [conds[i]["ids"]+toks[i] for i in idx]
            steer = defaultdict(list)
            for j, i in enumerate(idx):
                for k, p, vec, *mode in conds[i]["pushes"]:
                    steer[k].append((j, p, vec, *mode))
            z = None
            for k, (zz, _) in enumerate(e.run(seqs, e.R, [[len(x)-1] for x in seqs], [conds[i]["seed"] for i in idx], steer), 1):
                if k == e.R:
                    z = zz
            for j, i in enumerate(idx):
                t = int(z[j][0].argmax())
                toks[i].append(t)
                text = e.texts[t] if t < len(e.texts) else ""
                if not stop_text(step, t, text, e.backend.decode(toks[i])):
                    nxt.append(i)
        live = nxt
    return [e.backend.decode(t) for t in toks]


def states_at(e, rows, pos_key, batch):
    """Loop states at a chosen position for every loop up to R: {key: [h_1..h_R]}."""
    out = {}
    for s in range(0, len(rows), batch):
        chunk = rows[s:s+batch]
        hs = [[] for _ in chunk]
        for z, h in e.run([r["ids"] for r in chunk], e.R, [[len(r["ids"])-1] for r in chunk],
                          [r["seed"] for r in chunk], state_at=[r[pos_key] for r in chunk]):
            for j in range(len(chunk)):
                hs[j].append(h[j].clone())
        for r, h in zip(chunk, hs):
            out[r["key"]] = h
    return out


def exit_top_at(e, conds, batch):
    tops = []
    for s in range(0, len(conds), batch):
        chunk = conds[s:s+batch]
        steer = defaultdict(list)
        for j, c in enumerate(chunk):
            steer[c["k"]].append((j, c["pos"], c["vec"]))
        z = None
        for k, (zz, _) in enumerate(e.run([c["ids"] for c in chunk], e.R, [[c["pos"]] for c in chunk],
                                          [c["seed"] for c in chunk], steer), 1):
            if k == e.R:
                z = zz
        tops += [int(x[0].argmax()) for x in z]
    return tops


def run_twohop(e, a, out):
    rows = twohop_items(e)
    by_key = {r["key"]: r for r in rows}
    stop_ids = {e.pad}

    def stop(step, t, text, sofar):
        # A line break ends the answer only after some letter or digit has been written,
        # so ":\nBern" is read as Bern rather than as an empty answer.
        written = re.search(r"[A-Za-z0-9]", sofar) is not None
        return t in stop_ids or (written and ("\n" in text or (step >= 1 and text.strip() in (".", ""))))
    with torch.inference_mode():
        base = greedy(e, [dict(ids=r["ids"], seed=r["seed"], pushes=[]) for r in rows], a.batch, 10, stop)
    ok = [r for r, g in zip(rows, base) if mentions(g, r["aliases"])]
    rng = random.Random(0)
    test = [r for r in ok if not r["dev"]]
    rng.shuffle(test)
    test = test[:CAP]
    devs = [r for r in ok if r["dev"]][:max(8, CAP//4)]
    print("twohop items", len(rows), "correct", len(ok), "dev", len(devs), "test", len(test), flush=True)
    need = {r["donor"] for r in devs+test}
    donors = [by_key[k] for k in need]
    ks = k_grid(e)
    with torch.inference_mode():
        H = {pos: states_at(e, devs+test, pos, a.batch) for pos in ("pos_subject", "pos_answer")}
        D = {pos: states_at(e, donors, pos, a.batch) for pos in ("pos_subject", "pos_answer")}
    dirs = {}
    for r in devs+test:
        d = by_key[r["donor"]]
        for pos in ("pos_subject", "pos_answer"):
            for k in ks:
                g, h = e.exit_grad(r["ids"], k, r["seed"], r["bridge_tok"], d["bridge_tok"], position=r[pos])
                diff = D[pos][d["key"]][k-1]-H[pos][r["key"]][k-1]
                gen = torch.Generator(device="cuda").manual_seed(r["seed"]*100+k)
                rnd = torch.randn(g.shape[0], device="cuda", generator=gen)
                w = word_direction(e, r["bridge_tok"], d["bridge_tok"], g.shape[0])
                dirs[r["key"], pos, k] = dict(norm=h.norm(), lens=g/g.norm(), word=w/w.norm(),
                                              state=diff/diff.norm(), random=rnd/rnd.norm(), patch=diff)
    with torch.inference_mode():
        alpha = {}
        for pos in ("pos_subject", "pos_answer"):
            shares = {}
            for al in ALPHAS:
                conds = [dict(ids=r["ids"], seed=r["seed"], k=e.R, pos=r[pos],
                              vec=al*dirs[r["key"], pos, e.R]["norm"]*dirs[r["key"], pos, e.R]["lens"]) for r in devs]
                tops = exit_top_at(e, conds, a.batch)
                shares[al] = sum(t == by_key[r["donor"]]["bridge_tok"] for t, r in zip(tops, devs))/max(1, len(devs))
            best = max(shares.values())
            chosen = next((al for al in ALPHAS if shares[al] >= 0.5), next(al for al in ALPHAS if shares[al] == best))
            alpha[pos] = dict(shares=shares, alpha=chosen)
        (out/"steer2_twohop_alpha.json").write_text(json.dumps(alpha, indent=1))
        conds, meta = [], []
        for r in test:
            conds.append(dict(ids=r["ids"], seed=r["seed"], pushes=[]))
            meta.append(dict(key=r["key"], pos="none", k=None, direction="none", alpha=0.0))
            for pos in ("pos_subject", "pos_answer"):
                als = sorted(set(REPORT) | {alpha[pos]["alpha"]})
                for k in ks:
                    dd = dirs[r["key"], pos, k]
                    conds.append(dict(ids=r["ids"], seed=r["seed"], pushes=[(k, r[pos], dd["patch"])]))
                    meta.append(dict(key=r["key"], pos=pos, k=k, direction="patch", alpha=None))
                    for name in ("lens", "word", "state", "random"):
                        for al in (als if name == "lens" else [alpha[pos]["alpha"]]):
                            conds.append(dict(ids=r["ids"], seed=r["seed"], pushes=[(k, r[pos], al*dd["norm"]*dd[name])]))
                            meta.append(dict(key=r["key"], pos=pos, k=k, direction=name, alpha=al))
        answers = greedy(e, conds, a.batch, 10, stop)
    with gzip.open(out/"steer2_twohop.jsonl.gz", "wt") as f:
        for m, ans in zip(meta, answers):
            r = by_key[m["key"]]
            d = by_key[r["donor"]]
            cat = ("used" if mentions(ans, d["aliases"]) else "unaffected" if mentions(ans, r["aliases"]) else
                   "bridge" if mentions(ans, [d["bridge"]]) else "other")
            f.write(json.dumps(dict(**m, answer=ans, category=cat, chosen=m["alpha"] == alpha.get(m["pos"], {}).get("alpha"),
                                    bridge=r["bridge"], donor_bridge=d["bridge"], final=r["final"], donor_final=d["final"]))+"\n")
    print("twohop rows", len(meta), flush=True)


def run_math(e, a, out):
    rows = math_items(e)
    greedy0 = json.load(gzip.open(out/"greedy.json.gz", "rt"))
    ok = [r for r in rows if greedy0[r["key"]][e.R-1]["answer"] == r["final"]]
    rng = random.Random(0)
    test = [r for r in ok if not r["dev"]]
    rng.shuffle(test)
    test = test[:CAP]
    devs = [r for r in ok if r["dev"]][:max(8, CAP//4)]
    print("math operand items", len(rows), "correct", len(ok), "dev", len(devs), "test", len(test), flush=True)
    ks = k_grid(e)
    dirs = {}
    for r in devs+test:
        for k in ks:
            g, h = e.exit_grad(r["ids"], k, r["seed"], r["tok_a"], r["tok_b"], position=r["pos_operand"])
            gen = torch.Generator(device="cuda").manual_seed(r["seed"]*100+k)
            rnd = torch.randn(g.shape[0], device="cuda", generator=gen)
            w = word_direction(e, r["tok_a"], r["tok_b"], g.shape[0])
            dirs[r["key"], k] = dict(norm=h.norm(), lens=g/g.norm(), word=w/w.norm(), random=rnd/rnd.norm())

    def stop(step, t, text, sofar):
        if t >= len(e.digit_start):
            return True
        return not bool(e.first_digit[t] if step == 0 else e.digit_start[t])
    with torch.inference_mode():
        shares = {}
        for al in ALPHAS:
            conds = [dict(ids=r["ids"], seed=r["seed"], k=e.R, pos=r["pos_operand"],
                          vec=al*dirs[r["key"], e.R]["norm"]*dirs[r["key"], e.R]["lens"]) for r in devs]
            tops = exit_top_at(e, conds, a.batch)
            shares[al] = sum(t == r["tok_b"] for t, r in zip(tops, devs))/max(1, len(devs))
        best = max(shares.values())
        chosen = next((al for al in ALPHAS if shares[al] >= 0.5), next(al for al in ALPHAS if shares[al] == best))
        (out/"steer2_math_alpha.json").write_text(json.dumps(dict(shares=shares, alpha=chosen), indent=1))
        conds, meta = [], []
        for r in test:
            conds.append(dict(ids=r["ids"], seed=r["seed"], pushes=[]))
            meta.append(dict(key=r["key"], k=None, direction="none", alpha=0.0))
            for k in ks:
                dd = dirs[r["key"], k]
                for name in ("lens", "word", "random"):
                    for al in (sorted(set(REPORT) | {chosen}) if name == "lens" else [chosen]):
                        conds.append(dict(ids=r["ids"], seed=r["seed"], pushes=[(k, r["pos_operand"], al*dd["norm"]*dd[name])]))
                        meta.append(dict(key=r["key"], k=k, direction=name, alpha=al))
        answers = greedy(e, conds, a.batch, 6, stop)
    by_key = {r["key"]: r for r in test}
    with gzip.open(out/"steer2_math.jsonl.gz", "wt") as f:
        for m, ans in zip(meta, answers):
            r = by_key[m["key"]]
            digits = ""
            for ch in ans.strip():
                if not ch.isdigit():
                    break
                digits += ch
            cat = ("used" if digits == r["f2"] else "copied" if digits == r["a2"] else
                   "unaffected" if digits == r["final"] else "other")
            f.write(json.dumps(dict(**m, answer=digits, category=cat, chosen=m["alpha"] == chosen,
                                    a=r["a"], a2=r["a2"], f2=r["f2"], final=r["final"]))+"\n")
    print("math rows", len(meta), flush=True)


def run_span(e, a, out, *, source=MQUAKE, cohort=None):
    """Replace the subject's states with the paired question's, last token or whole name, once or every loop."""
    rows = {r["key"]: r for r in twohop_items(e, source)}
    with gzip.open(cohort or out/"steer2_twohop.jsonl.gz", "rt") as stream:
        base = [json.loads(l) for l in stream]
    test = [rows[m["key"]] for m in base if m["direction"] == "none"]
    donors = {rows[r["donor"]]["key"]: rows[r["donor"]] for r in test}
    ks = k_grid(e)
    states = {}
    with torch.inference_mode():
        dl = list(donors.values())
        for s in range(0, len(dl), a.batch):
            chunk = dl[s:s+a.batch]
            per = [[] for _ in chunk]
            sizes = [len(d["pos_span"]) for d in chunk]
            for z, h in e.run([d["ids"] for d in chunk], e.R, [[len(d["ids"])-1] for d in chunk],
                              [d["seed"] for d in chunk], state_at=[d["pos_span"] for d in chunk]):
                for j, hh in enumerate(h.split(sizes)):
                    per[j].append(hh.clone())
            for d, hs in zip(chunk, per):
                states[d["key"]] = hs
        conds, meta = [], []
        for r in test:
            d = donors[r["donor"]]
            m = min(len(r["pos_span"]), len(d["pos_span"]))
            pairs = list(zip(r["pos_span"][-m:], range(len(d["pos_span"])-m, len(d["pos_span"]))))
            for k in ks:
                for scope in ("last", "span"):
                    use = pairs[-1:] if scope == "last" else pairs
                    for when in ("once", "every"):
                        if scope == "last" and when == "once":
                            continue
                        loops = [k] if when == "once" else list(range(k, e.R+1))
                        pushes = [(j, pr, states[d["key"]][j-1][pd], "set") for j in loops for pr, pd in use]
                        conds.append(dict(ids=r["ids"], seed=r["seed"], pushes=pushes))
                        meta.append(dict(key=r["key"], k=k, scope=scope, when=when, span_tokens=m,
                                         subject_tokens=len(r["pos_span"]), donor_tokens=len(d["pos_span"])))
        stop_ids = {e.pad}

        def stop(step, t, text, sofar):
            written = re.search(r"[A-Za-z0-9]", sofar) is not None
            return t in stop_ids or (written and ("\n" in text or (step >= 1 and text.strip() in (".", ""))))
        answers = greedy(e, conds, a.batch, 10, stop)
    with gzip.open(out/"steer2_span.jsonl.gz", "wt") as f:
        for m, ans in zip(meta, answers):
            r = rows[m["key"]]
            d = donors[r["donor"]]
            cat = ("used" if mentions(ans, d["aliases"]) else "unaffected" if mentions(ans, r["aliases"]) else
                   "bridge" if mentions(ans, [d["bridge"]]) else "empty" if not re.search(r"[A-Za-z0-9]", ans) else "other")
            f.write(json.dumps(dict(**m, answer=ans, category=cat, final=r["final"], donor_final=d["final"]))+"\n")
    print("span rows", len(meta), flush=True)


def main(a):
    e = Engine(a.model)
    out = DEST/a.model
    if a.task == "span":
        if not (out/"steer2_span.jsonl.gz").exists():
            run_span(e, a, out)
        return
    if a.task in ("twohop", "both") and not (out/"steer2_twohop.jsonl.gz").exists():
        run_twohop(e, a, out)
    if a.task in ("math", "both") and not (out/"steer2_math.jsonl.gz").exists():
        run_math(e, a, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--task", default="both", choices=("twohop", "math", "both", "span"))
    ap.add_argument("--batch", type=int, default=16)
    main(ap.parse_args())
