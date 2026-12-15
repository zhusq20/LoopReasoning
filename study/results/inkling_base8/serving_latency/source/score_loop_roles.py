"""Score experiments 1-4 of LOOP_ROLES_PROTOCOL_zh.md from results/loop_roles/<model>/."""
import gzip
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from loop_roles import build
from loop_roles_engine import DEPTHS, path_of

SRC = Path(__file__).resolve().parent/"results/loop_roles"
OUT = SRC/"summary"
MODELS = ["ouro-1.4b", "ouro-2.6b", "huginn-0125", "parcae-770m", "dory1.0-4b-bf16",
          "tml-d24-varloop-research", "inkling-2-mini"]
BOOT = 2000


def tokenizer(name):
    path = path_of(name)
    if name.startswith(("tml", "inkling", "dory")):
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(path)
        return SimpleNamespace(name=name, tk=tk, backend=tk.backend_tokenizer)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(path/"tokenizer.json"))
    return SimpleNamespace(name=name, tk=tk, backend=tk)


def boot(values, stat=np.mean, seed=0):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    draws = [stat(values[rng.integers(0, len(values), len(values))]) for _ in range(BOOT)]
    return (float(stat(values)), *map(float, np.percentile(draws, [2.5, 97.5])))


def t_dec(seq):
    """First index from which the sequence never changes again (1-based)."""
    t = len(seq)
    while t > 1 and seq[t-2] == seq[-1]:
        t -= 1
    return t


def post_share(tops, kls):
    """Share of consecutive-loop KL that comes after the decision loop (Olszowiec)."""
    t = t_dec(tops)
    total = sum(kls[1:])
    if not total > 0:
        return np.nan
    return sum(kls[t:])/total


def load(name):
    d = SRC/name
    return dict(meta=json.loads((d/"meta.json").read_text()),
                ans=json.load(gzip.open(d/"answer_pos.json.gz", "rt")),
                greedy=json.load(gzip.open(d/"greedy.json.gz", "rt")),
                cands=json.load(gzip.open(d/"cands.json.gz", "rt")),
                q=np.load(d/"question.npz"), dir=d)


def group(r):
    return "2" if r["steps"] == 2 else "3" if r["steps"] == 3 else "4-6"


def exp1(name, D, rows):
    R, K = DEPTHS[name]
    by = {r["key"]: r for r in rows}
    out, trans = {}, []
    tops = {k: [v[0] for v in d["top10"]] for k, d in D["ans"].items()}
    answers = {k: [x["answer"] for x in g] for k, g in D["greedy"].items()}
    keys = [r["key"] for r in rows]
    acc = {k: [answers[key][k-1] == by[key]["values"][-1] for key in keys] for k in range(1, K+1)}
    out["n"] = len(keys)
    for k in sorted({1, R, K}):
        out[f"acc_k{k}"] = boot(acc[k])
    unchanged = [len(set(tops[key][:R])) == 1 for key in keys]
    out["first_token_unchanged_1_to_R"] = boot(unchanged)
    moved = [key for key in keys if tops[key][R-1] != tops[key][0]]
    out["changed_final_in_loop1_top5"] = boot([tops[key][R-1] in D["ans"][key]["top10"][0][:5] for key in moved])
    out["n_changed"] = len(moved)
    for W, tag in ((R, "R"), (K, "K")):
        td = [t_dec(tops[key][:W]) for key in keys]
        out[f"tdec_first_token_eq1_within{tag}"] = boot([t == 1 for t in td])
        out[f"tdec_first_token_mean_within{tag}"] = boot(td)
        ps = [post_share(tops[key][:W], [x or 0.0 for x in D["ans"][key]["kl"][:W]]) for key in keys]
        out[f"post_decision_kl_share_median_within{tag}"] = float(np.nanmedian(ps))
        out[f"post_decision_kl_share_pooled_within{tag}"] = float(
            sum(sum((D["ans"][key]["kl"][j] or 0) for j in range(t_dec(tops[key][:W]), W)) for key in keys) /
            sum(sum((D["ans"][key]["kl"][j] or 0) for j in range(1, W)) for key in keys))
        wd = [t_dec(answers[key][:W]) for key in keys]
        out[f"tdec_answer_eq1_within{tag}"] = boot([t == 1 for t in wd])
        out[f"tdec_answer_mean_within{tag}"] = boot(wd)
    # Learning from Recurrence: top-1 probability and top-10 mass, loop 1 vs loop R.
    c1 = [np.exp(D["ans"][key]["logp10"][R-1][0])-np.exp(D["ans"][key]["logp10"][0][0]) for key in keys]
    c10 = [np.exp(D["ans"][key]["logp10"][R-1]).sum()-np.exp(D["ans"][key]["logp10"][0]).sum() for key in keys]
    out["dC1_median"], out["dC10_median"] = float(np.median(c1)), float(np.median(c10))
    for k in range(2, K+1):
        keep = sum(tops[key][k-1] == tops[key][k-2] for key in keys)
        inprev = sum(tops[key][k-1] != tops[key][k-2] and D["ans"][key]["top1_in_prev_top5"][k-1] for key in keys)
        new = len(keys)-keep-inprev
        a0 = [answers[key][k-2] == by[key]["values"][-1] for key in keys]
        a1 = [answers[key][k-1] == by[key]["values"][-1] for key in keys]
        trans.append(dict(model=name, k=k, keep=keep, switch_in_prev_top5=inprev, switch_new=new,
                          answer_changed=sum(answers[key][k-1] != answers[key][k-2] for key in keys),
                          fix=sum((not x) and y for x, y in zip(a0, a1)), brk=sum(x and not y for x, y in zip(a0, a1)),
                          still_wrong=sum(not x for x in a0),
                          state_step_median=float(np.median([D["ans"][key]["state_step"][k-1] for key in keys])),
                          kl_median=float(np.median([D["ans"][key]["kl"][k-1] for key in keys])),
                          beyond_R=k > R))
    return out, trans


def exp1_question(name, D, rows):
    """The same decision measures at question positions, scored against the real next question token."""
    R, K = DEPTHS[name]
    q = D["q"]
    truth = np.array([rows[i]["ids"][p+1] for i, p in zip(q["item"], q["pos"])])
    top = q["top1"]
    out = {}
    for W, tag in ((R, "R"), (K, "K")):
        td = np.array([t_dec(list(t[:W])) for t in top])
        out[f"tdec_eq1_within{tag}"] = float((td == 1).mean())
        out[f"tdec_mean_within{tag}"] = float(td.mean())
        kl = np.nan_to_num(q["kl"][:, :W].astype(float))
        post = np.array([kl[i, td[i]:W].sum() for i in range(len(td))])
        out[f"post_decision_kl_share_pooled_within{tag}"] = float(post.sum()/kl[:, 1:W].sum())
    out["n_positions"] = int(len(top))
    out["acc_k1"] = float((top[:, 0] == truth).mean())
    out["acc_kR"] = float((top[:, R-1] == truth).mean())
    out["first_token_unchanged_1_to_R"] = float((top[:, :R] == top[:, :1]).all(1).mean())
    trans = []
    for k in range(2, K+1):
        keep = top[:, k-1] == top[:, k-2]
        inprev = (~keep) & q["in_prev_top5"][:, k-1]
        a0, a1 = top[:, k-2] == truth, top[:, k-1] == truth
        trans.append(dict(model=name, k=k, n=len(top), keep=int(keep.sum()), switch_in_prev_top5=int(inprev.sum()),
                          switch_new=int((~keep & ~inprev).sum()), fix=int((~a0 & a1).sum()), brk=int((a0 & ~a1).sum()),
                          beyond_R=k > R))
    return out, trans


def first(seq, pred, upto):
    return next((k for k in range(1, upto+1) if pred(seq[k-1])), None)


def order_event(seq, mids, final, upto):
    """Some intermediate is written at a loop before the final answer is first written (both within upto)."""
    kf = first(seq, lambda s: s == final, upto)
    if kf is None:
        return False
    return any(s in mids for s in seq[:kf-1])


def exp2_native(name, D, rows, perms=2000):
    R, K = DEPTHS[name]
    answers = {k: [x["answer"] for x in g] for k, g in D["greedy"].items()}
    obs = [order_event(answers[r["key"]], set(r["values"][:-1]), r["values"][-1], R) for r in rows]
    # Stratified label permutation: whole intermediate sets move between items of the same dataset,
    # step count and digit length of the last intermediate; each item keeps its own trajectory and final.
    strata = defaultdict(list)
    for i, r in enumerate(rows):
        strata[r["dataset"], r["steps"], len(r["values"][-2])].append(i)
    rng = random.Random(0)
    null = []
    for _ in range(perms):
        labels = [None]*len(rows)
        for idx in strata.values():
            sh = idx[:]
            rng.shuffle(sh)
            for i, j in zip(idx, sh):
                labels[i] = set(rows[j]["values"][:-1])
        null.append(sum(order_event(answers[r["key"]], labels[i]-{r["values"][-1]}, r["values"][-1], R)
                        for i, r in enumerate(rows)))
    # Candidate-ranking version: the most probable candidate number at each loop.
    cand_obs = []
    late_new = 0
    for r in rows:
        c = D["cands"][r["key"]]
        best = [max(c, key=lambda x: c[x][k]) for k in range(K)]
        cand_obs.append(order_event(best, set(r["values"][:-1]), r["values"][-1], R))
        seen = set(answers[r["key"]][:R])
        late_new += any(s in set(r["values"][:-1])-seen for s in answers[r["key"]][R:])
    return dict(order_events=int(sum(obs)), n=len(rows), null_mean=float(np.mean(null)),
                null_95=list(map(float, np.percentile(null, [2.5, 97.5]))),
                p_upper=float((np.sum(np.array(null) >= sum(obs))+1)/(perms+1)),
                cand_order_events=int(sum(cand_obs)), intermediate_first_written_after_R=int(late_new),
                keys=[r["key"] for r, o in zip(rows, obs) if o])


def kernel_ridge_probe(X, Y, groups, cand_idx, gold_idx, lams=(1e-1, 1, 10, 100, 1000)):
    """Five folds grouped by value; lambda chosen by inner grouped CV; choose among candidates by cosine."""
    n = len(X)
    ug = sorted(set(groups))
    rng = random.Random(0)
    rng.shuffle(ug)
    fold_of = {g: i % 5 for i, g in enumerate(ug)}
    folds = np.array([fold_of[g] for g in groups])
    correct = np.zeros(n, dtype=bool)

    def fit_predict(tr, te, lam):
        mu, sd = X[tr].mean(0), X[tr].std(0)+1e-6
        A, B = (X[tr]-mu)/sd, (X[te]-mu)/sd
        ym = Y[tr].mean(0)
        Kt = A @ A.T
        alpha = np.linalg.solve(Kt+lam*len(tr)*np.eye(len(tr)), Y[tr]-ym)
        return B @ (A.T @ alpha)+ym
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        inner = folds[tr]
        best, best_err = None, np.inf
        for lam in lams:
            err = 0
            for g in set(inner):
                a, b = tr[inner != g], tr[inner == g]
                err += ((fit_predict(a, b, lam)-Y[b])**2).sum()
            if err < best_err:
                best, best_err = lam, err
        P = fit_predict(tr, te, best)
        for j, i in enumerate(te):
            C = cand_idx[i]
            reps = REPS[C]
            sims = reps @ P[j]/(np.linalg.norm(reps, axis=1)*np.linalg.norm(P[j])+1e-9)
            correct[i] = C[int(np.argmax(sims))] == gold_idx[i]
    return correct


REPS = None


def digits_of(v):
    return [v % 10, (v//10) % 10 if v >= 10 else 10, (v//100) % 10 if v >= 100 else 10]


def fit_logreg(X, y, lam, ncls=11):
    import torch
    W = torch.zeros(X.shape[1], ncls, requires_grad=True)
    b = torch.zeros(ncls, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X@W+b, y)+lam*(W**2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def digit_probe(Xall, gold, cand_idx, lams=(1e-3, 1e-2, 1e-1), dims=128):
    """Linear read-out of the units, tens and hundreds digit; the candidate with the highest summed
    log-probability is chosen. Five folds grouped by the target value, lambda by inner grouped CV."""
    import torch
    torch.set_num_threads(8)
    n = len(Xall)
    ug = sorted(set(gold.tolist()))
    rng = random.Random(0)
    rng.shuffle(ug)
    fold_of = {g: i % 5 for i, g in enumerate(ug)}
    folds = np.array([fold_of[g] for g in gold])
    Y = torch.tensor([digits_of(int(v)) for v in gold])
    correct = np.zeros(n, dtype=bool)

    def project(tr, te):
        mu, sd = Xall[tr].mean(0), Xall[tr].std(0)+1e-6
        A, B = (Xall[tr]-mu)/sd, (Xall[te]-mu)/sd
        _, _, Vt = np.linalg.svd(A, full_matrices=False)
        P = Vt[:min(dims, len(tr)-1)].T
        return torch.tensor(A@P, dtype=torch.float32), torch.tensor(B@P, dtype=torch.float32)
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        A, B = project(tr, te)
        logp = torch.zeros(len(te), 3, 11)
        inner = folds[tr]
        for h in range(3):
            best, best_loss = None, np.inf
            for lam in lams:
                loss = 0.0
                for g in set(inner):
                    a, b = np.where(inner != g)[0], np.where(inner == g)[0]
                    W, c = fit_logreg(A[a], Y[tr][a, h], lam)
                    loss += torch.nn.functional.cross_entropy(A[b]@W+c, Y[tr][b, h], reduction="sum").item()
                if loss < best_loss:
                    best, best_loss = lam, loss
            W, c = fit_logreg(A, Y[tr][:, h], best)
            logp[:, h] = (B@W+c).log_softmax(-1)
        for j, i in enumerate(te):
            C = cand_idx[i]
            score = [sum(float(logp[j, h, d]) for h, d in enumerate(digits_of(int(v)))) for v in C]
            correct[i] = C[int(np.argmax(score))] == gold[i]
    return correct


def exp2_probe(name, D, rows, loops):
    """Pre-registered ridge probe to the model's own number representation, plus the digit probe and a sanity target."""
    global REPS
    states = np.load(D["dir"]/"states.npy")
    reps = np.load(D["dir"]/"numreps.npy")
    tof = lambda a: (a.astype(np.int32) << 16).view(np.float32)
    REPS = tof(reps)
    REPS = REPS-REPS.mean(0)
    cand_idx = [np.array(sorted({int(v) for v in r["values"]+r["numbers"]})) for r in rows]
    out = []
    targets = [("last_intermediate", [int(r["values"][-2]) for r in rows]),
               ("final", [int(r["values"][-1]) for r in rows]),
               ("first_problem_number", [int(r["numbers"][0]) if r["numbers"] else -1 for r in rows])]
    for target, gold in targets:
        gold = np.array(gold)
        idx = np.where(gold >= 0)[0]
        chance = float(np.mean([1/len(cand_idx[i]) for i in idx]))
        for k in loops:
            X = tof(states[idx, k-1])
            for probe in ("ridge_rep", "digits"):
                if probe == "ridge_rep":
                    c = kernel_ridge_probe(X, REPS[gold[idx]], gold[idx], [cand_idx[i] for i in idx], gold[idx])
                else:
                    c = digit_probe(X, gold[idx], [cand_idx[i] for i in idx])
                per = np.full(len(rows), -1)
                per[idx] = c
                out.append(dict(model=name, probe=probe, target=target, k=k, acc=float(c.mean()), chance=chance,
                                n=len(idx), per_item=per.tolist()))
        print("probe", name, target, flush=True)
    return out


def exp3(name, D, rows):
    path = D["dir"]/"steer.jsonl.gz"
    if not path.exists():
        return []
    rs = [json.loads(l) for l in gzip.open(path, "rt")]
    alpha = json.loads((D["dir"]/"alpha.json").read_text())
    tok = tokenizer(name)
    prompts = {r["key"]: r["prompt"] for r in rows}
    from loop_roles_data import answer_tokens
    first_text = {}
    for r in rs:
        if r["category"] == "other" and r["answer"]:
            key = (r["key"], r["a2"])
            if key not in first_text:
                first_text[key] = tok.backend.decode(answer_tokens(tok.backend, prompts[r["key"]], r["a2"])[1][:1]).strip()
            if r["answer"].startswith(first_text[key]):
                r["category"] = "first_token"
    out = []
    for (k, direction, al), grp in pd.DataFrame(rs).groupby(["k", "direction", "alpha"], dropna=False):
        row = dict(model=name, k=k, direction=direction, alpha=al, chosen=al == alpha["alpha"], n=len(grp))
        for cat in ("used", "copied", "first_token", "unaffected", "other"):
            row[cat] = boot((grp["category"] == cat).values)
        out.append(row)
    return out


def exp4(name, D, rows, native_keys):
    R, K = DEPTHS[name]
    answers = {k: [x["answer"] for x in g] for k, g in D["greedy"].items()}
    out = []
    for g in ("2", "3", "4-6"):
        sub = [r for r in rows if group(r) == g]
        acc = [np.mean([answers[r["key"]][k-1] == r["values"][-1] for r in sub]) for k in range(1, K+1)]
        top = max(acc)
        plateau = next(k for k in range(1, K+1) if acc[k-1] >= top-0.01)
        td = [t_dec(answers[r["key"]][:R]) for r in sub]
        tops = {r["key"]: [v[0] for v in D["ans"][r["key"]]["top10"]] for r in sub}
        out.append(dict(model=name, group=g, n=len(sub), acc_k1=acc[0], acc_kR=acc[R-1], acc_kK=acc[K-1],
                        acc_max=top, plateau_loop=plateau, tdec_answer_mean_withinR=float(np.mean(td)),
                        tdec_answer_eq1_withinR=float(np.mean([t == 1 for t in td])),
                        tdec_first_token_mean_withinR=float(np.mean([t_dec(tops[r["key"]][:R]) for r in sub])),
                        order_events=sum(r["key"] in native_keys for r in sub)))
        out[-1]["acc_curve"] = [round(float(x), 4) for x in acc]
    return out


def main(models):
    OUT.mkdir(exist_ok=True)
    s1, t1, q1, qt, n2, p2, s3, s4 = {}, [], {}, [], {}, [], [], []
    for name in models:
        if not (SRC/name/"cands.json.gz").exists():
            print("skip", name)
            continue
        D = load(name)
        rows = build(tokenizer(name))
        R, K = DEPTHS[name]
        s1[name], tr = exp1(name, D, rows)
        t1 += tr
        q1[name], tq = exp1_question(name, D, rows)
        qt += tq
        n2[name] = exp2_native(name, D, rows)
        loops = sorted(set(range(1, R+1)) | {2*R, K}) if R <= 8 else [1, 2, 4, 8, 16, 32, 64, 128]
        p2 += exp2_probe(name, D, rows, loops)
        s3 += exp3(name, D, rows)
        s4 += exp4(name, D, rows, set(n2[name]["keys"]))
        print("scored", name, flush=True)
    (OUT/"exp1_answer.json").write_text(json.dumps(s1, indent=1))
    (OUT/"exp1_question.json").write_text(json.dumps(q1, indent=1))
    pd.DataFrame(t1).to_csv(OUT/"exp1_transitions.csv", index=False)
    pd.DataFrame(qt).to_csv(OUT/"exp1_question_transitions.csv", index=False)
    (OUT/"exp2_native.json").write_text(json.dumps(n2, indent=1))
    pd.DataFrame([{k: v for k, v in r.items() if k != "per_item"} for r in p2]).to_csv(OUT/"exp2_probe.csv", index=False)
    (OUT/"exp2_probe_items.json").write_text(json.dumps(p2))
    pd.DataFrame(s3).to_csv(OUT/"exp3_steer.csv", index=False)
    pd.DataFrame(s4).to_csv(OUT/"exp4_steps.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or MODELS)
