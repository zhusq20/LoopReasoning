"""Fit regularized four-way evidence and candidate readouts on disjoint official training questions."""

import argparse
from functools import partial
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from early_late_ifm import OUT, Runner, records
from early_late_loop_data import norm
from score_early_late import table

TARGETS = ("evidence1", "evidence2", "intermediate", "answer")
RIDGE = (0.001, 0.01, 0.1, 1.0)


def samples(split, dataset=None):
    return [
        r
        for r in records(split)
        if r["dataset"] != "GSM8K" and (dataset is None or r["dataset"] == dataset)
    ]


def activations(model, split, rows, variant):
    folder = (
        OUT / split / model / ("trace" if variant == "normal" else "trace_" + variant)
    )
    with ThreadPoolExecutor(16) as ex:
        data = np.stack(
            list(ex.map(lambda r: np.load(folder / (r["id"] + ".npy")), rows))
        )
    assert np.isfinite(data).all()
    return torch.from_numpy(data).to("cuda")


def inputs(rows, split, embed, encode):
    candidates = json.loads((OUT / "inputs" / (split + "_candidates.json")).read_text())
    out = {}
    # Means of frozen input embeddings, then L2 normalize each candidate independently.
    embedding = {}
    for target in TARGETS:
        index, labels, extras, lex, baseline = [], [], [], [], []
        for i, r in enumerate(rows):
            if target.startswith("evidence"):
                y = r["evidence"][int(target[-1]) - 1]
                opts = [t + " " + s for t, s in r["paragraphs"]]
                counts = [len(norm(t).split()) for t in opts]
            else:
                entry = candidates[r["id"]][target]
                if entry is None:
                    continue
                opts, y, counts = entry["texts"], entry["gold"], entry["mentions"]
                missing = [s for s in opts if s not in embedding]
                for s in missing:
                    toks = encode(" " + s)
                    vec = embed(torch.tensor(toks, device="cuda")).float().mean(0)
                    embedding[s] = F.normalize(vec, dim=0)
                extras.append(torch.stack([embedding[s] for s in opts]))
            q = set(norm(r["question"]).split())
            overlaps = [len(q & set(norm(opt).split())) for opt in opts]
            index.append(i)
            labels.append(y)
            lex.append(int(np.argmax(overlaps)))
            baseline.append(int(np.argmax(counts)))
        out[target] = (
            np.array(index),
            torch.tensor(labels, device="cuda"),
            torch.stack(extras) if extras else None,
            lex,
            baseline,
        )
    return out


def logits(x, w, cand):
    if cand is None:
        return torch.einsum("lnd,ldc->lnc", x, w)
    return torch.einsum("lnd,ncd->lnc", x * w[:, None, :], cand)


def train(x, y, c, val, vy, vc, shuffle):
    L, N, D = x.shape
    if shuffle:
        y = y[
            torch.randperm(
                len(y), generator=torch.Generator().manual_seed(20261202)
            ).to(y.device)
        ]
    best = torch.full((L,), float("inf"), device="cuda")
    hyper = []
    weights = None
    for penalty in RIDGE:
        w = torch.zeros(
            (L, D, 4) if c is None else (L, D), device="cuda", requires_grad=True
        )
        b = (
            torch.zeros(L, 1, 4, device="cuda", requires_grad=True)
            if c is None
            else None
        )
        opt = torch.optim.Adam([w, b] if b is not None else [w], lr=0.025)
        for _ in range(80):
            z = logits(x, w, c)
            if b is not None:
                z = z + b
            loss = F.cross_entropy(z.flatten(0, 1), y.repeat(L)) * L
            loss = loss + 0.5 * penalty * w.square().sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            z = logits(val, w, vc) + (b if b is not None else 0)
            criterion = (
                F.cross_entropy(z.flatten(0, 1), vy.repeat(L), reduction="none")
                .reshape(L, -1)
                .mean(1)
            )
            better = criterion < best
            if weights is None:
                weights = w.detach().clone()
                bias = b.detach().clone() if b is not None else 0
                hyper = torch.full((L,), penalty, device="cuda")
            else:
                weights[better] = w.detach()[better]
                if b is not None:
                    bias[better] = b.detach()[better]
                hyper[better] = penalty
            best = torch.minimum(criterion, best)
    return weights, bias, hyper


def main(a):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    with torch.no_grad():
        if a.weight_path:
            from early_late_families import IFM, load_family

            run = load_family(a.model, a.weight_path)
            if a.model in IFM:
                embed = run.m.embed
                encode = partial(run.tk.encode, bos=False, eos=False)
            else:
                tokenizer = run.tk

                def encode(text):
                    return tokenizer.encode(text, add_special_tokens=False).ids

                if run.ink:
                    embed = run.m.tm.embed_tokens
                elif run.dory:
                    embed = run.m.backbone.embeddings
                elif run.seeded:
                    tr = (
                        run.m.m.transformer
                        if a.model == "parcae-770m"
                        else run.m.transformer
                    )
                    embed = tr.wte
                else:
                    embed = run.m.model.embed_tokens
        else:
            run = Runner(a.artifacts / a.model)
            embed = run.m.embed
            encode = partial(run.tk.encode, bos=False, eos=False)
        rs = {s: samples(s) for s in ("train", "validation", "eval")}
        data = {s: inputs(rr, s, embed, encode) for s, rr in rs.items()}
        del embed, encode, run
    arrays = {s: activations(a.model, s, rr, "normal") for s, rr in rs.items()}
    layers = arrays["eval"].shape[1]
    out = OUT / "probes" / a.model
    out.mkdir(parents=True, exist_ok=True)
    variants = ["normal", *a.control]
    eval_arrays = {
        v: (
            arrays["eval"]
            if v == "normal"
            else activations(a.model, "eval", rs["eval"], v)
        )
        for v in variants
    }
    for shuffled in [False, True]:
        name = "shuffled" if shuffled else "trained"
        for target in TARGETS:
            ti, ty, tc, _, _ = data["train"][target]
            vi, vy, vc, _, _ = data["validation"][target]
            ei, ey, ec, lex, freq = data["eval"][target]
            rr = [rs["eval"][j] for j in ei]
            outputs = {v: [] for v in variants if not shuffled or v == "normal"}
            strength = []
            for start in range(0, layers, 4):
                sl = slice(start, start + 4)
                tr = arrays["train"][ti, sl].transpose(0, 1).float().contiguous()
                va = arrays["validation"][vi, sl].transpose(0, 1).float().contiguous()
                mean = tr.mean(1, keepdim=True)
                sd = tr.std(1, keepdim=True).clamp_min(1e-6)
                tr = (tr - mean) / sd
                va = (va - mean) / sd
                w, b, hyper = train(tr, ty, tc, va, vy, vc, shuffled)
                strength.extend(hyper.tolist())
                with torch.no_grad():
                    for v, result in outputs.items():
                        xx = eval_arrays[v][ei, sl].transpose(0, 1).float()
                        result.append(
                            (logits((xx - mean) / sd, w, ec) + b).cpu().numpy()
                        )
            for v, pieces in outputs.items():
                scores = np.concatenate(pieces)
                labels = ey.cpu().numpy()
                if target.startswith("evidence") and v == "reverse":
                    labels = 3 - labels
                pred = scores.argmax(-1)
                np.savez_compressed(
                    out / f"{target}_{name}_{v}.npz",
                    ids=[r["id"] for r in rr],
                    labels=labels,
                    scores=scores,
                    penalty=strength,
                    lexical=lex,
                    frequency_or_length=freq,
                )
                report = []
                for ds in ("2Wiki", "MuSiQue"):
                    idx = np.array([r["dataset"] == ds for r in rr])
                    gold = labels[idx]
                    y = scores[:, idx, :]
                    lp = np.logaddexp.reduce(y, -1) - y[:, np.arange(len(gold)), gold]
                    for layer_idx in range(layers):
                        report.append(
                            dict(
                                dataset=ds,
                                depth=layer_idx + 1,
                                test_n=len(gold),
                                train_n=len(ty),
                                validation_n=len(vy),
                                correct=int((pred[layer_idx, idx] == gold).sum()),
                                accuracy=float((pred[layer_idx, idx] == gold).mean()),
                                log_loss=float(lp[layer_idx].mean()),
                                regularization=strength[layer_idx],
                            )
                        )
                table(out / f"{target}_{name}_{v}.csv", report)
            print(a.model, name, target, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("artifacts", type=Path)
    p.add_argument("--weight-path", type=Path)
    p.add_argument(
        "--control", nargs="*", choices=("reverse", "no_question"), default=[]
    )
    main(p.parse_args())
