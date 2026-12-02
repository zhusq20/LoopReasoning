"""Independent greedy short answers with full-prefix replay and gold-alias/numeric scoring."""

import argparse
import re
import string
import time
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

import torch

from early_late_ifm import OUT, Runner, array, encode, json_dump, records
from early_late_intervene import boundaries, branch, perturbations
from score_early_late import getrow


def words(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", s).split()


def grade(answer, r):
    if r["dataset"] == "GSM8K":
        value = answer.strip().replace(",", "")
        try:
            ok = bool(re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", value)) and Decimal(
                value
            ) == Decimal(r["answer"].replace(",", ""))
        except InvalidOperation:
            ok = False
        return dict(em=ok)
    tokens = words(answer)
    best = 0.0
    exact = False
    for s in (r["answer"], *r["aliases"]):
        gold = words(s)
        if tokens == gold:
            exact = True
            best = 1.0
        elif (
            tokens
            and gold
            and not ({"yes", "no", "noanswer"} & {" ".join(tokens), " ".join(gold)})
        ):
            common = sum((Counter(tokens) & Counter(gold)).values())
            best = max(best, 2 * common / (len(tokens) + len(gold)))
    return dict(em=exact, f1=best)


def greedy(run, r, peer_min, causal):
    ids, gold = encode(run.tk, r, "normal")
    end = len(ids) - 1
    last = len(run.order)
    native = boundaries(run, ids)
    arms = {}
    if causal:
        arms, _ = perturbations(native, run.span, last, peer_min)
        arms = {
            a: v
            for a, v in arms.items()
            if a not in ("normal", "zero_E", "zero_L", "equal_middle")
        }
    depths = (
        [last]
        if run.name.startswith("d")
        else list(range(run.span, last + 1, run.span))
    )
    targets = {**{f"depth_{d}": d for d in depths}, **{a: last for a in arms}}
    active = {k: () for k in targets}
    out = {}
    while active:
        groups = defaultdict(list)
        for k, t in active.items():
            groups[t].append(k)
        for generated, names in groups.items():
            seq = ids + list(generated)
            edits = [
                k for k in names if k in arms and (not generated or arms[k][0] != last)
            ]
            if generated:
                # Recompute only up to the deepest depth needed by this prefix.
                states = {}

                def save(d, prev, h):
                    if d % run.span == 0:
                        states[d] = h

                run.forward(array(seq), max(targets[k] for k in names), observe=save)
            else:
                states = native
            picks = {}
            for d in {targets[k] for k in names if k not in edits}:
                picks[d] = int(run.head(states[d][:, -1:])[0, 0].argmax())
            freq = run.m.rope.get_freqs_cis(0, len(seq), states[run.span].device)
            for k in names:
                if k in edits:
                    d, vec = arms[k]
                    z, _ = branch(
                        run, states, d, end, vec, freq, scores_from=len(seq) - 1
                    )
                    token = int(z[-1].argmax())
                else:
                    token = picks[targets[k]]
                appended = (*generated, token)
                decoded = run.tk.decode(list(appended), cut_at_eos=False)
                stop = (
                    "eos"
                    if token == run.tk.eos_id
                    else "newline"
                    if "\n" in decoded
                    else "limit"
                    if len(appended) == 32
                    else None
                )
                if stop:
                    answer = (
                        run.tk.decode(list(generated))
                        if stop == "eos"
                        else decoded.partition("\n")[0]
                    ).strip()
                    out[k] = dict(
                        tokens=list(appended),
                        text=answer,
                        stop=stop,
                        **grade(answer, r),
                    )
                    del active[k]
                else:
                    active[k] = appended
    return dict(
        id=r["id"],
        dataset=r["dataset"],
        group=r["group"],
        ids=ids,
        target=gold,
        answers=out,
    )


@torch.inference_mode()
def main(a):
    torch.set_num_threads(1)
    run = Runner(a.artifacts / a.model)
    out = OUT / a.split / a.model / "answers"
    out.mkdir(parents=True, exist_ok=True)
    json_dump(out / "metadata.json", run.meta)
    rows = [r for r in records(a.split) if r["dataset"] == a.dataset]
    for j, r in enumerate(rows):
        if j % a.shards != a.shard or (a.limit is not None and j >= a.limit):
            continue
        file = r["id"] + ".json.gz"
        if (out / file).exists():
            continue
        t = time.perf_counter()
        peer = None
        if r["micro"] and a.model in ("ouro", "d112"):
            pm = "d112" if a.model == "ouro" else "ouro"
            mv = getrow(OUT / a.split / pm / "trace" / file)["movement"]
            peer = min(mv[1]["fixed"], mv[-1]["fixed"])
        result = greedy(run, r, peer, bool(r["micro"]))
        result["seconds"] = time.perf_counter() - t
        json_dump(out / file, result)
        if j // a.shards % 32 == 0:
            print(a.model, j, result["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("artifacts", type=Path)
    p.add_argument("--split", default="eval")
    p.add_argument("--dataset", default="2Wiki")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--limit", type=int)
    main(p.parse_args())
