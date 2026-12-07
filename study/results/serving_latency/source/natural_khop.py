"""Sample MQuAKE-CF-3k-v2 original facts under the same rules for k=2,3,4."""
from collections import defaultdict
import json
import random
import re

from data import ROOT, item


def aliases(hop):
    return {v.casefold().strip() for v in [hop["answer"], *hop["answer_alias"]] if v.strip()}


def build():
    path = ROOT.parent.parent / "LoopKnowledge/data/mquake/MQuAKE-CF-3k-v2.json"
    raw = json.loads(path.read_text())
    pools = defaultdict(dict)
    truth = defaultdict(set)
    for record in raw:
        for (subject, relation, obj), hop in zip(record["orig"]["triples"], record["single_hops"]):
            pools[relation].setdefault(obj, hop)
            truth[subject, relation].update(aliases(hop))

    rng = random.Random(807431)
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for record in raw:
        triples = tuple(tuple(t) for t in record["orig"]["triples"])
        if triples in seen:
            continue
        seen.add(triples)
        k = len(triples)
        hops = record["single_hops"]
        if k not in (2, 3, 4) or len(hops) != k or hops[-1]["answer"] != record["answer"]:
            continue
        if any(t[2] != u[0] for t, u in zip(triples, triples[1:])):
            continue
        if len({triples[0][0], *(t[2] for t in triples)}) != k + 1:
            continue
        if triples[-1][1] in ("P35", "P6", "P39", "P54"):
            continue
        question = record["questions"][0]
        if any(re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", question, re.I)
               for hop in hops for a in aliases(hop)):
            continue

        options = []
        for (subject, relation, obj), hop in zip(triples, hops):
            forbidden = truth[subject, relation].copy()
            choices = []
            candidates = list(pools[relation].items())
            rng.shuffle(candidates)
            for other_id, other in candidates:
                if other_id != obj and not (aliases(other) & forbidden):
                    choices.append(other["answer"])
                    forbidden.update(aliases(other))
                if len(choices) == 4:
                    break
            if len(choices) != 4:
                break
            choices.append(hop["answer"])
            rng.shuffle(choices)
            options.append(choices)
        if len(options) == k:
            groups[k][triples[-1]].append((record, options))

    out = []
    for k in (2, 3, 4):
        endpoints = sorted(groups[k])
        rng.shuffle(endpoints)
        for terminal in endpoints[:64]:
            cases = groups[k][terminal].copy()
            rng.shuffle(cases)
            for record, options in cases[:2]:
                hops = record["single_hops"]
                question = record["questions"][0]
                prefix = "\n".join(h["cloze"] + " " + h["answer"] + "." for h in hops[:-1])
                parts = [(f"fact_{i+1}", h["question"], options[i], h["answer"])
                         for i, h in enumerate(hops)]
                parts.append(("composed", question, options[-1], record["answer"]))
                parts.append(("bridges_given", prefix + "\n" + question, options[-1], record["answer"]))
                for arm, prompt, choices, gold in parts:
                    out.append(item("natural_khop", "/".join(terminal), prompt, choices, gold,
                                    k=k, arm=arm, case_id=record["case_id"], id=len(out),
                                    query_end=len(prompt), triples=record["orig"]["triples"]))
    (ROOT / "data/natural_khop.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    for k in (2, 3, 4):
        subset = [r for r in out if r["arm"] == "composed" and r["k"] == k]
        print(k, len(subset), len({r["group"] for r in subset}))


if __name__ == "__main__":
    build()
