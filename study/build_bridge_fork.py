"""Build fresh, source-subject-disjoint natural bridge swaps from MQuAKE pre-edit facts."""

import argparse
import hashlib
import itertools
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/bridge_fork"
BAD = set("P35 P6 P39 P54 P169 P488 P1037 P1308 P286".split())


def words(x):
    return " " + " ".join(re.findall(r"\w+", x.casefold())) + " "


def build(path):
    src = path.read_bytes()
    expected = json.loads((ROOT / "results/provenance.json").read_text())[
        "mquake_source"
    ]["sha256"]
    assert hashlib.sha256(src).hexdigest() == expected
    data = json.loads(src)
    old = {
        r["case_id"]
        for r in map(
            json.loads, (ROOT / "data/natural_chains.jsonl").read_text().splitlines()
        )
    }
    excluded = {r["orig"]["triples"][0][0] for r in data if r["case_id"] in old}
    rng = random.Random(9491517)
    edges = {}
    truth = defaultdict(set)
    aliases = defaultdict(set)
    draws = defaultdict(set)
    labels = {}
    for rec in data:
        for (s, r, b), (sl, _, bl), h in zip(
            rec["orig"]["triples"], rec["orig"]["triples_labeled"], rec["single_hops"]
        ):
            truth[s, r].add(b)
            draws[r].add(b)
            labels[b] = h["answer"]
            aliases[b].update(
                words(v) for v in [bl, h["answer"], *h["answer_alias"]] if v.strip()
            )
            edges.setdefault((s, r, b), (sl, h["question"]))
    incoming = defaultdict(lambda: defaultdict(list))
    out = defaultdict(dict)
    for (s, r, b), (sl, q) in edges.items():
        if len(truth[s, r]) != 1 or s == b or r in BAD:
            continue
        if s not in excluded and not any(n in words(q) for n in aliases[b]):
            incoming[b][r].append((s, q))
        if q.casefold().count(sl.casefold()) == 1:
            tail = re.sub(
                r"(?<!\w)" + re.escape(sl) + r"(?!\w)", "that entity", q, flags=re.I
            )
            if "that entity" in tail and not any(n in words(tail) for n in aliases[b]):
                out[s][r] = (b, tail)

    def disjoint(ids):
        return len(ids) == len(set(ids)) and all(
            not (aliases[a] & aliases[b]) for a, b in itertools.combinations(ids, 2)
        )

    bridgeids = sorted(set(incoming) & set(out))
    choices = {}
    for a, b in itertools.combinations(bridgeids, 2):
        first = sorted(set(incoming[a]) & set(incoming[b]))
        rel = [
            r
            for r in sorted(set(out[a]) & set(out[b]))
            if disjoint([a, b, out[a][r][0], out[b][r][0]])
        ]
        forks = [
            (u, v)
            for u, v in itertools.combinations(rel, 2)
            if disjoint([a, b, *[out[k][r][0] for k in [a, b] for r in (u, v)]])
        ]
        if not first or not rel:
            continue
        choices[a, b] = (first, forks or [(r,) for r in rel])

    # Maximize independent bridge-pair count for the two-relation stratum first.
    def match(pool):
        g = nx.Graph()
        for a, b in sorted(pool):
            g.add_edge(a, b, weight=rng.randrange(1, 10**8))
        return sorted(
            tuple(sorted(x)) for x in nx.max_weight_matching(g, maxcardinality=True)
        )

    fork = match([k for k, (_, v) in choices.items() if len(v[0]) == 2])
    used = {k for e in fork for k in e}
    pairs = fork + match([k for k in choices if not (set(k) & used)])
    records = []
    used_subject = set()

    def options(ids, rels, banned=()):
        picked = list(ids)
        items = sorted(set.union(*(draws[r] for r in rels)))
        rng.shuffle(items)
        for cand in items:
            if len(picked) == 5:
                break
            if disjoint(picked + [cand] + list(banned)):
                picked.append(cand)
        if len(picked) != 5:
            return []
        rng.shuffle(picked)
        return picked

    for a, b in pairs:
        predicates, patterns = choices[a, b]
        patterns = patterns.copy()
        rng.shuffle(patterns)
        made = 0
        for relations in patterns:
            resultids = [out[k][r][0] for k in (a, b) for r in relations]
            endopt = options(resultids, list(relations), [a, b])
            if not endopt:
                continue
            combos = [
                (r, x, y)
                for r in predicates
                for x in incoming[a][r]
                for y in incoming[b][r]
            ]
            rng.shuffle(combos)
            for r, (sa, qa), (sb, qb) in combos:
                if (
                    sa in used_subject
                    or sb in used_subject
                    or sa == sb
                    or {sa, sb} & {a, b, *resultids}
                ):
                    continue
                if any(
                    n in words(qa) or n in words(qb)
                    for v in [a, b, *resultids]
                    for n in aliases[v]
                ):
                    continue
                bridgeopt = options([a, b], [r], resultids)
                if not bridgeopt:
                    continue
                # Bridge-option letters differ from both corresponding final-answer letters.
                valid = [
                    p
                    for p in itertools.permutations(bridgeopt)
                    if all(
                        p.index(k) != endopt.index(out[k][u][0])
                        for k in (a, b)
                        for u in relations
                    )
                ]
                if not valid:
                    continue
                bord = rng.choice(valid)
                used_subject.update([sa, sb])
                group = a + "-" + b
                record = dict(
                    group=group,
                    pair=group + "-" + str(made),
                    first_relation=r,
                    subjects=[sa, sb],
                    stems=[qa, qb],
                    bridge_ids=[a, b],
                    bridges=[labels[a], labels[b]],
                    aliases=[[v.strip() for v in sorted(aliases[k])] for k in (a, b)],
                    bridge_options=[labels[k] for k in bord],
                    bridge_keys=[bord.index(k) for k in (a, b)],
                    final_options=[labels[k] for k in endopt],
                    relations=[
                        dict(
                            id=u,
                            query=out[a][u][1],
                            answers=[labels[out[k][u][0]] for k in (a, b)],
                            keys=[endopt.index(out[k][u][0]) for k in (a, b)],
                        )
                        for u in relations
                    ],
                )
                records.append(record)
                made += 1
                if made == 4:
                    break
            if made:
                break
    assert len(used_subject) == len(records) * 2
    OUT.mkdir(exist_ok=True)
    (OUT / "pairs.jsonl").write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in records)
    )
    for k in [1, 2]:
        rows = [d for d in records if len(d["relations"]) == k]
        print(
            k,
            len(rows),
            "source pairs",
            len({d["group"] for d in rows}),
            "independent bridge pairs",
            len({d["first_relation"] for d in rows}),
            "first relations",
        )
    print(
        "source sample",
        records[0]["stems"],
        records[0]["bridges"],
        records[0]["relations"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    build(p.parse_args().source)
