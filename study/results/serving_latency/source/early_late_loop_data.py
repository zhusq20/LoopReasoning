"""Freeze question IDs and paragraph order for the shallow/deep loop study, without model outputs."""

import argparse
import csv
import hashlib
import itertools
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
WIKI_SHA = "c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d"
MU_SHA = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"


def norm(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def rank(*keys):
    return hashlib.sha256(
        "|".join(map(str, ("loop-roles-20261202", *keys))).encode()
    ).hexdigest()


def passages(key, texts, titles, support):
    """Pair each support with a different distractor of similar word length."""
    lengths = [len(s.split()) for s in texts]
    support_titles = {titles[i] for i in support}
    distractors = [i for i, title in enumerate(titles) if title not in support_titles]
    pairs = (
        (a, b)
        for a, b in itertools.permutations(distractors, 2)
        if titles[a] != titles[b]
    )
    controls = min(
        pairs,
        key=lambda pair: (
            sum(abs(lengths[a] - lengths[b]) for a, b in zip(support, pair)),
            rank(key, *pair),
        ),
    )
    order = sorted([*support, *controls], key=lambda i: rank(key, "order", i))
    return dict(
        source1=support[0],
        source2=support[1],
        control1=controls[0],
        control2=controls[1],
        passage_order=" ".join(map(str, order)),
    )


def wiki_records(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        yield from wiki_candidates(batch.to_pylist())


def wiki_candidates(rows):
    for r in rows:
        facts = json.loads(r["evidences"])
        support = json.loads(r["supporting_facts"])
        if r["type"] != "compositional" or len(facts) != 2 or len(support) != 2:
            continue
        paragraphs = json.loads(r["context"])
        titles = [t for t, sentences in paragraphs]
        ctx = dict(paragraphs)
        if (
            len({s[0] for s in support}) != 2
            or any(titles.count(t) != 1 for t, i in support)
            or len(ctx) < 4
        ):
            continue
        if any(not 0 <= i < len(ctx[t]) for t, i in support):
            continue
        for a, b in (facts, facts[::-1]):
            mid, gold, question = map(norm, (a[2], r["answer"], r["question"]))
            if (
                not mid
                or not gold
                or mid != norm(b[0])
                or gold != norm(b[2])
                or gold == mid
            ):
                continue
            if mid in question or gold in question:
                continue
            second = [
                (t, i) for t, i in support if norm(t) == mid and gold in norm(ctx[t][i])
            ]
            if len(second) != 1:
                continue
            t, i = next(s for s in support if tuple(s) != second[0])
            if mid not in norm(ctx[t][i]) or gold in norm(ctx[t][i]):
                continue
            key = r["_id"]
            yield dict(
                dataset="2Wiki",
                id=key,
                group=mid,
                question=question,
                **passages(
                    key,
                    [" ".join(sentences) for t, sentences in paragraphs],
                    titles,
                    [titles.index(t), titles.index(second[0][0])],
                ),
            )
            break


def musique_records(path):
    with path.open() as f:
        yield from musique_candidates(map(json.loads, f))


def musique_candidates(rows):
    for r in rows:
        steps = r["question_decomposition"]
        if not r["answerable"] or len(steps) != 2 or "#1" not in steps[1]["question"]:
            continue
        pars = r["paragraphs"]
        assert [p["idx"] for p in pars] == list(range(len(pars)))
        support = [s["paragraph_support_idx"] for s in steps]
        assert len(set(support)) == 2 and {
            i for i, p in enumerate(pars) if p["is_supporting"]
        } == set(support)
        titles = [p["title"] for p in pars]
        if len(set(titles) - {titles[i] for i in support}) < 2:
            continue
        yield dict(
            dataset="MuSiQue",
            id=r["id"],
            group=norm(steps[0]["answer"]),
            question=norm(r["question"]),
            **passages(
                r["id"],
                [p["paragraph_text"] for p in pars],
                [p["title"] for p in pars],
                support,
            ),
        )


def select(rows, unique_bridge, limit):
    seen_questions, seen_bridges = set(), set()
    selected = []
    for r in sorted(rows, key=lambda r: rank(r["dataset"], "question", r["id"])):
        if r["question"] in seen_questions or (
            unique_bridge and r["group"] in seen_bridges
        ):
            continue
        seen_questions.add(r["question"])
        seen_bridges.add(r["group"])
        selected.append(r)
        if len(selected) == limit:
            break
    return selected


def freeze(wiki, musique, out):
    for file, digest in ((wiki, WIKI_SHA), (musique, MU_SHA)):
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source digest mismatch: {file}")
    candidates = list(wiki_records(wiki))
    print(
        "2Wiki eligible:",
        len(candidates),
        "distinct bridges:",
        len({r["group"] for r in candidates}),
    )
    primary = select(candidates, True, 2048)
    assert len(primary) == 2048
    replica = select(musique_records(musique), False, None)
    for rows, n_micro in ((primary, 1024), (replica, 512)):
        micro_ids = {
            r["id"]
            for r in sorted(rows, key=lambda r: rank("micro", r["id"]))[:n_micro]
        }
        for r in rows:
            r["micro"] = int(r["id"] in micro_ids)
    records = primary + replica
    assert len({(r["dataset"], r["id"]) for r in records}) == len(records)
    with out.open("w", newline="") as f:
        fields = (
            "dataset",
            "id",
            "group",
            "source1",
            "source2",
            "control1",
            "control2",
            "passage_order",
            "micro",
        )
        w = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        w.writeheader()
        w.writerows(records)
    print(
        "Frozen rows:",
        Counter(r["dataset"] for r in records),
        "replication bridges:",
        len({r["group"] for r in replica}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wiki_dev", type=Path)
    parser.add_argument("musique_dev", type=Path)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "data/early_late_loop_questions.csv"
    )
    args = parser.parse_args()
    freeze(args.wiki_dev, args.musique_dev, args.out)
