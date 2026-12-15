"""Reconstruct frozen prompts, evidence labels and disjoint official-training splits."""

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

from early_late_loop_data import (
    ROOT,
    MU_SHA,
    WIKI_SHA,
    musique_candidates,
    norm,
    rank,
    wiki_candidates,
)

FROZEN = ROOT / "data/early_late_loop_questions.csv"
FROZEN_SHA = "d4392d938601da6dfa3571fda0da64f5e2ade86ebcb76217ba5ef50b2befdff6"
SOURCE_SHA = {
    "wiki-dev.parquet": WIKI_SHA,
    "musique-dev.jsonl": MU_SHA,
    "wiki-ids.zip": "95df2bf56fdabe034e27aebc580e02264232203cf52552f9efe8a919e5529eef",
    "musique-train.jsonl": "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a",
}


def wiki_row(raw, spec, ident, aliases):
    pars = [(t, " ".join(sent)) for t, sent in json.loads(raw["context"])]
    assert raw["answer"] == ident["answer"] and raw["question"] == ident["question"]
    mid = next(a[2] for a in ident["evidences"] if norm(a[2]) == spec["group"])
    mid_id = next(
        b[2]
        for a, b in zip(ident["evidences"], ident["evidences_id"])
        if norm(a[2]) == spec["group"]
    )
    return make_row(
        raw,
        spec,
        pars,
        mid,
        aliases.get(mid_id, []),
        aliases.get(ident["answer_id"], []),
    )


def make_row(raw, spec, pars, mid, mid_aliases, aliases):
    order = list(map(int, spec["passage_order"].split()))
    src = [int(spec[x]) for x in ("source1", "source2")]
    assert len(set(order)) == 4 and set(src) < set(order) and len(set(src)) == 2
    return dict(
        id=spec["id"],
        dataset=spec["dataset"],
        group=spec["group"],
        micro=int(spec.get("micro", 0)),
        paragraphs=[pars[i] for i in order],
        question=raw["question"],
        answer=raw["answer"],
        aliases=aliases,
        intermediate=mid,
        intermediate_aliases=mid_aliases,
        evidence=[order.index(i) for i in src],
        source_titles=[pars[i][0] for i in src],
    )


def musique_row(raw, spec):
    return make_row(
        raw,
        spec,
        [(p["title"], p["paragraph_text"]) for p in raw["paragraphs"]],
        raw["question_decomposition"][0]["answer"],
        [],
        raw["answer_aliases"],
    )


def prompt(row, variant="normal"):
    if row["dataset"] == "GSM8K":
        return (
            "Give only the final numeric answer.\n\nQuestion: "
            + row["question"]
            + "\nAnswer:"
        )
    pars = list(row["paragraphs"])
    if variant == "reverse":
        pars.reverse()
    parts = [t + "\n" + s for t, s in pars]
    if variant != "no_question":
        parts.append("Question: " + row["question"])
    return "\n\n".join(parts[:-1]) + "\n\n" + parts[-1] + "\nAnswer:"


def blockers(r):
    return {
        ("question", norm(r["question"])),
        ("bridge", r["group"]),
        *(("title", norm(t)) for t in r["source_titles"]),
    }


def write(path, rows):
    with path.open("w") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False, separators=(",", ":")), file=f)


def build(data, out):
    for file, sha in [
        (FROZEN, FROZEN_SHA),
        *((data / n, s) for n, s in SOURCE_SHA.items()),
    ]:
        assert hashlib.sha256(file.read_bytes()).hexdigest() == sha, file
    frozen = list(csv.DictReader(FROZEN.open()))
    specs = {(r["dataset"], r["id"]): r for r in frozen}
    z = zipfile.ZipFile(data / "wiki-ids.zip")
    aliases = {
        a["Q_id"]: sorted(set(a["aliases"] + a["demonyms"]))
        for a in map(json.loads, z.open("id_aliases.json"))
    }
    annotated = {r["_id"]: r for r in json.load(z.open("dev.json"))}
    rows = {}
    for batch in pq.ParquetFile(data / "wiki-dev.parquet").iter_batches(batch_size=512):
        for r in batch.to_pylist():
            key = ("2Wiki", r["_id"])
            if key in specs:
                rows[key] = wiki_row(r, specs[key], annotated[key[1]], aliases)
    for r in map(json.loads, (data / "musique-dev.jsonl").open()):
        key = ("MuSiQue", r["id"])
        if key in specs:
            rows[key] = musique_row(r, specs[key])
    assert set(rows) == set(specs) and len(rows) == 3297
    eval_rows = [rows[key] for key in specs]
    excluded = set().union(*(blockers(r) for r in eval_rows))
    for i, r in enumerate(map(json.loads, (ROOT / "data/gsm8k_test.jsonl").open())):
        eval_rows.append(
            dict(
                dataset="GSM8K",
                id=f"gsm8k-{i}",
                group=str(i),
                micro=0,
                question=r["question"],
                answer=r["answer"].rsplit("####", 1)[1].strip(),
                aliases=[],
            )
        )
    assert len(eval_rows) == 4616
    out.mkdir(parents=True, exist_ok=True)
    write(out / "eval.jsonl", eval_rows)
    pool = []
    # The April release supplies both relation IDs and the official alias list.
    for r in json.load(z.open("train.json")):
        if r["type"] != "compositional":
            continue
        raw = {
            **r,
            **{
                k: json.dumps(r[k])
                for k in ("context", "evidences", "supporting_facts")
            },
        }
        spec = next(wiki_candidates([raw]), None)
        if spec:
            item = wiki_row(raw, spec, r, aliases)
            if blockers(item).isdisjoint(excluded):
                pool.append(item)
    for r in map(json.loads, (data / "musique-train.jsonl").open()):
        spec = next(musique_candidates([r]), None)
        if spec:
            item = musique_row(r, spec)
            if blockers(item).isdisjoint(excluded):
                pool.append(item)
    used_questions = {norm(r["question"]) for r in eval_rows}
    for split, size in (("pilot", 64), ("validation", 512), ("train", 4096)):
        eligible = sorted(pool, key=lambda r: rank(split, r["dataset"], r["id"]))
        selected = []
        for dataset in ("2Wiki", "MuSiQue", None):
            take = size - len(selected) if dataset is None else size // 2
            count = 0
            for r in eligible:
                if count >= take:
                    break
                q = norm(r["question"])
                if (
                    (dataset is None or r["dataset"] == dataset)
                    and q not in used_questions
                    and blockers(r).isdisjoint(excluded)
                ):
                    selected.append(r)
                    used_questions.add(q)
                    count += 1
        excluded.update(set().union(*(blockers(r) for r in selected)))
        write(out / (split + ".jsonl"), selected)
        print(
            split,
            len(selected),
            sum(r["dataset"] == "2Wiki" for r in selected),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.source, a.out)
