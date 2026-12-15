"""Build the text manifest for the layer-by-loop study from pinned source files."""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from early_late_inputs import SOURCE_SHA, make_row, musique_row, prompt
from early_late_loop_data import ROOT, musique_candidates, norm, rank, wiki_candidates
from section5_reference_text import NUMBER, reference_text

UNIT = re.compile(r"\s*(" + NUMBER.pattern + r"|[^\W\d_]+|[^\s])")
SKIP = {"GSM8K": 2048, "WikiText": 2048, "2Wiki": 1024, "MuSiQue": 1024}
WIKITEXT_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def math_rows(paths):
    for split, path in paths.items():
        for i, line in enumerate(path.open()):
            entry = reference_text(json.loads(line))
            if entry:
                prefix, text, calc, final = entry
                yield dict(
                    dataset="GSM8K",
                    id=f"{split}/{i}",
                    split=split,
                    text=text,
                    cut=len(prefix),
                    calc=calc,
                    final=final,
                )


def wiki_text(paths):
    taken = 0
    for split, path in paths.items():
        row = 0
        for chunk in pq.ParquetFile(path).iter_batches(columns=["text"]):
            for line in chunk[0].to_pylist():
                i, row = row, row + 1
                line = line.strip()
                if len(line) < 1000 or line.startswith("="):
                    continue
                words = list(re.finditer(r"\S+", line))[:256]
                if len(words) <= 128:
                    continue
                yield dict(
                    dataset="WikiText",
                    id=f"{split}/{i}",
                    split=split,
                    text=line[: words[-1].end()],
                    cut=words[127].end(),
                )
                taken += 1
                if taken == 4096:
                    return


def fact_rows(dataset, paths):
    seen = set()
    selected_ids = set()
    for split, path in paths.items():
        pool = []
        if dataset == "2Wiki":
            raw = (
                r
                for batch in pq.ParquetFile(path).iter_batches(batch_size=512)
                for r in batch.to_pylist()
            )
        else:
            raw = map(json.loads, path.open())
        for r in raw:
            if dataset == "2Wiki":
                spec = next(wiki_candidates([r]), None)
                if not spec:
                    continue
                pars = [(t, " ".join(sent)) for t, sent in json.loads(r["context"])]
                item = make_row(r, spec, pars, "", [], [])
            else:
                spec = next(musique_candidates([r]), None)
                if not spec:
                    continue
                item = musique_row(r, spec)
            pool.append(item)
        for item in sorted(pool, key=lambda r: rank("section5-grid", dataset, r["id"])):
            question = norm(item["question"])
            if question in seen or item["id"] in selected_ids:
                continue
            seen.add(question)
            selected_ids.add(item["id"])
            prefix = prompt(item)
            spans = []
            pos = 0
            for i, (title, passage) in enumerate(item["paragraphs"]):
                end = pos + len(title) + 1 + len(passage)
                spans.append(
                    [pos, end, "support" if i in item["evidence"] else "control"]
                )
                pos = end + 2
            yield dict(
                dataset=dataset,
                id=item["id"],
                split=split,
                text=prefix + " " + item["answer"],
                cut=len(prefix),
                passages=spans,
                question_start=pos,
            )
            if len(seen) == 4096:
                return


def label_units(row, common):
    text, cut, ds = row["text"], row["cut"], row["dataset"]
    seen = set()
    calc = set(map(tuple, row.get("calc", [])))
    final = set(map(tuple, row.get("final", [])))
    body_end = text.rfind("\nFinal answer:") if ds == "GSM8K" else len(text)
    # A literal + before a marked result can be an operator outside its annotated span.
    cuts = sorted(
        {
            0,
            len(text),
            *(a for a, b in calc if a and text[a - 1] in "+-" and text[a].isdigit()),
        }
    )
    matches = (m for a, b in zip(cuts, cuts[1:]) for m in UNIT.finditer(text, a, b))
    for m in matches:
        word = m[1]
        span = m.span(1)
        k = "other"
        if ds == "WikiText" or span[0] >= cut:
            if ds in ("2Wiki", "MuSiQue"):
                k = "answer"
            elif span in final:
                k = "final"
            elif span in calc:
                k = "repeated_result" if word in seen else "computed"
            elif span[0] < body_end:
                if word in seen and (
                    ds == "GSM8K"
                    and NUMBER.fullmatch(word)
                    or ds == "WikiText"
                    and word.isalpha()
                    and word not in common
                ):
                    k = "copy"
                elif word.isalpha():
                    k = "ordinary"
        seen.add(word)
        yield [m.start(), m.end(), k]


def build(args):
    math = {
        "train": ROOT.parent / "varloop-fixed-training/study/data/gsm8k_train.jsonl",
        "test": ROOT / "data/gsm8k_test.jsonl",
    }
    wiki = dict(zip(("test", "validation", "train"), args.wikitext))
    files = {f"GSM8K/{k}": v for k, v in math.items()}
    files.update({f"WikiText/{k}": v for k, v in wiki.items()})
    groups = [list(math_rows(math)), list(wiki_text(wiki))]
    for ds, names in (
        ("2Wiki", ("wiki-dev.parquet", "wiki-train.parquet")),
        ("MuSiQue", ("musique-dev.jsonl", "musique-train.jsonl")),
    ):
        paths = dict(zip(("dev", "train"), (args.src / n for n in names)))
        files.update({f"{ds}/{k}": v for k, v in paths.items()})
        for p in paths.values():
            if p.name in SOURCE_SHA and sha(p) != SOURCE_SHA[p.name]:
                raise ValueError(f"Wrong source: {p}")
        groups.append(list(fact_rows(ds, paths)))
    assert list(map(len, groups)) == [8677, 4096, 4096, 4096]
    frequencies = Counter(
        m[1]
        for group in groups
        for r in group
        for m in UNIT.finditer(r["text"])
        if m[1].isalpha()
    )
    common = set(sorted(frequencies, key=lambda w: (-frequencies[w], w))[:2000])
    args.out.mkdir(exist_ok=True, parents=True)
    target = args.out / "texts.jsonl.gz"
    counts, labels, split_counts = {}, Counter(), Counter()
    with (
        target.with_suffix(".tmp").open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f,
    ):
        for group in groups:
            ds = group[0]["dataset"]
            counts[ds] = dict(texts=len(group), skip=SKIP[ds], split_skip=SKIP[ds] // 2)
            group.sort(key=lambda r: rank("section5-grid", ds, r["id"]))
            for i, row in enumerate(group):
                row.update(index=i, skip=i < SKIP[ds], split_skip=i < SKIP[ds] // 2)
                row["units"] = list(label_units(row, common))
                labels.update(u[2] for u in row["units"])
                split_counts[f"{ds}/{row['split']}"] += 1
                f.write(
                    (
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    ).encode()
                )
    target.with_suffix(".tmp").replace(target)
    manifest = dict(
        counts=counts,
        source_splits=split_counts,
        units=labels,
        calculator_spans=sum(len(r["calc"]) for r in groups[0]),
        wikitext_revision=WIKITEXT_REV,
        sha256=sha(target),
        sources={k: dict(name=v.name, sha256=sha(v)) for k, v in files.items()},
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--wikitext",
        type=Path,
        nargs=3,
        required=True,
        metavar=("TEST", "VALID", "TRAIN"),
    )
    build(parser.parse_args())
