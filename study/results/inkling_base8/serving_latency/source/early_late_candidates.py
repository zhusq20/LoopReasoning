"""Freeze same-type in-context alternatives before fitting any layer readout."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import spacy

from early_late_loop_data import norm, rank


def choices(target, aliases, entities, text, row_id):
    allowed = {norm(s) for s in [target, *aliases]} - {""}
    types = Counter(e.label_ for e in entities if norm(e.text) in allowed)
    if not types:
        return None
    target_type = types.most_common(1)[0][0]
    counts = Counter(norm(e.text) for e in entities if e.label_ == target_type)

    # Count whole mentions and exclude punctuation/article variants and nested name spans.
    def clean(s):
        return re.sub(r"^(the|a|an) ", "", norm(s))

    positive = {clean(a) for a in allowed} - {""}
    options = {}
    for e in entities:
        n = norm(e.text)
        if (
            e.label_ != target_type
            or not n
            or any(
                " " + clean(n) + " " in " " + p + " "
                or " " + p + " " in " " + clean(n) + " "
                for p in positive
            )
        ):
            continue
        options.setdefault(n, e.text.strip())
    strength = sum(counts[n] for n in allowed)
    negatives = sorted(
        options,
        key=lambda n: (
            abs(counts[n] - strength),
            abs(len(n) - len(norm(target))),
            rank(row_id, n),
        ),
    )[:3]
    if len(negatives) < 3:
        return None
    texts = sorted(
        [target, *(options[n] for n in negatives)],
        key=lambda s: rank(row_id, "position", s),
    )
    return dict(
        texts=texts,
        gold=texts.index(target),
        type=target_type,
        mentions=[
            len(re.findall(r"(?<!\w)" + re.escape(norm(s)) + r"(?!\w)", text))
            for s in texts
        ],
    )


def main(folder):
    nlp = spacy.load(
        "en_core_web_sm", disable=["parser", "tagger", "attribute_ruler", "lemmatizer"]
    )
    for split in ("pilot", "train", "validation", "eval"):
        rows = [
            r
            for r in map(json.loads, (folder / (split + ".jsonl")).open())
            if r["dataset"] != "GSM8K"
        ]

        def materials():
            for r in rows:
                yield "\n\n".join(t + "\n" + body for t, body in r["paragraphs"])

        result = {}
        for r, doc in zip(rows, nlp.pipe(materials(), batch_size=32)):
            text = norm(doc.text)
            item = {}
            for target, aliases in (
                ("answer", "aliases"),
                ("intermediate", "intermediate_aliases"),
            ):
                item[target] = choices(r[target], r[aliases], doc.ents, text, r["id"])
            result[r["id"]] = item
        (folder / (split + "_candidates.json")).write_text(
            json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        )
        print(
            split,
            {
                k: sum(v[k] is not None for v in result.values())
                for k in ("answer", "intermediate")
            },
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    main(p.parse_args().inputs)
