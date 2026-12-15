"""Paired sensitivity checks for the public Think Fast lookup reconstruction."""

import gzip
import json
import random
from math import comb

from build_lookup_replay import OUT, write


def rows(suite):
    with gzip.open(OUT / f"{suite}.jsonl.gz", "rt") as f:
        for line in f:
            yield json.loads(line)


def change(r, arm, parts, **kwargs):
    msg = [r["messages"][0], dict(role="user", content="\n\n".join(parts))]
    return dict(
        r,
        id=f"{arm}-{r['id']}",
        pair=r.get("pair", r["id"]),
        arm=arm,
        messages=msg,
        **kwargs,
    )


def diagnostic():
    # Under the same D.25 titles and instructions, restore the old within-table syntax.
    for r in rows("paired"):
        if r["arm"] != "layout":
            continue
        parts = r["messages"][-1]["content"].split("\n\n")
        for i in range(1, r["hop"] + 1):
            title, *entries = parts[i].splitlines()
            parts[i] = (
                title + "\n" + ", ".join(s.replace(": ", " -> ") for s in entries)
            )
        yield change(r, "inline", parts)

    yield from reduced(False)


def reduced(holdout):
    # Filter backward. Preserve all paths to the five displayed options and all relative row orders.
    for r in rows("fresh"):
        if (int(r["id"].split("-")[-1]) >= 100) != holdout or (
            holdout and r["hop"] != 6
        ):
            continue
        rng = random.Random(49523 + r["seed"])
        parts = r["messages"][-1]["content"].split("\n\n")
        opts = {s.split(". ")[1] for s in parts[-2].splitlines()}
        for i in range(r["hop"], 0, -1):
            title, *entries = parts[i].splitlines()
            pairs = [s.split(": ") for s in entries]
            if i == r["hop"]:
                keep = opts.union(rng.sample(sorted({v for u, v in pairs} - opts), 20))
            table = [(u, v) for u, v in pairs if v in keep]
            assert len(table) == 25
            parts[i] = "\n".join([title] + [f"{u}: {v}" for u, v in table])
            keep = {u for u, v in table}
        yield change(r, "half", parts, width=25)
        yield change(r, "lead", parts, width=25, lead="The answer is")


def overlaps(width):
    # D.25 shows 8 other pairs and one on-path pair in each of three tables.
    # Probability of the two observed overlaps under random display order and complete bijections.
    p = 1.0
    for n in [4, 1]:
        p *= comb(8, n) * comb(width - 9, 8 - n) / comb(width - 1, 8)
    return p


if __name__ == "__main__":
    print(
        "Illustrative fit under the display assumptions",
        max(range(16, 51), key=overlaps),
    )
    write("sensitivity", diagnostic())
    write("validation", reduced(True))
    write(
        "sanity",
        (
            r
            for r in rows("fresh")
            if r["hop"] in [3, 6, 10] and r["id"].endswith("-0000")
        ),
    )
