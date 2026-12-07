"""Seeded five-way lookup and four-option ARC-C pilot."""
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
SEED = 271127
DOMAINS = [s.split() for s in (
    "Alice Bob Clara David Emma", "red blue green black white", "gold silver iron tin copper",
    "Rome Lima Oslo Bern Tokyo", "cat dog horse bear wolf", "oak pine birch ash elm",
    "Mars Venus Earth Saturn Jupiter", "tea milk water soda juice", "ruby opal jade pearl quartz",
    "violin flute piano harp cello", "silk wool flax hemp cotton")]


def item(task, group, q, options, answer, **meta):
    prompt = q + "\n" + "\n".join(f"{chr(65+i)}. {v}" for i, v in enumerate(options)) + "\nAnswer:"
    return dict(task=task, group=group, prompt=prompt, options=options, gold=options.index(answer), **meta)


def lookup(k, g, probe):
    seed = SEED + 100000 * k + 10000 * probe + g
    rng = random.Random(seed)
    maps, lines = [], []
    for a, b in zip(DOMAINS[:k], DOMAINS[1:k+1]):
        rows = list(zip(a, rng.sample(b, len(b))))
        rng.shuffle(rows)
        maps.append(dict(rows))
        lines.append(", ".join(f"{x} -> {y}" for x, y in rows))
    opts = rng.sample(DOMAINS[k], 5)
    for start in rng.sample(DOMAINS[0], 2 if probe else 1):
        chain = [start]
        for f in maps:
            chain.append(f[chain[-1]])
        parsed = start
        for l in lines:
            parsed = dict(row.split(" -> ") for row in l.split(", "))[parsed]
        assert parsed == chain[-1]
        q = "\n".join(lines) + f"\nFollow the mappings in order. Where does {start} end up?"
        yield item("probe" if probe else "lookup", str(seed), q, opts, parsed,
                   k=k, seed=seed, chain=chain, query_end=len(q), group_index=g)


def build():
    arc = [r for r in pq.read_table(ROOT/"data/arc_test.parquet").to_pylist() if len(r["choices"]["text"]) == 4 and len(set(r["choices"]["text"])) == 4]
    result = []
    for r in random.Random(SEED).sample(arc, 128):
        opts = r["choices"]["text"]
        result.append(item("arc", r["id"], r["question"], opts, opts[r["choices"]["label"].index(r["answerKey"])], k=0, query_end=len(r["question"])))
    for g in range(12):
        for k in range(1, 11):
            result.extend(lookup(k, g, False))
    for g in range(96):
        result.extend(lookup(3, g, True))
    for i,r in enumerate(result):
        r["id"] = i
    (ROOT/"data/pilot.jsonl").write_text("".join(json.dumps(r)+"\n" for r in result))


if __name__ == "__main__":
    build()
