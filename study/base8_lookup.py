"""Replay the 5,000 frozen prompts and the 500-prompt 12-hop extension without chat tokens."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from lookup_replay import OUT as SOURCE, infer, load, LETTERS
from review2_inkling_interventions import answers
from score_base8 import OUT

DEST = OUT / "lookup"
DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10]


def data(name):
    path = SOURCE / (name + ".jsonl.gz")
    rows = [json.loads(s) for s in gzip.open(path, "rt")]
    assert (
        len(rows) == len({r["id"] for r in rows}) == (5000 if name == "fresh" else 500)
    )
    return rows, hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    tk, model = load(args.weights)
    suites = (args.suite,) if args.suite else ("fresh", "twelve")
    for suite in suites:
        rows, sha = data(suite)
        dest = DEST / suite
        dest.mkdir(exist_ok=True, parents=True)
        spec = dict(
            file=suite,
            sha256=sha,
            depth=DEPTHS,
            limit=6,
            inputs=len(rows),
            shards=args.shards,
            tokens=args.tokens,
            batch=args.batch,
        )
        record = dest / f"run_{args.shard}.json"
        if record.exists():
            assert json.loads(record.read_text()) == spec
        else:
            record.write_text(json.dumps(spec, indent=2) + "\n")
        rows = sorted(rows, key=lambda r: (r["hop"], r["id"]))[
            args.shard :: args.shards
        ]
        for r in rows:
            assert [m["role"] for m in r["messages"]] == ["system", "user"]
            text = "\n\n".join(m["content"] for m in r["messages"]) + "\nAnswer:"
            r["ids"], r["letters"] = answers(tk, text, False)
        rows.sort(key=lambda r: len(r["ids"]))
        i = 0
        checked = False
        while i < len(rows):
            j = i + 1
            while (
                j < len(rows)
                and j - i < args.batch
                and (j + 1 - i) * len(rows[j]["ids"]) <= args.tokens
            ):
                j += 1
            batch = rows[i:j]
            part = dest / f"{args.shard}_{i:04d}.jsonl"
            # Assign intact batches by their first sorted row. A helper must
            # preserve the padding and batch sizes of the original run.
            if args.start <= i < args.end and not part.exists():
                records = infer(tk, model, batch, DEPTHS, 6, check=not checked)
                checked = True
                tmp = part.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(
                    "".join(json.dumps(x, allow_nan=False) + "\n" for x in records)
                )
                if part.exists():
                    assert tmp.read_bytes() == part.read_bytes()
                    tmp.unlink()
                else:
                    tmp.replace(part)
                print(suite, i, j, len(rows), flush=True)
            i = j


def score():
    rows = []
    for suite in ("fresh", "twelve"):
        src, _ = data(suite)
        records = [
            json.loads(line)
            for path in sorted((DEST / suite).glob("*.jsonl"))
            for line in path.read_text().splitlines()
        ]
        assert len(records) == len(src) and {r["id"] for r in records} == {
            r["id"] for r in src
        }
        for r in records:
            for depth in DEPTHS:
                x = r["scores"][str(depth)]
                gold = LETTERS[r["gold"]]
                options = x["option_logits"]
                rows.append(
                    dict(
                        id=r["id"],
                        hop=r["hop"],
                        depth=depth,
                        strict=x["text"] == gold,
                        first=x["first"] == gold,
                        choice=options.index(max(options)) == r["gold"],
                        valid=x["text"] in LETTERS and len(x["text"]) == 1,
                    )
                )
    df = pd.DataFrame(rows)
    tab = df.groupby(["hop", "depth"])
    assert (tab.size() == 500).all() and len(df) == 44000
    tab[["strict", "first", "choice", "valid"]].mean().to_csv(DEST / "accuracy.csv")
    df.to_csv(DEST / "cases.csv.gz", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--batch", type=int, default=28)
    p.add_argument("--tokens", type=int, default=9000)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=5000)
    p.add_argument(
        "--suite",
        choices=("fresh", "twelve"),
        help="Run one suite independently. The full run reuses its batches and scores both suites.",
    )
    args = p.parse_args()
    if (args.start, args.end) != (0, 5000):
        assert args.suite and 0 <= args.start < args.end <= 5000
    run(args)
    if args.shards == 1 and not args.suite:
        score()
