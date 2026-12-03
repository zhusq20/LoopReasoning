"""Audit tokenizer-dependent eligibility and text-region sizes over the full corpus."""

import argparse
import csv
import gzip
import io
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

OUT = Path(__file__).resolve().parent / "results/section5_grid"


def aligned(offsets, units, bos):
    ends = np.fromiter((u[1] for u in units), dtype=np.int32, count=len(units))
    offsets = np.array(offsets, dtype=np.int32)
    valid = offsets[:, 0] != offsets[:, 1]
    starts = ends.searchsorted(offsets[valid, 0], side="right")
    lasts = ends.searchsorted(offsets[valid, 1], side="left")
    positions = np.flatnonzero(valid) + int(bos)
    assert max(lasts) < len(units)
    single = (starts == lasts) & (positions > 0)
    covered = np.bincount(starts[single], minlength=len(units)) > 0
    dirty = ~single
    diffs = np.bincount(starts[dirty], minlength=len(units) + 1) - np.bincount(
        lasts[dirty] + 1, minlength=len(units) + 1
    )
    return covered & (np.cumsum(diffs)[:-1] == 0)


def run(args):
    sources = json.loads(args.provenance.read_text())["models"]
    tokenizers = {
        model: Tokenizer.from_file(str(Path(info["model_dir"]) / "tokenizer.json"))
        for model, info in sources.items()
    }
    bos = {}
    verified = {}
    for model, tk in tokenizers.items():
        with sqlite3.connect(
            f"file:{args.pilot / (model + '.db')}?mode=ro", uri=True
        ) as con:
            verified[model] = {}
            for ds, idx, b in con.execute("SELECT * FROM records"):
                with np.load(io.BytesIO(b)) as raw:
                    verified[model][ds, idx] = (
                        int(raw["ntokens"]),
                        raw["clean"].copy(),
                    )
    counts = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    lengths = defaultdict(list)
    region_counts = defaultdict(list)
    for line in gzip.open(args.corpus, "rt"):
        row = json.loads(line)
        ds, idx, units = row["dataset"], row["index"], row["units"]
        labels = np.array([u[2] for u in units])
        cats = {k: (labels == k) for k in set(labels)}
        masks = []
        for m, tk in tokenizers.items():
            enc = tk.encode(row["text"], add_special_tokens=False)
            if m not in bos:
                bos[m] = verified[m][ds, idx][0] - len(enc.ids)
                assert bos[m] in (0, 1)
            clean = aligned(enc.offsets, units, bos[m])
            if (ds, idx) in verified[m]:
                ntokens, expected = verified[m][ds, idx]
                assert len(enc.ids) + bos[m] == ntokens and np.array_equal(
                    clean, expected
                )
            masks.append(clean)
            lengths[m, ds].append(len(enc.ids) + bos[m])
            if "passages" in row:
                endpoints = np.asarray(([(0, 0)] if bos[m] else []) + enc.offsets[:-1])
                for cat in ("support", "control", "question"):
                    inside = np.zeros(len(endpoints), dtype=bool)
                    for a, b, k in row["passages"] + [
                        [row["question_start"], len(row["text"]), "question"]
                    ]:
                        if k == cat:
                            inside |= (endpoints[:, 1] > a) & (endpoints[:, 0] < b)
                    region_counts[m, ds, cat].append(inside.mean())
        common = np.logical_and.reduce(masks)
        for m, mask in zip([*tokenizers, "all ten"], [*masks, common]):
            for k, sel in cats.items():
                a = int(mask[sel].sum())
                b = int(sel.sum())
                counts[m, ds, "full", k] += (a, b)
                if row["skip"]:
                    counts[m, ds, "skip", k] += (a, b)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "units.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "tokenizer",
                "dataset",
                "scope",
                "category",
                "clean_units",
                "all_units",
                "clean_fraction",
            ]
        )
        for key, (a, b) in sorted(counts.items()):
            w.writerow([*key, a, b, a / b])
    with (args.out / "lengths.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "dataset",
                "texts",
                "includes_bos",
                "median_tokens",
                "max_tokens",
                "texts_over_1024",
            ]
        )
        for (m, ds), v in lengths.items():
            w.writerow(
                [
                    m,
                    ds,
                    len(v),
                    bos[m],
                    np.median(v),
                    max(v),
                    int((np.array(v) > 1024).sum()),
                ]
            )
    with (args.out / "regions.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["model", "dataset", "region", "texts", "mean_input_token_fraction"])
        for key, v in sorted(region_counts.items()):
            w.writerow([*key, len(v), np.mean(v)])
    print("Checked all tokenizers against their 32 GPU records", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", required=True, type=Path)
    p.add_argument("--corpus", type=Path, default=OUT / "corpus/texts.jsonl.gz")
    p.add_argument("--out", type=Path, default=OUT / "alignment")
    p.add_argument("--provenance", type=Path, default=OUT / "provenance.json")
    run(p.parse_args())
