"""Token changes, tail effects, additivity and held-out cell selection for skip interventions."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from section5_grid_summary import interval, records, resamples, unit_labels
from section5_grid_stats import OUT


def main(args):
    labels = {}
    for line in gzip.open(OUT / "corpus/texts.jsonl.gz", "rt"):
        row = json.loads(line)
        if row["skip"]:
            labels[row["dataset"], row["index"]] = unit_labels(row)
    groups = {}
    add = {}
    sensitivity = {}
    for meta, key, d in records(args.skip):
        n = len(meta["grid"])
        ids = d["unit_ids"]
        label, back, first_word = labels[key]
        first = np.flatnonzero(label == "answer")[:1]
        counts = d["unit_token_counts"]
        tokens = counts.sum()
        selectors = {
            k: (label[ids] == k)
            for k in (
                "computed",
                "copy",
                "ordinary",
                "answer",
                "repeated_result",
                "final",
            )
        }
        selectors["first_answer_word"] = ids == first_word
        selectors["first_answer"] = np.isin(ids, first)
        selectors["scored"] = np.ones(len(ids), bool)
        for arm in ("all", "front", "back"):
            if arm not in d:
                continue
            delta = d[arm][:n]
            flips = np.unpackbits(d[arm + "_flips"][:n], axis=1, count=int(tokens))
            for cat, mask in selectors.items():
                sel = mask if arm == "all" else mask & back[ids]
                if not sel.any():
                    continue
                data = groups.setdefault(
                    (arm, cat),
                    dict(
                        units=[],
                        changed=np.zeros(n),
                        tokens=0,
                        per_text=[],
                        means=[[], []],
                    ),
                )
                v = delta[:, sel]
                token_mask = np.repeat(sel, counts)
                changed = flips[:, token_mask].sum(1)
                data["units"].append(v)
                data["changed"] += changed
                data["tokens"] += int(token_mask.sum())
                data["per_text"].append(changed / token_mask.sum())
                data["means"][key[1] % 2].append(v.mean(1))
        if "front" in d and "back" in d:
            for cat, mask in selectors.items():
                sel = mask & back[ids]
                if sel.any():
                    add.setdefault(cat, []).append(
                        [d[k][:n, sel].mean() for k in ("all", "front", "back")]
                    )
    if args.reference:
        reference = records(args.skip)
        current = next(reference, None)
        for _, key, d in records(args.reference):
            while current and current[1] < key:
                current = next(reference, None)
            if not current or current[1] != key:
                raise ValueError(("No BF16 reference", key))
            src = current[2]
            assert np.array_equal(d["unit_ids"], src["unit_ids"])
            for k in ("all", "front", "back"):
                delta = d[k] - src[k]
                sensitivity.setdefault(k, []).append(
                    (delta.mean(), np.abs(delta).mean(), np.abs(delta).max())
                )
        report = []
        for k, rows in sensitivity.items():
            v = np.array(rows)
            report.append(
                dict(
                    where=k,
                    texts=len(rows),
                    mean_signed_difference_nat=v[:, 0].mean(),
                    mean_absolute_difference_nat=v[:, 1].mean(),
                    max_absolute_difference_nat=v[:, 2].max(),
                )
            )
        pd.DataFrame(report).to_csv(args.out / "replay.csv", index=False)
    grid = pd.DataFrame(meta["grid"], columns=["stage", "loop", "physical", "layer"])
    grid["physical"] += 1
    per_cell = []
    picks = []
    ratios = []
    for (arm, cat), data in groups.items():
        # Taking quantiles one cell at a time avoids a second large packed matrix.
        # Subsets overlap, so the pooled "scored" record only needs flip and selection rates.
        q = (
            [
                np.quantile(np.concatenate([item[i] for item in data["units"]]), 0.95)
                for i in range(n)
            ]
            if cat != "scored"
            else [np.nan] * n
        )
        textflip = np.mean(data["per_text"], axis=0)
        for i in range(n):
            per_cell.append(
                dict(
                    where=arm,
                    subset=cat,
                    **grid.iloc[i].to_dict(),
                    loss_p95_nat=q[i],
                    changed_tokens=int(data["changed"][i]),
                    scored_tokens=data["tokens"],
                    changed_fraction=textflip[i],
                    pooled_changed_fraction=data["changed"][i] / data["tokens"],
                )
            )
        if all(len(part) > 1 for part in data["means"]):
            train, test = [np.stack(part) for part in data["means"]]
            picked = int(train.mean(0).argmax())
            ci = interval(
                np.fromiter(
                    (x[0] for x in resamples(test[:, picked : picked + 1], args.draws)),
                    dtype=float,
                )
            )
            picks.append(
                dict(
                    where=arm,
                    subset=cat,
                    even_texts=len(train),
                    odd_texts=len(test),
                    **grid.iloc[picked].to_dict(),
                    **ci,
                )
            )
    for cat, rows in add.items():
        v = np.stack(list(resamples(np.asarray(rows), args.draws)))
        ratio = (v[:, 1] + v[:, 2]) / v[:, 0]
        ratios.append(
            dict(
                subset=cat,
                texts=len(rows),
                all_nat=v[0, 0],
                front_nat=v[0, 1],
                back_nat=v[0, 2],
                **interval(ratio),
            )
        )
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in (
        ("tail_and_flips", per_cell),
        ("heldout_cells", picks),
        ("additivity", ratios),
    ):
        pd.DataFrame(rows).to_csv(
            args.out / (name + ".csv"), index=False, float_format="%.8g"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("skip", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--draws", type=int, default=2000)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    main(args)
