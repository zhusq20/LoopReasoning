"""Inspect Dory's answer boundary with and without an extra newline after its template."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import torch

from data import ROOT
from loop_roles_engine import Engine
from paired_multihop_convergence import prepare


@torch.inference_mode()
def main(weights, full=False):
    engine = Engine("dory1.0-4b-bf16", weights)
    rows = [json.loads(s) for s in (ROOT / "data/natural_khop.jsonl").read_text().splitlines()]
    selected = [rows[0]] + [next(r for r in rows if r["arm"] == "composed" and r["k"] == k)
                             for k in (2, 3, 4)]
    results = []
    for row in selected:
        prepared = prepare(engine, row)
        native = engine.backend.decode(prepared["ids"], skip_special_tokens=False)
        assert engine.backend.encode(native, add_special_tokens=False).ids == prepared["ids"]
        result = dict(id=row["id"], arm=row["arm"], prompt=native,
                      letters=[(c, engine.backend.decode([c])) for c in prepared["choices"]])
        for name, text in (("with_extra_newline", native + "\n"), ("native_boundary", native)):
            ids = engine.tk(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            logits = engine.model(input_ids=ids, use_cache=False).logits[0, -1].float()
            values, indices = logits.topk(10)
            generated = engine.model.generate(ids, max_new_tokens=16, do_sample=False, use_cache=True)
            result[name] = dict(
                top10=[(int(i), engine.backend.decode([int(i)], skip_special_tokens=False), float(v))
                       for i, v in zip(indices, values)],
                generation=engine.tk.decode(generated[0, ids.shape[1]:], skip_special_tokens=False),
            )
        results.append(result)
    dest = ROOT / "results/paired_multihop/dory_format_diagnostic"
    dest.mkdir(exist_ok=True)
    (dest / "native_boundary_check.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    if full:
        with gzip.open(dest.parent / "dory1.0-4b-bf16.csv.gz", "rt") as stream:
            reference = {int(r["id"]): int(r["pred"]) for r in csv.DictReader(stream)
                         if int(r["loop"]) == 2}
        prepared = [prepare(engine, r) for r in rows]
        observations = []
        # Match the main run's padded batch shapes and validate its loop-2
        # predictions against separate, official two-loop whole-model forwards.
        for composed in (False, True):
            subset = sorted((r for r in prepared if (r["arm"] == "composed") == composed),
                            key=lambda r: len(r["ids"]))
            for start in range(0, len(subset), 8):
                batch = subset[start:start+8]
                n = max(len(r["ids"]) for r in batch)
                ids = torch.tensor([r["ids"] + [engine.pad]*(n-len(r["ids"])) for r in batch], device="cuda")
                logits = engine.model(input_ids=ids, use_cache=False).logits
                for row, output in zip(batch, logits):
                    score = output[len(row["ids"])-1].float()
                    chosen = int(score[row["choices"]].argmax())
                    assert chosen == reference[row["id"]], row["id"]
                    first = int(score.argmax())
                    observations.append(dict(id=row["id"], arm=row["arm"], gold=row["gold"],
                                             five_choice_pred=chosen, top_id=first,
                                             top_text=engine.backend.decode([first], skip_special_tokens=False),
                                             top_is_letter=first in row["choices"],
                                             candidate_mass=float(score.softmax(0)[row["choices"]].sum())))
        with (dest.parent / "dory1.0-4b-bf16_readout_check.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=observations[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(observations)
        print("All 1,084 loop-2 five-choice predictions match the official two-loop forward.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--full", action="store_true", help="Check all loop-2 predictions and unrestricted first tokens.")
    args = parser.parse_args()
    main(args.weights, args.full)
