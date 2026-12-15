"""Quantify the three-loop numerical sensitivity to batching using native single examples."""

import argparse
import gzip
import json
from pathlib import Path

import pandas as pd
import torch
from loop_roles import build, batches, MAX_TOKENS
from review2_pass_c import load_engine
from score_base8 import BASE, RESULTS, OUT, R


@torch.inference_mode()
def run(path):
    dest = OUT / "matched_math"
    e = load_engine(BASE, path)
    m = e.model
    m.tm.config.loop_num_passes = R
    rows = build(e)
    raw = json.load(gzip.open(RESULTS / "loop_roles" / BASE / "greedy.json.gz", "rt"))
    prior = json.load(gzip.open(dest / "greedy_3.json.gz", "rt"))
    tips = pd.read_csv(dest / "ties.csv").query("loop==3").set_index("key")
    native = []
    for batch in batches(rows, 8):
        if not any(q["key"] == "GSM8K:4" for q in batch):
            continue
        for part in [batch, [r for r in batch if r["key"] == "GSM8K:4"]]:
            seqs = [r["ids"] for r in part]
            ids, n, _, _ = e._ink_setup(seqs)
            j = next(i for i, r in enumerate(part) if r["key"] == "GSM8K:4")
            positions = [[len(seq) - 1] for seq in seqs]
            target = torch.tensor(positions, device="cuda").flatten()
            score = torch.cat(list(e.run(seqs, 3, positions))[-1][0])
            ref = m.lm(input_ids=ids, use_cache=False, logits_to_keep=target).logits
            ref = ref[torch.arange(len(part)), torch.arange(len(part))].float()
            error = float((score - ref).abs().max())
            assert error < 1e-4
            z = ref[j]
            v, t = z.float().topk(5)
            native.append(
                dict(
                    batch=len(part),
                    length=n,
                    max_abs=error,
                    top=[e.backend.decode([u]) for u in t.tolist()],
                    scores=v.tolist(),
                )
            )
    (dest / "single_validation.json").write_text(json.dumps(native, indent=2) + "\n")
    print(native, flush=True)
    cases = []
    for i, q in enumerate(rows):
        key = q["key"]
        ids = q["ids"].copy()
        vals = []
        for j in range(MAX_TOKENS + 1):
            logits = m.lm(
                input_ids=torch.tensor([ids], device="cuda"),
                use_cache=False,
                logits_to_keep=1,
            ).logits[0, -1]
            t = int(logits.argmax())
            if j == 0:
                first = t
                ties = int((logits == logits[t]).sum())
            if not bool(e.first_digit[t] if j == 0 else e.digit_start[t]):
                how = "done" if vals else "nonnumeric"
                break
            vals.append(t)
            ids.append(t)
        else:
            how = "truncated"
        answer = e.backend.decode(vals).strip() if how == "done" else None

        def same(g):
            b = g[key][2]
            return (answer, how) == (
                b["answer"] if b["how"] == "done" else None,
                b["how"],
            )

        cases.append(
            dict(
                key=key,
                how=how,
                answer=answer,
                correct=answer == q["values"][-1],
                first=first,
                ties=ties,
                batch_ties=tips.at[key, "top_count"],
                first_same_argmax=first == tips.at[key, "raw_argmax"],
                same_manuscript=same(raw),
                same_review=same(prior),
            )
        )
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)
    frame = pd.DataFrame(cases)
    assert len(frame) == 714
    frame.to_csv(dest / "native_single.csv", index=False)
    print(
        frame[["correct", "first_same_argmax", "same_manuscript", "same_review"]].sum()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    run(p.parse_args().weights)
