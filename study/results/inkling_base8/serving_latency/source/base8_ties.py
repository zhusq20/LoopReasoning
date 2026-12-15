"""Disentangle output projection and tied top-k selection on the same saved prompts."""

import gzip
import json
from types import SimpleNamespace
from pathlib import Path
import argparse
import pandas as pd
import torch
from loop_roles import build, batches, MAX_TOKENS
from review2_pass_c import load_engine
from score_base8 import BASE, RESULTS, OUT


@torch.inference_mode()
def check(weights):
    e = load_engine(BASE, weights)
    root = RESULTS / "loop_roles" / BASE
    dest = OUT / "matched_math"

    def read(p):
        return json.load(gzip.open(p, "rt"))

    ten = read(root / "answer_pos.json.gz")
    five = read(dest / "first_199999.json.gz")
    grid = read(root / "greedy.json.gz")
    audit = read(dest / "greedy_3.json.gz")
    e.pad = 199999
    rows = build(e)
    data = []
    for b, group in enumerate(batches(rows, 8)):
        m = e.model
        ids, n, h, _ = e._ink_setup([r["ids"] for r in group])
        ends = torch.tensor(
            [i * n + len(r["ids"]) - 1 for i, r in enumerate(group)], device="cuda"
        )
        positions = torch.tensor(
            [
                i * n + j
                for i, r in enumerate(group)
                for j in r["qpos"] + [len(r["ids"]) - 1]
            ],
            device="cuda",
        )
        lens = [len(r["qpos"]) + 1 for r in group]
        for d in range(3):
            meta = SimpleNamespace(
                positions=range(ids.numel()),
                graph_variant="first" if d == 0 else "later",
            )
            h, _ = m.recurrent_prepared(h, meta, None)
            z = m.coda_hidden_prepared(h, meta, None)

            def project(at):
                return m.lm.logit_softcap(m.lm.lm_head(z[at]).float())

            small = project(ends)
            big = project(positions)
            last = torch.stack([v[-1] for v in big.split(lens)])
            lp = torch.stack([v.log_softmax(-1)[-1].clone() for v in big.split(lens)])
            compare = dict(
                raw_argmax=small.argmax(-1),
                raw_batch5=small.topk(5).indices[:, 0],
                wide_batch5=last.topk(5).indices[:, 0],
                log_batch5=lp.topk(5).indices[:, 0],
                log_batch10=lp.topk(10).indices[:, 0],
                log_single5=torch.stack([v.topk(5).indices[0] for v in lp]),
                log_single10=torch.stack([v.topk(10).indices[0] for v in lp]),
                top_count=(small == small.amax(1, keepdim=True)).sum(1),
            )
            diff = (small - last).abs().amax(1).tolist()
            values = torch.stack(list(compare.values()), 1).tolist()
            for j, r in enumerate(group):
                k = r["key"]
                actual = dict(zip(compare, values[j], strict=True))
                assert actual["raw_batch5"] == five[k][d][0]
                assert actual["log_single10"] == ten[k]["top10"][d][0]
                data.append(dict(key=k, loop=d + 1, projection_error=diff[j], **actual))
            del big, lp, small, last
        if b % 20 == 0:
            print("batch", b, flush=True)
    table = pd.DataFrame(data)
    table.to_csv(dest / "ties.csv", index=False)
    reports = []
    for d, g in table.groupby("loop"):
        mismatch = g.raw_batch5 != g.log_single10
        stats = dict(
            loop=d,
            n=len(g),
            max_projection_error=g.projection_error.max(),
            ties=(g.top_count > 1).sum(),
            different=mismatch.sum(),
            different_without_tie=(mismatch & (g.top_count == 1)).sum(),
            projection=(g.raw_batch5 != g.wide_batch5).sum(),
            normalization=(g.wide_batch5 != g.log_batch5).sum(),
            k_in_batch=(g.log_batch5 != g.log_batch10).sum(),
            k_single=(g.log_single5 != g.log_single10).sum(),
            batch_at5=(g.log_batch5 != g.log_single5).sum(),
            batch_at10=(g.log_batch10 != g.log_single10).sum(),
            argmax_vs_five=(g.raw_argmax != g.raw_batch5).sum(),
            argmax_vs_ten=(g.raw_argmax != g.log_single10).sum(),
        )
        reports.append(stats)
        print(stats, flush=True)
    pd.DataFrame(reports).to_csv(dest / "ties_summary.csv", index=False)
    out = []
    for r in rows[:16]:
        seq = r["ids"].copy()
        tokens = []
        for i in range(MAX_TOKENS):
            z = list(e.run([seq], 3, [[len(seq) - 1]]))[-1][0][0][-1]
            t = int(z.argmax())
            if i == 0:
                tied = torch.where(z == z.max())[0].tolist()
            if not bool(e.first_digit[t] if i == 0 else e.digit_start[t]):
                break
            tokens.append(t)
            seq.append(t)
        a = e.backend.decode(tokens).strip() or None
        k = r["key"]
        out.append(
            dict(
                key=k,
                single=a,
                manuscript=grid[k][2]["answer"],
                review=audit[k][2]["answer"],
                single_top_ties=tied,
                single_matches=(a == grid[k][2]["answer"]),
            )
        )
    pd.DataFrame(out).to_csv(dest / "single_check.csv", index=False)
    print("single", sum(r["single_matches"] for r in out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    check(p.parse_args().weights)
