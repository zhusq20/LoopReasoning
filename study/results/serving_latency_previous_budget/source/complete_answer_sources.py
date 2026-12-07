"""Link the paper's archived complete greedy numbers to the first-pass candidates."""

import argparse
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer
from loop_roles import build
from loop_roles_engine import DEPTHS
from score_loop_evidence import OUT, write_csv


def score(name, path):
    if name.startswith(("tml", "inkling", "dory")):
        from transformers import AutoTokenizer

        tk = AutoTokenizer.from_pretrained(path)
    else:
        tk = Tokenizer.from_file(str(path / "tokenizer.json"))
    problems = build(
        SimpleNamespace(name=name, tk=tk, backend=getattr(tk, "backend_tokenizer", tk))
    )
    folder = OUT.parent / "loop_roles" / name

    def read(key):
        with gzip.open(folder / f"{key}.json.gz", "rt") as stream:
            return json.load(stream)

    generated, positions, candidates = (
        read(k) for k in ("greedy", "answer_pos", "cands")
    )
    ref = DEPTHS[name][0]
    rows = []
    for q in problems:
        key = q["key"]
        gold = q["values"][-1]
        tokens = q["cands"][gold]
        j = list(q["cands"]).index(gold)
        a = positions[key]
        rank = a["cand_first_rank"][0][j]
        if tokens[0] in a["top10"][0]:
            stored = a["top10"][0].index(tokens[0]) + 1
            assert rank <= stored
        # Candidate order in pass C varies with answer length. Compare by name.
        vals = candidates[key]
        assert set(vals) == set(q["cands"])
        rows.append(
            dict(
                id=key,
                answer_tokens=len(tokens),
                correct1=generated[key][0]["answer"] == gold,
                correctT=generated[key][ref - 1]["answer"] == gold,
                rank_first=rank,
                ranks=[step[j] for step in a["cand_first_rank"][:ref]],
                shortlists=a["top10"][:ref],
                top10=a["top10"][0],
                gold_first=tokens[0],
                n_candidates=len(vals),
                complete_rank_1=1 + sum(s[0] > vals[gold][0] for s in vals.values()),
                complete_rank_T=1
                + sum(s[ref - 1] > vals[gold][ref - 1] for s in vals.values()),
            )
        )
    summary = []
    token_sources = []
    trajectories = []
    for subset in ("all", "single", "multi"):
        items = [
            r
            for r in rows
            if subset == "all" or (r["answer_tokens"] == 1) == (subset == "single")
        ]
        if not items:
            continue
        gains = [r for r in items if not r["correct1"] and r["correctT"]]
        n = len(gains)
        first = [r["complete_rank_1"] for r in gains]
        last = [r["complete_rank_T"] for r in gains]
        raw_ranks = np.array([r["ranks"] for r in items])
        top = np.array([r["shortlists"] for r in items])
        gold = np.array([r["gold_first"] for r in items])[:, None]
        first_correct = top[:, :, 0] == gold
        token_gains = ~first_correct[:, 0] & first_correct[:, -1]
        lost = first_correct[:, 0] & ~first_correct[:, -1]
        base = dict(model=name, ref=ref, subset=subset, n=len(items))
        for k in (1, 5, 10, 20):
            inside = (
                (top[:, :, :k] == gold[:, :, None]).any(2)
                if k <= 10
                else raw_ranks <= k
            )
            n_gain = int(token_gains.sum())
            early = int(inside[token_gains, 0].sum())
            token_sources.append(
                dict(
                    **base,
                    k=k,
                    wrong_to_right=n_gain,
                    right_to_wrong=int(lost.sum()),
                    gained_inside=early,
                    gained_outside=n_gain - early,
                    net_inside=early - int(inside[lost, 0].sum()),
                    net_outside=n_gain - early - int((~inside[lost, 0]).sum()),
                    R=early / n_gain if n_gain else None,
                )
            )
            for t in range(ref):
                trajectory = raw_ranks[token_gains, t]
                q = np.quantile(trajectory, [0.25, 0.5, 0.75]) if n_gain else [None] * 3
                trajectories.append(
                    dict(
                        **base,
                        k=k,
                        loop=t + 1,
                        oracle_hits=int(inside[:, t].sum()),
                        oracle_rate=inside[:, t].mean(),
                        entered_since_first=int((~inside[:, 0] & inside[:, t]).sum()),
                        left_since_first=int((inside[:, 0] & ~inside[:, t]).sum()),
                        gained_rank_q25=q[0],
                        gained_rank_median=q[1],
                        gained_rank_q75=q[2],
                    )
                )
            hits = sum(
                (r["gold_first"] in r["top10"][:k]) if k <= 10 else r["rank_first"] <= k
                for r in gains
            )
            summary.append(
                dict(
                    model=name,
                    ref=ref,
                    subset=subset,
                    n=len(items),
                    k=k,
                    correct1=sum(r["correct1"] for r in items),
                    correctT=sum(r["correctT"] for r in items),
                    wrong_to_right=n,
                    right_to_wrong=sum(
                        r["correct1"] and not r["correctT"] for r in items
                    ),
                    gold_first_in_early_topk=hits,
                    share=hits / n if n else None,
                    median_candidate_count_on_gains=np.median(
                        [r["n_candidates"] for r in gains]
                    )
                    if n
                    else None,
                    median_complete_candidate_rank1=np.median(first) if n else None,
                    median_complete_candidate_rankT=np.median(last) if n else None,
                )
            )
    return summary, token_sources, trajectories


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", nargs="+", metavar="MODEL=DIRECTORY")
    args = p.parse_args()
    tables = [[], [], []]
    for spec in args.weights:
        name, path = spec.split("=", 1)
        for table, results in zip(tables, score(name, Path(path))):
            table.extend(results)
    for filename, rows in zip(
        ("complete_answer_sources", "paper_token_sources", "paper_token_trajectories"),
        tables,
    ):
        write_csv(OUT / (filename + ".csv"), rows)
