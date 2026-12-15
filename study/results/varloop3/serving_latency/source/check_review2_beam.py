"""Check whether the Inkling-V archive discrepancies depend on readout positions."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from audit_review_evidence import VAR, read_run
from loop_roles import batches, build
from restore_review_bridge import Capture, load
from review2_beam import OUT


@torch.inference_mode()
def replay(path):
    tk, lm = load(path)
    model = Capture(path, lm)
    data = build(SimpleNamespace(name=VAR, tk=tk, backend=tk.backend_tokenizer))
    old = read_run(VAR, "answer_pos")
    with gzip.open(OUT / (VAR + ".jsonl.gz"), "rt") as f:
        beam = {x["key"]: x for x in map(json.loads, f)}
    result = []
    for chunk in batches(data, 8):
        width = max(len(r["ids"]) for r in chunk)
        ids = torch.tensor(
            [r["ids"] + [tk.pad_token_id] * (width - len(r["ids"])) for r in chunk],
            device="cuda",
        )
        meta = SimpleNamespace(positions=range(ids.numel()), graph_variant="first")
        state, _ = model.recurrent_prepared(model.prefill(ids), meta, None)
        hidden = model.coda_hidden_prepared(state, meta, None)
        outputs = {}
        for mode in ["question_and_answer", "answer_only"]:
            ix = []
            for i, r in enumerate(chunk):
                if mode == "question_and_answer":
                    ix.extend(i * width + j for j in r["qpos"])
                ix.append(i * width + len(r["ids"]) - 1)
            z = lm.logit_softcap(lm.lm_head(hidden[ix]).float())
            last = [
                ix.index(i * width + len(r["ids"]) - 1) for i, r in enumerate(chunk)
            ]
            outputs[mode] = z[last].log_softmax(-1)
        for i, r in enumerate(chunk):
            k = r["key"]
            q, a = (z[i] for z in outputs.values())
            archived = old[k]["top10"][0]
            result.append(
                dict(
                    key=k,
                    beam=beam[k]["first"],
                    archive=archived[0],
                    question_and_answer=int(q.argmax()),
                    answer_only=int(a.argmax()),
                    archive_top_is_max=bool(q[archived[0]] == q.max()),
                    same_top5=set(q.topk(5).indices.tolist()) == set(archived[:5]),
                    beam_in_archive_top5=beam[k]["first"] in archived[:5],
                )
            )
    assert len(result) == 714
    with (OUT / "inkling_readout_check.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    replay(p.parse_args().weights)
