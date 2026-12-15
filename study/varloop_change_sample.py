"""Continue both alternatives at a reproducible sample of changed predictions."""

import argparse
import gzip
import json
import random
from pathlib import Path
from varloop_free import VAR, OUT

SOURCE = OUT / "native"
DEST = OUT / "changes"
SEED = 20261217
N = 100
LIMIT = 32


def sample():
    with gzip.open(SOURCE / "generations.jsonl.gz", "rt") as f:
        records = {r["key"]: r for r in map(json.loads, f) if r["stop"]}
    choices = [[], []]
    special = set(json.loads((SOURCE / "run.json").read_text())["special"].values())
    with gzip.open(SOURCE / "readouts.jsonl.gz", "rt") as f:
        for r in map(json.loads, f):
            k = r["key"]
            if k not in records:
                continue
            ids = records[k]["output_ids"]
            for i, (t, z) in enumerate(zip(ids, r["positions"], strict=True)):
                if t in special:
                    continue
                for j in (0, 1):
                    a, b = int(z[j][0]), int(z[j + 1][0])
                    if a != b:
                        choices[j].append((k, i, j + 1, a, b))
    assert [len(c) for c in choices] == [9092, 7136]
    rng = random.Random(SEED)
    return records, [item for c in choices for item in rng.sample(sorted(c), N)]


def run(weights, out):
    from convergence_infra_engine import InklingRunner
    from recurrent_serving import RecurrentServing
    from transformers import AutoTokenizer

    records, selected = sample()
    tk = AutoTokenizer.from_pretrained(weights)
    meta = json.loads((SOURCE / "run.json").read_text())
    assert (weights / "REVISION").read_text().strip() == meta["revision"]
    stops = {meta["special"][s] for s in ("end_message", "content_model_end_sampling")}
    inputs = []
    rows = []
    for index, (key, i, start, a, b) in enumerate(selected):
        row = records[key]
        before = row["output_ids"][:i]
        prefix = row["prompt_ids"] + before
        for t in [a, b]:
            inputs.append(prefix + [t])
        rows.append(dict(index=index, key=key, i=i, start=start, a=a, b=b))
    width = max(map(len, inputs))
    runner = InklingRunner(VAR, weights)
    assert (
        runner.cfg.loop_num_passes == 3 and width + LIMIT <= runner.cfg.sliding_window
    )
    runner.broadcast_warmup = runner.ink_direct = True
    batch = 40
    server = RecurrentServing(
        runner, inputs[0], 0, batch, False, False, width, LIMIT, depth=3, donor=3
    )
    assert len(inputs) % batch == 0
    out.mkdir(exist_ok=True, parents=True)
    with gzip.open(out / "branches.tmp", "wt") as f:
        for first in range(0, len(inputs), batch):
            chunk = inputs[first : first + batch]
            seqs = [[p[-1]] for p in chunk]
            for lane, p in enumerate(chunk):
                t = server.admit(lane, p, first + lane)
                if seqs[lane][-1] not in stops:
                    seqs[lane].append(t)
            for _ in range(LIMIT - 1):
                tokens, _ = server.replay()
                for seq, t in zip(seqs, tokens, strict=True):
                    if seq[-1] not in stops:
                        seq.append(t)
            for j in range(0, batch, 2):
                r = rows[(first + j) // 2]
                for label, seq in zip(("a", "b"), seqs[j : j + 2]):
                    assert seq[0] == r[label]
                    r[label + "_ids"] = seq
                    r[label + "_text"] = tk.decode(seq, skip_special_tokens=False)
                print(json.dumps(r, ensure_ascii=False), file=f)
            print("continuations", first + batch)
    (out / "branches.tmp").replace(out / "branches.jsonl.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--out", type=Path, default=DEST)
    args = p.parse_args()
    import torch

    with torch.inference_mode():
        run(args.weights, args.out)
