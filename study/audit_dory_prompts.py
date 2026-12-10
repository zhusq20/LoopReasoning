"""Paired audit of the historical Dory newline; never overwrite historical results."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

import loop_roles
import token_positions
import token_rollout
from data import ROOT
from loop_roles_data import answer_tokens
from loop_roles_engine import Engine

NAME = "dory1.0-4b-bf16"
OUT = ROOT / "results/dory_prompt_audit"


def native_boundary(text):
    assert text.count("</think>\n") == 1
    return text.replace("</think>\n", "</think>", 1)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def alignment(e):
    source = ROOT / f"results/token_positions/{NAME}.jsonl.gz"
    with gzip.open(source, "rt") as stream:
        archived = [json.loads(line) for line in stream]
    lookup = {r["id"]: r for r in token_positions.records()}
    counts = Counter()
    for row in archived:
        prepared = token_positions.prepare(lookup[row["id"]], row["mode"], NAME, e.tk, False)
        for key in ("text", "ids"):
            assert prepared[key] == row[key], (row["id"], row["mode"], key)
        enc = e.backend.encode(row["text"], add_special_tokens=False)
        assert len(prepared["targets"]) == len(row["targets"])
        for target, old in zip(prepared["targets"], row["targets"], strict=True):
            assert all(old[k] == v for k, v in target.items())
            assert enc.ids[target["at"] + 1] == target["target"]
            assert target["at"] < len(row["ids"])
            counts[row["mode"] + "_targets"] += 1
        counts[row["mode"] + "_items"] += 1
    result = dict(counts, archived_text_ids_and_targets_exact=True,
                  next_token_index_verified=True)
    dump(OUT / "alignment.json", result)
    return result


def direct(e, batch):
    old_rows = loop_roles.build(e)
    new_rows = []
    for row in old_rows:
        prompt = native_boundary(row["prompt"])
        prefix, _ = answer_tokens(e.backend, prompt, row["values"][-1])
        # Every question readout is before the removed newline.
        assert all(prefix[p + 1] == row["ids"][p + 1] for p in row["qpos"])
        assert all(prefix[:p + 2] == row["ids"][:p + 2] for p in row["qpos"])
        for candidate in row["cands"]:
            pfx, ids = answer_tokens(e.backend, prompt, candidate)
            assert pfx == prefix and ids == row["cands"][candidate]
        new_rows.append(dict(row, prompt=prompt, ids=prefix))
    predictions = {}
    for condition, rows in (("extra_newline", old_rows), ("native_boundary", new_rows)):
        first = {}
        for chunk in loop_roles.batches(rows, batch):
            seqs = [r["ids"] for r in chunk]
            for k, (zs, _) in enumerate(e.run(seqs, e.K, [[len(x)-1] for x in seqs]), 1):
                for r, z in zip(chunk, zs, strict=True):
                    first.setdefault(r["key"], []).append(int(z[0].argmax()))
        print("direct first tokens", condition, len(first), flush=True)
        answers = loop_roles.pass_b(e, rows, batch, first)
        predictions[condition] = answers
        with gzip.open(OUT / f"direct_{condition}.json.gz", "wt") as stream:
            json.dump(answers, stream)
    with gzip.open(ROOT / f"results/loop_roles/{NAME}/greedy.json.gz", "rt") as stream:
        archived = json.load(stream)
    summary = []
    for k in range(e.K):
        old = [predictions["extra_newline"][r["key"]][k]["answer"] for r in old_rows]
        new = [predictions["native_boundary"][r["key"]][k]["answer"] for r in old_rows]
        gold = [r["values"][-1] for r in old_rows]
        previous = [archived[r["key"]][k]["answer"] for r in old_rows]
        summary.append(dict(loop=k+1, items=len(old),
                            extra_newline_correct=sum(a == b for a, b in zip(old, gold)),
                            native_boundary_correct=sum(a == b for a, b in zip(new, gold)),
                            changed=sum(a != b for a, b in zip(old, new)),
                            fixes=sum(a != c and b == c for a, b, c in zip(old, new, gold)),
                            losses=sum(a == c and b != c for a, b, c in zip(old, new, gold)),
                            extra_newline_nonnumeric=sum(a is None for a in old),
                            native_boundary_nonnumeric=sum(a is None for a in new),
                            historical_correct=sum(a == b for a, b in zip(previous, gold)),
                            historical_answer_agreement=sum(a == b for a, b in zip(previous, old))))
    write_csv(OUT / "direct_summary.csv", summary)
    return summary


def reference(e, batch):
    rows = []
    for item in token_positions.records():
        old = token_positions.prepare(item, "worked", NAME, e.tk, False)
        new_text = native_boundary(old["text"])
        enc = e.backend.encode(new_text, add_special_tokens=False)
        # Align by character offsets, not by assuming that removal is one token.
        old_enc = e.backend.encode(old["text"], add_special_tokens=False)
        removed = old["text"].index("</think>\n") + len("</think>")
        selected = [next(t for t in old["targets"] if t["role"].startswith("solution"))]
        selected += [next(t for t in old["targets"] if t["role"] == role)
                     for role in ("mid_result", "final_result")]
        new_sites = []
        for target in selected:
            a, b = old_enc.offsets[target["at"] + 1]
            assert a > removed
            j = next(j for j, span in enumerate(enc.offsets) if span == (a-1, b-1))
            assert enc.ids[j] == target["target"]
            new_sites.append(j-1)
        stop_a, stop_b = max(t["at"] for t in selected)+1, max(new_sites)+1
        rows.append(dict(id=item["id"], old=old["ids"][:stop_a], new=enc.ids[:stop_b],
                         sites_a=[t["at"] for t in selected], sites_b=new_sites,
                         targets=[t["target"] for t in selected]))
    observations = []
    for start in range(0, len(rows), batch):
        chunk = rows[start:start+batch]
        outputs = {}
        for condition, field, sites in (("extra_newline", "old", "sites_a"),
                                         ("native_boundary", "new", "sites_b")):
            outputs[condition] = []
            for zs, _ in e.run([r[field] for r in chunk], 2, [r[sites] for r in chunk]):
                outputs[condition].append([(z.argmax(-1).tolist(),
                    z.log_softmax(-1)[torch.arange(3, device="cuda"), r["targets"]].exp().tolist())
                    for r, z in zip(chunk, zs, strict=True)])
        for i, row in enumerate(chunk):
            for k in range(2):
                for j, site in enumerate(("first_solution_token", "mid_first_token", "final_first_token")):
                    a, b = (outputs[c][k][i] for c in ("extra_newline", "native_boundary"))
                    observations.append(dict(id=row["id"], loop=k+1, site=site, target=row["targets"][j],
                        extra_newline_top=a[0][j], native_boundary_top=b[0][j],
                        extra_newline_target_p=a[1][j], native_boundary_target_p=b[1][j]))
        print("reference", start+len(chunk), len(rows), flush=True)
    write_csv(OUT / "reference_positions.csv", observations)


def rollout(e):
    original = token_rollout.prompt_text
    summary = []
    for condition in ("extra_newline", "native_boundary"):
        dest = OUT / condition
        dest.mkdir(exist_ok=True)
        token_rollout.DEST = dest
        if condition == "native_boundary":
            token_rollout.prompt_text = lambda *a, **kw: native_boundary(original(*a, **kw))
        try:
            token_rollout.run(NAME, Path(e.tk.name_or_path), 4, loaded=(e.model, e.tk))
        finally:
            token_rollout.prompt_text = original
        path = dest / f"{NAME}_rollout.jsonl"
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        steps = [s for r in rows for s in r["steps"]]
        summary.append(dict(condition=condition, questions=len(rows), positions=len(steps),
                            same_top=sum(s["top"][0] == s["top"][1] for s in steps),
                            same_draw=sum(s["draws"][0] == s["draws"][1] for s in steps),
                            mean_collision=sum(s["collision"] for s in steps)/len(steps)))
    write_csv(OUT / "rollout_summary.csv", summary)
    return summary


@torch.inference_mode()
def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), ROOT / "token_positions.py", ROOT / "token_rollout.py",
               ROOT / "loop_roles.py", ROOT / "loop_roles_engine.py"]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    import transformers
    dump(OUT / "run.json", dict(weights=str(args.weights), torch=torch.__version__,
         transformers=transformers.__version__, batch=args.batch, source_sha256=hashes,
         conditions=["historical extra newline", "remove only the newline after </think>"],
         direct_loops=list(range(1, 9)), reference_loops=[1, 2],
         rollout=dict(questions=32, max_new_tokens=32, question_seed=219, sampling_seed=17892,
                      batch=4, temperature=1, appended_sample_loop=2), status="running"))
    e = Engine(NAME, args.weights)
    print("alignment", alignment(e), flush=True)
    print("direct", direct(e, args.batch), flush=True)
    reference(e, args.batch)
    print("rollout", rollout(e), flush=True)
    manifest = json.loads((OUT / "run.json").read_text())
    manifest["status"] = "complete"
    dump(OUT / "run.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    main(parser.parse_args())
