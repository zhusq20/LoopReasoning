"""Measure the next-token distributions after each pass on VarLoop's own prefixes."""

import argparse
import fcntl
import gzip
import hashlib
import json
import time
from pathlib import Path

import torch
from varloop_free import OUT, ROOT, VAR, cohort
from review2_pass_c import load_engine


def summarize(logits, tokens):
    # The top index follows the same first-maximum tie rule as generation.
    top = logits.argmax(-1)
    values = logits.topk(2, dim=-1).values
    p = logits.softmax(-1)
    return torch.stack(
        [
            top,
            p.max(-1).values,
            torch.special.entr(p).sum(-1),
            values[:, 0] - values[:, 1],
            p.gather(1, tokens[:, None])[:, 0],
        ],
        -1,
    )


def groups(out, follow):
    """Use the same batches during live generation and offline reruns."""
    final = out / "generations.jsonl.gz"
    done = []
    size = 120 if json.loads((out / "run.json").read_text()).get("native") else 714
    while len(done) < 714:
        end = min(len(done) + size, 714)
        if follow and not final.exists():
            try:
                lines = (out / "generations.tmp").read_bytes().splitlines(keepends=True)
            except FileNotFoundError:
                time.sleep(1)
                continue
            if end == 714 or len(lines) < end or not lines[end - 1].endswith(b"\n"):
                time.sleep(2)
                continue
        else:
            with gzip.open(final, "rb") as f:
                lines = f.readlines()
            assert len(lines) == 714 and lines[: len(done)] == done
        yield list(map(json.loads, lines[len(done) : end]))
        done = lines[:end]


@torch.inference_mode()
def run(weights, out, follow):
    meta = json.loads((out / "run.json").read_text())
    ref = json.loads((ROOT / "results/section5_grid/provenance.json").read_text())[
        "models"
    ][VAR]
    assert meta["revision"] == ref["revision"] and meta["model"] == VAR
    for name, digest in ref["files_sha256"].items():
        with (weights / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest, name
    engine = load_engine(VAR, weights)
    assert engine.R == 3
    expected = {r["key"]: r for r in cohort(engine.tk, meta.get("native", False))}
    batch = 6
    audit = dict(
        batch=batch,
        position_fields=[
            "top_id",
            "top_probability",
            "entropy_nats",
            "margin_logits",
            "emitted_probability",
        ],
    )
    with gzip.open(out / "readouts.tmp", "wt", compresslevel=4) as f:
        for rows in groups(out, follow):
            for r in rows:
                original = expected.pop(r["key"])
                assert original.items() <= r.items()
                ids = r["output_ids"]
                assert not set(ids[:-1]).intersection(meta["stops"])
                assert (ids[-1] == r["stop"] and ids[-1] in meta["stops"]) or (
                    r["stop"] is None
                    and ids[-1] not in meta["stops"]
                    and len(ids) == meta["cap"]
                )
                r["input"] = r["prompt_ids"] + ids[:-1]
            rows.sort(key=lambda r: len(r["input"]))
            if "native_max_errors" not in audit:
                sample = [rows[i]["input"] for i in (0, len(rows) // 2)]
                errors = [engine.verify_ink(sample, k) for k in (1, 2, 3)]
                print("native max errors", errors)
                assert max(errors) < 1e-4
                audit["native_max_errors"] = errors
            for start in range(0, len(rows), batch):
                chunk = rows[start : start + batch]
                seqs = [r["input"] for r in chunk]
                read = [
                    list(range(len(r["prompt_ids"]) - 1, len(r["input"])))
                    for r in chunk
                ]
                sizes = [len(r["output_ids"]) for r in chunk]
                tokens = torch.tensor(
                    [t for r in chunk for t in r["output_ids"]], device="cuda"
                )
                measures = []
                for z, _ in engine.run(seqs, 3, read, [0] * len(chunk)):
                    measures.append(summarize(torch.cat(z), tokens))
                    del z
                table = torch.stack(measures, 1).cpu()
                assert torch.isfinite(table).all()
                for r, block in zip(chunk, table.split(sizes), strict=True):
                    print(
                        json.dumps(
                            dict(key=r["key"], positions=block.tolist()),
                            separators=(",", ":"),
                            allow_nan=False,
                        ),
                        file=f,
                    )
                print(
                    "replayed",
                    714 - len(expected) - len(rows) + start + len(chunk),
                    714,
                    max(sizes),
                )
    assert not expected
    (out / "readouts.tmp").replace(out / "readouts.jsonl.gz")
    (out / "replay.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--follow", action="store_true", help="Read completed batches while generating"
    )
    args = parser.parse_args()
    with (args.out / "run.json").open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Waiting for the concurrent replay")
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (args.out / "replay.json").exists():
                raise SystemExit(0)
        run(args.weights, args.out, args.follow)
