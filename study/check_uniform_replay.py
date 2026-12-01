"""Check that the original and re-executed optimizer steps have matching diagnostics."""

import argparse
import ast
import json
import math
import re
from pathlib import Path


def optimizer_records(path):
    records = {}
    pattern = re.compile(r"model\.py:\d+ - step (\d+): (\{'train/loss'.*?\})")
    with path.open(errors="replace") as stream:
        for line in stream:
            match = pattern.search(line)
            if match:
                records[int(match[1])] = ast.literal_eval(match[2])
    return records


def validate(run, source_log, replay_log):
    prefix = json.loads((run / "replayed-prefix.json").read_text())
    original, replay = optimizer_records(source_log), optimizer_records(replay_log)
    checked = ("train/loss", "train/pg_loss", "train/kl_loss", "train/grad_norm", "train/lr-pg_0",
               "train/global_batch_size", "train/tis_ess_fraction", "train/mismatch_mean_abs")
    maxima = {key: 0. for key in checked}
    for step in range(prefix["updates"]):
        for key in checked:
            a, b = original[step][key], replay[step][key]
            if not math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7):
                raise ValueError(f"Recorded step {step}, {key}: {a} vs {b}")
            maxima[key] = max(maxima[key], abs(a - b))
    return dict(updates=prefix["updates"], max_absolute_differences=maxima,
                source_log=str(source_log), replay_log=str(replay_log))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "source_log", "replay_log"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    report = validate(args.run, args.source_log, args.replay_log)
    (args.run / "verified-prefix.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
