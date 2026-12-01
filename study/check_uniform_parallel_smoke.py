"""Validate actual 3-GPU uniform-depth updates before a checkpoint changes layout."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def read_lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def validate(run, worker_logs):
    protocol = json.loads((run / "protocol.json").read_text())
    status = json.loads((run / "status.json").read_text())
    if status.get("status") != "completed" or status["completed_steps"] < 2:
        raise ValueError("The smoke run needs two completed optimizer updates")
    execution = protocol["training_execution"]
    expected_ranks = 2 if execution["colocate"] else 1
    if (protocol["serving"].get("uniform_servers") != 2
            or execution["data_parallel_size"] != expected_ranks):
        raise ValueError("Expected two rollout servers and one dedicated or two colocated training ranks")
    audits = read_lines(run / "consistency.jsonl")
    metrics = read_lines(run / "rollout-metrics.jsonl")
    if not (len(audits) == len(metrics) == status["completed_steps"]):
        raise ValueError("Missing rollout or replay records")
    for a, m in zip(audits, metrics, strict=True):
        if (a["step"] != m["step"] or a["samples"] != 64 or not a["reference_finite"]
                or a["tis_ess_fraction"] < .98 or a["grad_no_grad_max_error"] > .01
                or m["depth_counts"] != {str(d): 16 for d in range(1, 5)}):
            raise ValueError(f"Invalid sampler/replay audit at step {a['step']}")
    versions = defaultdict(set)
    for row in read_lines(run / "rollouts.jsonl"):
        versions[row["step"]].update(map(str, row["weight_versions"]))
    if any(len(v) != 1 for v in versions.values()) or versions[0] == versions[1]:
        raise ValueError("Both servers must receive the same new policy before step two")
    routes = set()
    for log in worker_logs.glob("worker-*.out"):
        seen = set(re.findall(r"Ouro assigned depth verified: phase=(prefill|decode) depth=([1-4])",
                              log.read_text(errors="replace")))
        for ds in (("1", "4"), ("2", "3")):
            if {(mode, d) for mode in ("prefill", "decode") for d in ds} == seen:
                routes.add(ds)
    if routes != {("1", "4"), ("2", "3")}:
        raise ValueError("Two independent workers must execute their assigned depths at prefill and decode")
    return dict(passed=True, checkpoint_revision=protocol["checkpoint_revision"],
                validated_configurations=[{k: protocol[k] for k in ("training_execution", "activation_recompute", "serving")}],
                source_sha256=json.loads((run / "source-manifest.json").read_text()),
                smoke_run=str(run.resolve()), audited_steps=len(audits),
                effective_sample_fraction=[a["tis_ess_fraction"] for a in audits],
                serving_depths=[list(ds) for ds in sorted(routes)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("worker_logs", type=Path)
    args = p.parse_args()
    report = validate(args.run, args.worker_logs)
    (args.run / "layout-validation.json").write_text(json.dumps(report, indent=2) + "\n")
