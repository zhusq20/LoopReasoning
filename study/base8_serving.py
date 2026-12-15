"""Use an exclusive GPU for the original calibrated throughput search and latency sweep."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import shutil

from paper_depths import BASE
from serving_peak_protocol import ARMS, ROOT, read, write

DEST = ROOT / "results/inkling_base8"
PEAK = DEST / "serving_budget"
LAT = DEST / "serving_latency"
PRIOR = ROOT / "results/serving_budget/inkling_kv_optimized_v2"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(script, *args):
    cmd = [sys.executable, "-u", str(script), BASE, *map(str, args)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def snapshot(*, model=BASE, peak=PEAK, latency=LAT, reference="inkling-2-mini", loops=None):
    source = latency / "source"
    if not (latency / "protocol.json").exists():
        source.mkdir(exist_ok=True, parents=True)
        prior = read(ROOT / "results/serving_latency/protocol.json")
        prior["models"] = {model: prior["models"][reference]}
        spec = prior["models"][model]
        if loops is not None:
            spec["loops"] = loops
        budget = read(peak / model / "budgets.json")["budgets_gib"][-1]
        high = peak / model / f"{budget}GiB"
        spec["reference_budget_gib"] = budget
        spec["prior_capacity"] = {
            a: read(high / f"result-{a}.json")["largest_tested_feasible"] for a in ARMS
        }
        spec["prior_selected"] = {
            a: read(high / f"result-{a}.json")["batch"] for a in ARMS
        }
        prior["adapter_hashes"] = {
            str(p): sha(p) for p in (ROOT.parent / "vllm-rlt/vllm_rlt").rglob("*.py")
        }
        prior["source_hashes"] = {}
        for p in ROOT.glob("*.py"):
            shutil.copyfile(p, source / p.name)
            prior["source_hashes"][p.name] = sha(source / p.name)
        # The workload reads the exact same test data as the original sweep.
        (source / "data").mkdir(exist_ok=True)
        shutil.copyfile(
            ROOT / "data/gsm8k_test.jsonl", source / "data/gsm8k_test.jsonl"
        )
        write(latency / "protocol.json", prior)
    return source / "bench_latency_serving.py"


def main(weights):
    # Leave the CUDA allocator at the serving benchmark's default configuration.
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    os.environ.pop("PYTORCH_ALLOC_CONF", None)
    for key in ["protocol", "measurement_policy"]:
        path = PEAK / (key + ".json")
        if path.exists():
            assert read(path) == read(PRIOR / path.name)
        else:
            write(path, read(PRIOR / path.name))
    bench = ROOT / "bench_peak_serving.py"
    if not (PEAK / BASE / "verifier_check.json").exists():
        run(bench, weights, 120, "--out", PEAK, "--pilot")
    budgets = read(PEAK / BASE / "budgets.json")["budgets_gib"]
    assert len(budgets) == 3
    for budget in budgets:
        area = PEAK / BASE / f"{budget}GiB"
        if not all((area / f"result-{a}.json").is_file() for a in ARMS):
            run(bench, weights, budget, "--out", PEAK)
        for arm in ARMS:
            result = read(area / f"result-{arm}.json")
            assert result["status"] == "measured" and result["output_tokens_s"] > 0
    run(snapshot(), "--weights", weights.parent, "--out", LAT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    main(p.parse_args().weights.resolve())
