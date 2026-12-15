"""Figure 11 for three-pass Inkling-V. Keep all five-pass archives read-only."""

import argparse
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from base8_serving import PRIOR, snapshot
from paper_depths import VAR, VAR_LOOPS
from serving_peak_protocol import ARMS, ROOT, read, write

DEST = ROOT / "results/varloop3"
PEAK = DEST / "serving_budget"
LAT = DEST / "serving_latency"
MODEL = PEAK / VAR
POINTS = LAT / "measurements" / VAR
STATUS = DEST / "figure11_status.json"


def prepare(weights):
    from bench_serving_budget import POLICY

    cfg = read(weights / "config.json")["text_config"]["loop_config"]
    assert weights.name == VAR and cfg["is_varloop"]
    assert cfg["num_passes"] == VAR_LOOPS == 3 and POLICY[VAR] == (3, 3)
    for name in ("protocol.json", "measurement_policy.json"):
        data = read(PRIOR / name)
        if name == "protocol.json":
            data["serving"] = dict(model=VAR, loops=3, draft_loop=2, kv_loop=3)
        if (PEAK / name).exists():
            assert read(PEAK / name) == data
        else:
            write(PEAK / name, data)
    with (DEST / "positions.csv").open() as f:
        positions = {r["role"]: r for r in csv.DictReader(f)}
    for role in ("direct_answer", "solution_word", "final_result_first"):
        row = positions[role]
        assert row["model"] == VAR and int(row["R"]) == 3 and int(row["questions"]) == 264
    with (DEST / "kv.csv").open() as f:
        kv = {int(r["source"]): int(r["sum"]) for r in csv.DictReader(f)}
    raw = read(ROOT / f"results/kv_rounds/{VAR}-r3/summary.json")["rows"]
    assert kv == {r["source"]: r["correct"] for r in raw if r["n"] == 128}
    assert set(kv) == set(range(4))


def progress(stage, **details):
    grid = read(POINTS / "grid.json") if (POINTS / "grid.json").exists() else {}
    write(STATUS, dict(model=VAR, loops=3, draft_loop=2, kv_loop=3, stage=stage,
                       updated=time.strftime("%Y-%m-%d %H:%M:%S %z"),
                       budget_results=len(list(MODEL.glob("*GiB/result-*.json"))),
                       budget_target=12, latency_points=len(list(POINTS.glob("point-*.json"))),
                       latency_target=sum(map(len, grid.values())) or None,
                       complete=stage == "audited", **details))


def launch(gpu, script, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    for k in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        env.pop(k, None)
    cmd = [sys.executable, "-u", str(script), VAR, *map(str, args)]
    print(time.ctime(), "GPU", gpu, "waiting for exclusive access", *cmd, flush=True)
    while True:
        used = int(subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"], text=True).strip())
        if used < 512:
            print(time.ctime(), "GPU", gpu, "starting", script.name, flush=True)
            job = subprocess.run(cmd, env=env)
            if job.returncode != 75:
                job.check_returncode()
                return
        time.sleep(15)


def check_depth(row):
    assert row["model"] == VAR
    assert (row["loops"], row["draft_loop"], row["kv_loop"]) == (3, 2, 3)


def measure_budget(weights, gpu, budget):
    area = MODEL / f"{budget}GiB"
    if not all((area / f"result-{a}.json").exists() for a in ARMS):
        launch(gpu, ROOT / "bench_peak_serving.py", weights, budget, "--out", PEAK)
    for arm in ARMS:
        result = read(area / f"result-{arm}.json")
        check_depth(result)
        assert result["status"] == "measured" and result["output_tokens_s"] > 0
        check_depth(read(area / f"confirm-{arm}-{result['batch']}-0.json"))


def measure_latency(weights, gpu):
    script = snapshot(model=VAR, peak=PEAK, latency=LAT, reference=VAR, loops=3)
    if not (POINTS / "done.json").exists():
        launch(gpu, script, "--weights", weights.parent, "--out", LAT)
    check_depth(read(POINTS / "done.json"))
    for p in POINTS.glob("point-*.json"):
        check_depth(read(p))


def wait_for(futures, stage, gpus):
    while not all(f.done() for f in futures):
        progress(stage, gpus=gpus)
        for f in futures:
            if f.done():
                f.result()
        time.sleep(20)
    for f in futures:
        f.result()


def main(weights, gpus):
    prepare(weights)
    assert len(gpus) in (1, 3) and len(set(gpus)) == len(gpus)
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        if not (MODEL / "verifier_check.json").exists():
            pilot = pool.submit(launch, gpus[0], ROOT / "bench_peak_serving.py",
                                weights, 120, "--out", PEAK, "--pilot")
            wait_for([pilot], "waiting for GPU or running pilot", gpus)
        check_depth(read(MODEL / "pilot.json"))
        budgets = read(MODEL / "budgets.json")["budgets_gib"]
        assert len(budgets) == 3
        # Start the latency sweep as soon as the high-budget search has selected
        # its four reference concurrencies. Keep one physical GPU for the sweep.
        jobs = [pool.submit(measure_budget, weights, gpus[i % len(gpus)], b)
                for i, b in enumerate(reversed(budgets))]
        wait_for(jobs[:1], "budget search", gpus)
        latency = pool.submit(measure_latency, weights, gpus[0])
        wait_for(jobs, "budget search and latency", gpus)
        from base8_service_scores import run
        if not (POINTS / "done.json").exists():
            run(weights, model=VAR, peak=PEAK, latency=LAT)
        wait_for([latency], "latency", gpus)
    progress("scoring", gpus=gpus)
    run(weights, model=VAR, peak=PEAK, latency=LAT)
    progress("audited", gpus=gpus, budgets_gib=budgets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--gpus", type=int, nargs="+", required=True,
                        help="One GPU, or three for high, medium and low budgets")
    args = parser.parse_args()
    try:
        # Keep the model directory name even when it is a symlink.
        main(args.weights.absolute(), args.gpus)
    except Exception as error:
        progress("failed", error=repr(error))
        raise
