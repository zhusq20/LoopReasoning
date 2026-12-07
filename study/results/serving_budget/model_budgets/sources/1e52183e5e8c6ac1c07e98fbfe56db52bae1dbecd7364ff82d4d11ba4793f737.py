"""Run isolated model-budget jobs, retaining device affinity when resuming."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback

from serving_peak_protocol import MODELS, OUT, make_manifest, read


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--weights", type=Path, default=Path("/tmp/lr-supp/models"))
    ap.add_argument("--gpus", default="4,5,6,7")
    ap.add_argument("--pilots-only", action="store_true")
    a = ap.parse_args()
    make_manifest(a.out)
    logs = a.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent.parent
    cards = {}
    for line in subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True).splitlines():
        index, uuid = line.split(", ")
        cards[index] = uuid.removeprefix("GPU-")
    errors = []

    def phase(jobs):
        pending = list(jobs)
        mutex = threading.Lock()
        def worker(gpu):
            try:
                while True:
                    with mutex:
                        if not pending:
                            return
                    with open(f"/tmp/lr-formal/card-{gpu}.lock", "a") as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            time.sleep(5)
                            continue
                        used = int(subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"]))
                        if used > 30:
                            time.sleep(5)
                            continue
                        job = None
                        with mutex:
                            for candidate in list(pending):
                                model, budget, extra, name, directory = candidate
                                done = ((a.out/model/"verifier_check.json").exists() if "--pilot" in extra else
                                        (directory/"profile-summary.json").exists() if "--profile" in extra else
                                        len(list(directory.glob("result-*.json"))) == 4)
                                if done:
                                    pending.remove(candidate)
                                    continue
                                env_path = directory / "environment.json"
                                if env_path.exists() and read(env_path)["gpu"] != cards[gpu]:
                                    continue
                                job = candidate
                                pending.remove(candidate)
                                break
                        if job is None:
                            time.sleep(5)
                            continue
                        model, budget, extra, name, directory = job
                        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu,
                                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
                        command = [sys.executable, "-u", "study/bench_peak_serving.py", model,
                                   str(a.weights/model), str(budget), "--out", str(a.out), *extra]
                        print(time.time(), "start", gpu, name, flush=True)
                        with (logs/f"{name}.log").open("a") as log:
                            status = subprocess.call(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
                        print(time.time(), "end", gpu, name, status, flush=True)
                        if status:
                            errors.append((name, status))
            except BaseException:
                errors.append((gpu, traceback.format_exc()))
                traceback.print_exc()
        threads = [threading.Thread(target=worker, args=(g,)) for g in a.gpus.split(",")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise RuntimeError(errors)

    phase([(m, 120, ["--pilot"], f"{m}-pilot", a.out/m/"pilot")
           for m in MODELS if not (a.out/m/"verifier_check.json").exists()])
    if a.pilots_only:
        return
    # Put the two Inkling variants first so their diagnostic runs need not wait
    # for slower checkpoints at the end of the queue.
    models = list(MODELS[-2:]) + list(MODELS[:-2])
    jobs = []
    for index in range(3):
        for m in models:
            budget = read(a.out/m/"budgets.json")["budgets_gib"][index]
            d = a.out/m/f"{budget}GiB"
            if len(list(d.glob("result-*.json"))) != 4:
                jobs.append((m, budget, [], f"{m}-{budget}", d))
    phase(jobs)
    extra = []
    for m in MODELS[-2:]:
        budget = read(a.out/m/"budgets.json")["budgets_gib"][1]
        d = a.out/m/f"{budget}GiB"
        if not (d/"profile-summary.json").exists():
            extra.append((m, budget, ["--profile"], f"{m}-{budget}-profile", d))
        if len(list((d/"cap512").glob("result-*.json"))) != 4:
            extra.append((m, budget, ["--cap", "512"], f"{m}-{budget}-cap512", d/"cap512"))
    phase(extra)
    print("All model-budget, diagnostic and length-control jobs completed.", flush=True)


if __name__ == "__main__":
    main()
