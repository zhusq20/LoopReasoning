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


def measured(directory):
    paths = [directory/f"result-{arm}.json" for arm in ("full","spec","shared","joint")]
    return all(p.exists() and read(p).get("status") == "measured" for p in paths)


def reserve_device(directory, uuid):
    """Atomically bind a not-yet-started job so independent queues cannot duplicate it."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "environment.json"
    if path.exists():
        return read(path)["gpu"] == uuid
    temporary = directory / f"reservation-{os.getpid()}-{threading.get_ident()}.json"
    temporary.write_text(json.dumps(dict(gpu=uuid, status="device reserved")) + "\n")
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
    finally:
        temporary.unlink()
    return read(path)["gpu"] == uuid


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--weights", type=Path, default=Path("/tmp/lr-supp/models"))
    ap.add_argument("--gpus", default="4,5,6,7")
    ap.add_argument("--pilots-only", action="store_true")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--primary-only", action="store_true",
                    help="Run the three primary budgets; omit ancillary profiles and the 512-token control")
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
        failed = set()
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
                                        measured(directory))
                                if done:
                                    pending.remove(candidate)
                                    continue
                                if extra and (model,budget) in failed:
                                    pending.remove(candidate)
                                    errors.append((name,"prerequisite job failed"))
                                    continue
                                if "--profile" in extra and not measured(directory):
                                    continue
                                if "--cap" in extra:
                                    if not (directory.parent/"profile-summary.json").exists():
                                        continue
                                    if read(directory.parent/"environment.json")["gpu"] != cards[gpu]:
                                        continue
                                env_path = directory / "environment.json"
                                if not reserve_device(directory, cards[gpu]):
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
                        if status == 75:
                            with mutex:
                                pending.insert(0,job)
                            continue  # Temporary GPU contention is not memory infeasibility.
                        if status:
                            errors.append((name, status))
                            with mutex:
                                failed.add((model,budget))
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
           for m in a.models if not (a.out/m/"verifier_check.json").exists()])
    if a.pilots_only:
        return
    # Inkling unlocks the diagnostic controls. Among the other checkpoints,
    # start the slower jobs first to reduce the final single-card tail.
    # This order uses observed calibration + first-evaluation durations.
    models = list(MODELS[-2:]) + ["huginn-0125", "ouro-2.6b",
                                "dory1.0-4b-bf16", "ouro-1.4b", "parcae-770m"]
    models = [m for m in models if m in a.models]
    jobs = []
    for index in range(3):
        for m in models:
            budget = read(a.out/m/"budgets.json")["budgets_gib"][index]
            d = a.out/m/f"{budget}GiB"
            if not measured(d):
                jobs.append((m, budget, [], f"{m}-{budget}", d))
    extra = []
    for m in (m for m in MODELS[-2:] if m in a.models and not a.primary_only):
        budget = read(a.out/m/"budgets.json")["budgets_gib"][1]
        d = a.out/m/f"{budget}GiB"
        if not (d/"profile-summary.json").exists():
            extra.append((m, budget, ["--profile"], f"{m}-{budget}-profile", d))
        if not measured(d/"cap512"):
            extra.append((m, budget, ["--cap", "512"], f"{m}-{budget}-cap512", d/"cap512"))
    # Ready Inkling diagnostics and controls take precedence as soon as their
    # prerequisite finishes; unrelated model jobs keep the other cards busy.
    phase(extra + jobs)
    print("Selected primary model-budget jobs completed." if a.primary_only else
          "All selected model-budget, diagnostic and length-control jobs completed.", flush=True)


if __name__ == "__main__":
    main()
