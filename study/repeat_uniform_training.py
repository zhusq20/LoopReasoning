"""Run independent policy seeds on requested GPUs that the primary no longer needs."""

import argparse
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from parallel_uniform_training import finish, gpu_memory_used, read, train, write


def available_for_repeats(first):
    progress = read(first / "parallel-progress.json")
    phase = progress["phase"]
    all_gpus = ("8", "6", "4")
    if phase == "primary_results_ready":
        return all_gpus
    if phase == "single_gpu_completed":
        complete = all((first / "analysis" / name).is_file()
                       for name in ("motion.csv", "three_to_four.csv"))
        return all_gpus if complete else ("6", "4")
    if phase in ("parallel_training", "single_gpu_fallback", "evaluating"):
        final = Path(progress["final"])
        launch = final / "launch.json"
        # The first native batch confirms the new allocation is actually in use.
        if launch.exists() and (final / "consistency.jsonl").exists():
            reserved = set(map(str, read(launch)["gpus"]))
            return tuple(g for g in all_gpus if g not in reserved)
    return ()


def repeat_after_primary(first, seeds):
    progress = first / "repeat-progress.json"
    lock = threading.Lock()
    assigned = set()
    state = {str(seed): {"phase": "waiting_for_primary"} for seed in seeds}
    write(progress, state)

    def reserve(key, output):
        while True:
            with lock:
                allowed = available_for_repeats(first)
                used = gpu_memory_used() if allowed else {}
                free = [g for g in allowed if g not in assigned and used[g] <= 1024]
                if free:
                    gpu = free[0]
                    assigned.add(gpu)
                    state[key] = dict(phase="training", gpu=gpu, run=str(output))
                    write(progress, state)
                    return gpu
            time.sleep(15)

    def run(seed):
        key = str(seed)
        output = first.with_name(first.name.removesuffix("-c1") + f"-seed{seed}")
        log = output.parent.parent / "logs" / f"{output.name}.log"
        gpu = None
        try:
            while True:
                gpu = reserve(key, output)
                try:
                    train(output, [gpu], ["--seed", key, "--split-seed", str(read(first/"protocol.json")["seed"]),
                                          "--colocate", "--engine-base-port", str(51000 + 10 * int(gpu))])
                    break
                except subprocess.CalledProcessError:
                    if output.exists() or "RuntimeError: Selected GPUs are occupied" not in log.read_text():
                        raise
                    log.rename(log.with_suffix(f".occupied-{time.time_ns()}.log"))
                    with lock:
                        assigned.remove(gpu)
                        gpu = None
                        state[key] = {"phase": "waiting_for_gpu"}
                        write(progress, state)
            with lock:
                state[key]["phase"] = "evaluating"
                write(progress, state)
            if read(output/"protocol.json")["train_sha256"] != read(first/"protocol.json")["train_sha256"]:
                raise ValueError("The training data changed across seeds")
            finish(output, first, [gpu])
            with lock:
                state[key]["phase"] = "complete"
                write(progress, state)
        except Exception as exc:
            with lock:
                state[key].update(phase="failed", error=repr(exc))
                write(progress, state)
            raise
        finally:
            with lock:
                assigned.discard(gpu)

    with ThreadPoolExecutor(max_workers=len(seeds)) as pool:
        futures = [pool.submit(run, seed) for seed in seeds]
        for fut in as_completed(futures):
            fut.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or read(args.first/"protocol.json")["seed"] in args.seeds:
        parser.error("Repeat seeds must be distinct from one another and from the first run")
    repeat_after_primary(args.first.resolve(), args.seeds)
