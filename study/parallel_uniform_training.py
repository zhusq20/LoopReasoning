"""Move this uniform-depth experiment at a durable checkpoint, with single-GPU fallback."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

from check_uniform_parallel_smoke import validate

STUDY = Path(__file__).resolve().parent
REPO = STUDY.parent.parent / "LoopRL"
sys.path.insert(0, str(REPO / "scripts"))
from upgrade_native_2a_queue import checked_process, checkpoint_signature
from pause_native_2a_queue import wait_owned
from queue_early_exit_eval import gpu_memory_used


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def fresh_checkpoint(run, saves):
    metrics = run / "consistency.jsonl"
    if not metrics.is_file():
        return None
    step = json.loads(metrics.read_text().splitlines()[-1])["step"]
    if step not in saves:
        return None
    signature = checkpoint_signature(run, step)
    if signature:
        time.sleep(3)
        if signature == checkpoint_signature(run, step):
            return step
    return None


def stop_training(run):
    proc = checked_process(read(run / "status.json")["pid"], run, "run_native_2a.py")
    family = [proc] + proc.children(recursive=True)
    proc.send_signal(signal.SIGINT)
    for sig, delay in ((signal.SIGTERM, 4), (signal.SIGKILL, 6)):
        family = wait_owned(family, timeout=delay)
        for child in family:
            try:
                child.send_signal(sig)
            except psutil.NoSuchProcess:
                pass
    if wait_owned(family, timeout=8):
        raise RuntimeError("Original worker processes are still present")


def train(run, gpus, extra):
    env = dict(os.environ, GPUS=",".join(gpus), STEPS="150", SAVE="25", PROMPTS="8",
               GROUP="8", MAX_NEW="2048", REPLICAS="1", OUT=str(run))
    args = ["bash", str(REPO / "results/ouro14b-base-rl/launch.sh"),
            "--arm", "uniform", "--no-cuda-graph", *extra]
    with (run.parent.parent / "logs" / f"{run.name}.log").open("x") as log:
        subprocess.run(args, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if read(run / "status.json")["status"] != "completed":
        raise RuntimeError(f"Incomplete run {run}")


def await_free(gpus, max_wait=None):
    started = time.monotonic()
    while True:
        used = gpu_memory_used()
        if all(used[g] <= 1024 for g in gpus):
            return True
        if max_wait is not None and time.monotonic() - started > max_wait:
            return False
        time.sleep(5)


def finish(run, first, gpus, label="uniform"):
    conf = read(first / "math500-eval.json")
    model_name = f"{label}@150"
    # The queue exports native checkpoints inside the evaluation environment.
    conf.update(output=str(run / "math500"), gpus=gpus, models={model_name: {"run": str(run), "step": 149}},
                order=[[model_name]])
    conf.pop("wait_pid", None)
    write(run / "math500-eval.json", conf)
    # Use the same SGLang and CUDA environment as the reference MATH-500 scores.
    cmd = ["bash", "-c",
           'source results/ouro14b-base-rl/early-exit/env.sh && exec "$PY" scripts/queue_early_exit_eval.py --config "$1"',
           "eval", str(run / "math500-eval.json")]
    with (run / "math500-eval.log").open("a") as log:
        subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpus[0])
    with (run / "analysis.log").open("a") as log:
        subprocess.run([str(Path.home()/".venvs/loopexp/bin/python"), str(STUDY/"score_uniform_rl.py"), str(run),
                        "--controls-run", str(first), "--label", label],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def run_primary(first):
    status_path = first / "parallel-progress.json"
    protocol = read(first / "protocol.json")
    if protocol["arm"] != "uniform" or protocol["prompts"] != 8:
        raise ValueError("Expected the primary uniform-depth eight-question run")
    saves = set(range(24, protocol["total_steps"] - 1, 25))
    write(status_path, dict(phase="waiting_for_checkpoint_and_gpus", first=str(first)))
    while read(first / "status.json")["status"] == "running":
        used = gpu_memory_used()
        spare = [g for g in ("4", "6") if used[g] <= 1024]
        if spare:
            boundary = fresh_checkpoint(first, saves)
            if boundary is not None:
                break
        time.sleep(3)
    else:
        if read(first / "status.json")["status"] != "completed":
            raise RuntimeError("The primary stopped before a migration boundary")
        write(status_path, dict(phase="single_gpu_completed", final=str(first)))
        return
    write(status_path, dict(phase="switching_at_checkpoint", completed_updates=boundary+1))
    stop_training(first)
    template = first.name.removesuffix("-c1")
    gpus = [*spare, "8"]
    write(first / "migration.json", dict(boundary=boundary, target_gpus=list(map(int, gpus))))
    smoke = first.with_name(f"{template}-{len(gpus)}gpu-verify")
    final = first.with_name(f"{template}-{len(gpus)}gpu")
    resume = ["--resume", str(first / "checkpoints"), "--resume-step", str(boundary)]
    parallel = ["--uniform-servers", "2", "--engine-base-port", "49400"]
    if len(gpus) == 2:
        parallel += ["--trainer-gpus", "2", "--colocate"]
    try:
        if not await_free(gpus, max_wait=120):
            raise RuntimeError("Additional GPUs were claimed before migration")
        write(status_path, dict(phase="checking_parallel_training", gpus=gpus, completed_updates=boundary+1, smoke=str(smoke)))
        timing = first.with_name("ouro14b-uniform2222-parallel-timing-2gpu-20261129")
        if (len(gpus) == 2 and (timing / "status.json").is_file()
                and read(timing / "status.json")["status"] == "completed"):
            smoke = timing
        else:
            train(smoke, gpus, [*parallel, "--stop-after", "2"])
        ray_id = hashlib.sha256(str(smoke).encode()).hexdigest()[:12]
        report = validate(smoke, Path("/tmp") / ("ray-2a-" + ray_id) / "session_latest/logs")
        write(smoke / "layout-validation.json", report)
        write(status_path, dict(phase="parallel_training", gpus=gpus, completed_updates_before_switch=boundary+1, final=str(final)))
        train(final, gpus, [*parallel, *resume, "--training-upgrade-report", str(smoke / "layout-validation.json")])
    except Exception as exc:
        # A failed acceptance test must not strand a known-good checkpoint.
        # If the parallel trainer obtained a later checkpoint, preserve it and
        # let the operator resume that boundary instead of rolling it back.
        if (final / "checkpoints/latest_checkpointed_iteration.txt").is_file():
            write(status_path, dict(phase="parallel_checkpoint_requires_resume", error=repr(exc), final=str(final)))
            raise
        final = first.with_name(template + "-resumed-c1")
        gpus = ["8"]
        write(status_path, dict(phase="single_gpu_fallback", completed_updates_before_switch=boundary+1,
                                reason=repr(exc), final=str(final)))
        await_free(gpus)
        train(final, gpus, [*resume, "--colocate", "--engine-base-port", "49800"])
        write(final / "continuation.json", dict(source_run=str(first), boundary=boundary))
    write(status_path, dict(phase="evaluating", final=str(final), completed_updates=150))
    finish(final, first, gpus)
    write(status_path, dict(phase="primary_results_ready", final=str(final), completed_updates=150))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    run_primary(parser.parse_args().first.resolve())
