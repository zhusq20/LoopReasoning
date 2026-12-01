"""Train and evaluate one Ouro RL depth mixture or gradient truncation control."""

import argparse
import subprocess
import time
from pathlib import Path

from parallel_uniform_training import await_free, finish, read, train, write


def archive_failed_start(output, log):
    stamp = time.time_ns()
    if not output.exists():
        if log.exists() and "RuntimeError: Selected GPUs are occupied" in log.read_text():
            log.rename(log.with_suffix(f".occupied-{stamp}.log"))
            return True
        return False
    status = output / "status.json"
    if (not status.exists() or read(status)["status"] != "failed"
            or any((output / name).exists() for name in ("consistency.jsonl", "rollout-metrics.jsonl", "checkpoints"))):
        return False
    if not any(s in log.read_text() for s in ("EADDRINUSE", "CUDA out of memory", "CUDA error: out of memory")):
        return False
    output.rename(output.with_name(f"{output.name}-startup-{stamp}"))
    log.rename(log.with_suffix(f".startup-{stamp}.log"))
    return True


def run(first, gpu, keep, counts=None, eval_only=False):
    baseline = read(first / "protocol.json")
    ports = {"3": "11400", "4": "18000", "5": "24200", "6": "44000"}
    extra = ["--colocate", "--engine-base-port", ports[gpu]]
    if counts is None:
        output = first.with_name(first.name.removesuffix("-c1") + f"-trunc{keep}")
        experiment = f"mixed-trunc{keep}"
        label = "uniform"
        extra.extend(["--loop-grad-last", str(keep)])
    else:
        if min(counts) < 0 or sum(counts) != baseline["prompts"] or len(set(counts)) == 1:
            raise ValueError("Specify a distinct four-depth mixture summing to the prompt batch size")
        experiment = "mix-" + "-".join(map(str, counts))
        output = first.with_name(first.name.replace("uniform2222", experiment).removesuffix("-c1"))
        label = experiment
        extra.extend(["--prompt-depth-counts", *map(str, counts)])
    log = output.parent.parent / "logs" / f"{output.name}.log"
    state = first / f"{experiment}-progress.json"
    config = dict(gpu=gpu, backprop_loops=keep or "all", run=str(output))
    if counts is not None:
        config["questions_at_depth_1_to_4"] = counts
    if eval_only:
        status = read(output / "status.json")
        if status.get("status") != "completed" or status.get("completed_steps") != baseline["total_steps"]:
            raise ValueError(f"Expected a completed training run at {output}")
    else:
        if log.exists() and not archive_failed_start(output, log):
            raise RuntimeError(f"An existing training attempt is present at {output}")
        while True:
            write(state, dict(phase="waiting_for_gpu", **config))
            await_free([gpu])
            write(state, dict(phase="launching_training", **config))
            try:
                train(output, [gpu], extra)
                break
            except subprocess.CalledProcessError as exc:
                if not archive_failed_start(output, log):
                    write(state, dict(phase="training_failed", error=str(exc), **config))
                    raise
    actual = read(output / "protocol.json")
    if counts is None:
        gradient = actual.pop("loop_gradient")
        if gradient["backprop_loops_by_depth"] != {str(d): min(d, keep) for d in range(1, 5)}:
            raise ValueError("Unexpected gradient length")
    else:
        baseline["prompt_depths"].update(depths=[d for d, n in enumerate(counts, 1) if n],
            prompts_per_depth={str(d): n for d, n in enumerate(counts, 1)},
            mean_depth=sum(d*n for d, n in enumerate(counts, 1))/sum(counts))
    if actual != baseline:
        raise ValueError("Training settings differ from the requested single intervention")
    write(state, dict(phase="evaluating", **config))
    try:
        finish(output, first, [gpu], label=label)
    except Exception as exc:
        write(state, dict(phase="evaluation_failed", error=str(exc), **config))
        raise
    write(state, dict(phase="complete", **config))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("--gpu", required=True, choices=("3", "4", "5", "6"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--keep", type=int, choices=(1, 2))
    group.add_argument("--counts", type=int, nargs=4)
    parser.add_argument("--eval-only", action="store_true", help="Evaluate the completed training run")
    args = parser.parse_args()
    run(args.first.resolve(), args.gpu, args.keep, args.counts, args.eval_only)
