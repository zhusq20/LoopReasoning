"""Fixed-concurrency paired Inkling serving measurements on the Figure 11 workload."""

import argparse
import random
import time
from pathlib import Path

import torch
import transformers
import triton

from bench_serving_budget import Memory, GIB, device_use, release
from convergence_infra_engine import InklingRunner
from gpu_activity import GPUActivity
from recurrent_serving import RecurrentServing
from serving_peak_protocol import ROOT, Workload, digest, read, write
from steady_serving import window


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("budget", type=int)
    parser.add_argument(
        "points", nargs="+", help="packed-joint-55 or direct-shared-69 etc."
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=0, choices=range(3))
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--cap", type=int, choices=(256, 512), default=256)
    parser.add_argument("--strict-batch", action="store_true",
                        help="Fail if a preselected concurrency cannot be allocated")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.init()
    card = str(torch.cuda.get_device_properties(0).uuid)
    activity = GPUActivity(card)
    activity.wait_exclusive()
    start = time.time()
    limit = args.budget * GIB
    torch.cuda.set_per_process_memory_fraction(
        (limit - device_use() - GIB / 2)
        / torch.cuda.get_device_properties(0).total_memory
    )
    mem = Memory()
    model = args.weights.name
    runner = InklingRunner(model, args.weights)
    runner.broadcast_warmup = True
    loaded = mem.bound()
    manifest = read(ROOT / "results/varloop3/serving_budget/protocol.json")
    workload = Workload(args.weights, runner.bos, manifest)
    cap = args.cap
    order = random.Random(manifest["seeds"][args.repeat]).sample(
        workload.held, len(workload.held)
    )
    assert runner.cfg.loop_num_passes == 3 and workload.width == 448
    assert not activity.since(start)["foreign_samples"] and loaded <= limit
    pending = list(args.points)
    while pending:
        point = pending.pop(0)
        backend, arm, batch = point.split("-")
        assert backend in {"packed", "direct"} and arm in {
            "joint",
            "shared",
            "spec",
            "full",
        }
        size = int(batch)
        directory = args.out / model / f"{args.budget}GiB"
        if cap != manifest["cap"]:
            directory /= f"cap{cap}"
        path = directory / f"{point}-{args.repeat}.json"
        if path.exists():
            raise FileExistsError(path)
        release()
        started = time.time()
        mem = Memory()
        runner.ink_direct = backend == "direct"
        server = None
        try:
            server = RecurrentServing(
                runner,
                workload.prompts[workload.warm],
                workload.warm,
                size,
                arm in ("shared", "joint"),
                arm in ("spec", "joint"),
                workload.width,
                cap,
                depth=3,
                donor=3,
            )
            longest = max(workload.prompts, key=lambda i: len(workload.prompts[i]))
            server.admit(0, workload.prompts[longest], longest)
        except torch.OutOfMemoryError:
            del server
            if args.strict_batch or not runner.ink_direct or arm != "joint" or size <= 2:
                raise
            assert not activity.since(started)["foreign_samples"]
            write(
                path, dict(status="OOM", gpu=card, batch=size, budget_GiB=args.budget)
            )
            pending.insert(0, f"direct-joint-{size - 2}")
            print(point, "OOM, retrying at", size - 2, flush=True)
            continue
        mem.sample()
        packed = server.engine.ink_pack_max_bytes
        assert (packed == 0) == runner.ink_direct
        print(time.ctime(), point, "starting", mem.bound() / GIB, flush=True)
        result = window(
            server,
            workload,
            order,
            mem,
            cap,
            min_seconds=manifest["confirm_seconds"],
            min_ticks=manifest["confirm_ticks"],
            min_completions=size,
            collect_answers=args.answers,
        )
        peak = max(loaded, mem.bound())
        gpu = activity.since(started)
        assert not gpu["foreign_samples"] and peak <= limit, (gpu, peak / GIB)
        result.update(
            model=model,
            arm=arm,
            backend=backend,
            batch=size,
            cap=cap,
            budget_GiB=args.budget,
            gpu=card,
            torch=torch.__version__,
            transformers=transformers.__version__,
            triton=triton.__version__,
            protocol=digest(manifest),
            order=order,
            peak_bytes=peak,
            allocated_peak_bytes=torch.cuda.max_memory_allocated(),
            slot_bytes=server.engine.bytes // size,
            kv_pack_max_bytes=packed,
            tokens_s=result["tokens"] / result["seconds"],
            gpu_activity=gpu,
            started=started,
            finished=time.time(),
        )
        write(path, result)
        print(time.ctime(), point, result["tokens_s"], peak / GIB, flush=True)
        del server


if __name__ == "__main__":
    main()
