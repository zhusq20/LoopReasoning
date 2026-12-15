"""Check Inkling-V serving capacity using the same memory guard as the throughput sweep."""

import sys
import time
from pathlib import Path
import torch
from bench_serving_budget import Memory, GIB, device_use, release
from convergence_infra_engine import InklingRunner
from gpu_activity import GPUActivity
from recurrent_serving import RecurrentServing
from serving_peak_protocol import ROOT, Workload, read, write


@torch.inference_mode()
def main(weights, budget, out):
    torch.set_num_threads(1)
    torch.cuda.init()
    gpu = str(torch.cuda.get_device_properties(0).uuid)
    monitor = GPUActivity(gpu)
    monitor.wait_exclusive()
    start = time.time()
    torch.cuda.set_per_process_memory_fraction(
        (budget * GIB - device_use() - GIB / 2)
        / torch.cuda.get_device_properties(0).total_memory
    )
    load = Memory()
    runner = InklingRunner(weights.name, weights)
    runner.broadcast_warmup = True
    loaded = load.bound()
    protocol = read(ROOT / "results/varloop3/serving_budget/protocol.json")
    w = Workload(weights, runner.bos, protocol)
    longest = max(w.prompts, key=lambda i: len(w.prompts[i]))
    cases = []

    def probe(arm, size, direct=True):
        release()
        mem = Memory()
        runner.ink_direct = direct
        record = dict(arm=arm, size=size, direct=direct)
        try:
            server = RecurrentServing(
                runner,
                w.prompts[w.warm],
                w.warm,
                size,
                arm in ("joint", "shared"),
                arm in ("spec", "joint"),
                w.width,
                protocol["cap"],
                depth=3,
                donor=3,
            )
            mem.sample()
            server.admit(0, w.prompts[longest], longest)
            for _ in range(4):
                server.replay()
            torch.cuda.synchronize()
            peak = max(loaded, mem.bound())
            record.update(
                peak=peak,
                feasible=peak <= budget * GIB,
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                kv=server.engine.bytes,
                tail=server.engine.tail_bytes,
                pack=server.engine.ink_pack_max_bytes,
            )
        except torch.OutOfMemoryError:
            record.update(feasible=False, oom=True)
        print(record, flush=True)
        cases.append(record)
        return record["feasible"]

    if budget == 120:
        for direct in (False, True):
            for arm in ("full", "spec", "shared", "joint"):
                probe(arm, 64, direct)
    else:
        for arm, guess in zip(
            ("shared", "joint"), {56: (47, 42), 59: (72, 67), 67: (144, 132)}[budget]
        ):
            if probe(arm, guess):
                while probe(arm, guess + 1):
                    guess += 1
            else:
                while not probe(arm, guess - 1):
                    guess -= 1
    activity = monitor.since(start)
    assert not activity["foreign_samples"]
    write(
        out / f"{budget}.json",
        dict(
            gpu=gpu,
            budget=budget,
            model=weights.name,
            width=w.width,
            cap=protocol["cap"],
            cases=cases,
            activity=activity,
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
