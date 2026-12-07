"""Separate admission, decode graph, host scheduling, and eager operator costs."""

import random

import torch

from bench_serving_budget import release
from serving_peak_protocol import ARMS, read, write


def profile(build, workload, measure, directory, metadata):
    selections = {arm: read(directory/f"selection-{arm}.json") for arm in ARMS}
    ceiling = min(32, *(r["largest_tested_feasible"] for r in selections.values()))
    sizes = sorted({min(8, ceiling), ceiling})
    order = random.Random(61201).sample(workload.held, len(workload.held))
    records = []
    for b in sizes:
        for arm in ARMS:
            row = measure(arm, b, order, f"profile-{arm}-{b}")
            if not row["feasible"]:
                continue
            generated = row["tokens"] - row["requests"]
            records.append(dict(arm=arm, batch=b, tokens_s=row["tokens"]/row["seconds"],
                seconds=row["seconds"], requests=row["requests"], ticks=row["ticks"],
                acceptance=row["accepted"]/row["proposed"] if row["proposed"] else None,
                repair_fraction=row["repair_row_ticks"]/(b*row["ticks"]),
                committed_per_row_tick=generated/(b*row["ticks"]),
                graph_ms_per_tick=1000*row["decode_gpu_seconds"]/row["ticks"],
                decode_gpu_seconds=row["decode_gpu_seconds"], **row["timing"]))
    operators = {}
    for arm in ARMS:
        path = directory / f"operators-{arm}.json"
        if path.exists():
            operators[arm] = read(path)
            continue
        release()
        server = build(arm, sizes[0])
        for row in range(sizes[0]):
            item = workload.tune[row]
            server.admit(row, workload.prompts[item], item)
        # The operator diagnostic uses eager calls to preserve PyTorch attribution.
        # It is separate from the CUDA-graph wall-time benchmark above.
        for _ in range(4):
            server.tick()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=True) as prof:
            for _ in range(8):
                server.tick()
            torch.cuda.synchronize()
        events = []
        for event in prof.key_averages(group_by_input_shape=True):
            gpu = event.self_device_time_total
            if gpu > 0:
                events.append(dict(name=event.key, count=event.count,
                                   self_gpu_us=gpu, shapes=event.input_shapes))
        events.sort(key=lambda x: x["self_gpu_us"], reverse=True)
        entry = dict(arm=arm, batch=sizes[0], ticks=8, mode="eager operator diagnostic",
                     self_gpu_us=sum(e["self_gpu_us"] for e in events), operators=events)
        write(path, entry)
        prof.export_chrome_trace(str(directory/f"operators-{arm}.trace.json"))
        operators[arm] = entry
        del server, prof
    write(directory/"profile-summary.json", dict(**metadata, records=records,
          operator_files=[f"operators-{arm}.json" for arm in ARMS],
          note="Phase wall times include profiler overhead; primary throughput uses uninstrumented confirmation runs. GPU graph time excludes CPU scheduling."))
