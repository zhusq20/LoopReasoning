"""Separate admission, decode graph, host scheduling, and eager operator costs."""

import random
import time

import torch

from bench_serving_budget import release
from gpu_activity import GPUInterferenceError
from serving_peak_protocol import ARMS, read, write


def profile(build, workload, measure, directory, metadata, activity=None):
    selections = {arm: read(directory/f"selection-{arm}.json") for arm in ARMS}
    small = min(8, *(r["batch"] for r in selections.values()))
    matched = min(selections[arm]["batch"] for arm in ("shared", "joint"))
    sizes = sorted({small, matched})
    # Compare all four paths at a small common batch, then isolate the added
    # speculation cost near the two KV-sharing paths' measured operating points.
    # Full-KV arms need not fit this larger, identical shared/joint batch.
    tasks = [(small, arm) for arm in ARMS]
    if matched != small:
        tasks += [(matched, arm) for arm in ("shared", "joint")]
    order = random.Random(61201).sample(workload.held, len(workload.held))
    records = []
    for b, arm in tasks:
        row = measure(arm, b, order, f"profile-{arm}-{b}")
        if not row["feasible"]:
            raise RuntimeError(f"Matched-concurrency diagnostic failed: {arm}, batch {b}")
        generated = row["tokens"] - row["requests"]
        records.append(dict(arm=arm, batch=b, tokens_s=row["tokens"]/row["seconds"],
            seconds=row["seconds"], requests=row["requests"], ticks=row["ticks"],
            acceptance=row["accepted"]/row["proposed"] if row["proposed"] else None,
            repair_fraction=row["repair_row_ticks"]/(b*row["ticks"]),
            committed_per_row_tick=generated/(b*row["ticks"]),
            graph_ms_per_tick=1000*row["decode_gpu_seconds"]/row["ticks"],
            serving_peak_GiB=(row["reserved_bytes"]+row["outside_bytes"])/2**30,
            persistent_KV_GiB=b*row["slot_bytes"]/2**30,
            non_KV_peak_GiB=(row["reserved_bytes"]+row["outside_bytes"]-b*row["slot_bytes"])/2**30,
            decode_gpu_seconds=row["decode_gpu_seconds"], **row["timing"]))
    operators = {}
    layout = None
    for arm in ARMS:
        path = directory / f"operators-{arm}.json"
        if path.exists():
            operators[arm] = read(path)
            continue
        release()
        if activity:
            activity.wait_exclusive()
        operator_start = time.time()
        server = build(arm, sizes[0])
        config = server.engine.r.cfg
        pre = config.loop_layer_index_start
        block = config.loop_layer_index_end - pre
        post = config.num_hidden_layers - config.loop_layer_index_end
        depth = server.engine.depth
        shallow = (depth + 1)//2
        layout = dict(pre_layers=pre, recurrent_layers=block, post_layers=post,
                      depth=depth, draft_depth=shallow,
                      baseline_layer_rows_per_request=pre+depth*block+post,
                      speculative_layer_rows_per_tick_per_request=pre+depth*block+2*post,
                      baseline_serial_layer_stages=pre+depth*block+post,
                      speculative_serial_layer_stages=pre+shallow*block+post,
                      baseline_output_head_rows=1, speculative_output_head_rows=2,
                      interpretation="Layer-row counts describe work scheduled per tick. A speculative repair tick emits no output. These counts are not FLOP estimates or measured times.")
        for row in range(sizes[0]):
            item = workload.tune[row]
            server.admit(row, workload.prompts[item], item)
        # The operator diagnostic uses eager calls to preserve PyTorch attribution.
        # It is separate from the CUDA-graph wall-time benchmark above.
        for _ in range(4):
            server.tick()
        torch.cuda.synchronize()
        # Attribute kernels to actual layer executions, including the extra
        # suffix rows. These scopes have no overlap between different layers.
        hooks, scopes = [], {}
        def annotate(module, label):
            scopes[id(module)] = []
            def enter(layer, args):
                rows = args[0].shape[0] if args else 0
                context = torch.profiler.record_function(f"stage/{label}/rows={rows}")
                context.__enter__()
                scopes[id(layer)].append(context)
            def leave(layer, args, output):
                scopes[id(layer)].pop().__exit__(None, None, None)
            hooks.extend((module.register_forward_pre_hook(enter), module.register_forward_hook(leave)))
        tm = server.engine.r.model.model.language_model
        for index, layer in enumerate(tm.layers):
            label = "prefix" if index < pre else "recurrent" if index < pre+block else "suffix"
            annotate(layer, label)
        annotate(server.engine.r.model.lm_head, "output_head")
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA],
                                        record_shapes=True) as prof:
                for _ in range(8):
                    server.tick()
                torch.cuda.synchronize()
        finally:
            for hook in hooks:
                hook.remove()
        events = []
        stages = []
        for event in prof.key_averages(group_by_input_shape=True):
            if event.device_type != torch.autograd.DeviceType.CPU:
                continue  # Do not count CUDA kernels again alongside their owning operators.
            if event.key.startswith("stage/"):
                stages.append(dict(name=event.key, count=event.count,
                                   inclusive_gpu_us=event.device_time_total))
            gpu = event.self_device_time_total
            if gpu > 0:
                events.append(dict(name=event.key, count=event.count,
                                   self_gpu_us=gpu, shapes=event.input_shapes))
        events.sort(key=lambda x: x["self_gpu_us"], reverse=True)
        layer_rows = sum(e["count"]*int(e["name"].rsplit("=",1)[1]) for e in stages
                         if not e["name"].startswith("stage/output_head/"))
        head_rows = sum(e["count"]*int(e["name"].rsplit("=",1)[1]) for e in stages
                        if e["name"].startswith("stage/output_head/"))
        speculative = arm in ("spec", "joint")
        expected_layers = layout["speculative_layer_rows_per_tick_per_request" if speculative else "baseline_layer_rows_per_request"]
        assert layer_rows == 8*sizes[0]*expected_layers, (arm, layer_rows, stages)
        assert head_rows == 8*sizes[0]*(2 if speculative else 1), (arm, head_rows)
        assert events and any(e["inclusive_gpu_us"] > 0 for e in stages), "CUDA profiler returned no GPU stage timings"
        entry = dict(arm=arm, batch=sizes[0], ticks=8, mode="eager operator diagnostic", layout=layout,
                     observed_layer_rows=layer_rows, observed_output_head_rows=head_rows,
                     self_gpu_us=sum(e["self_gpu_us"] for e in events), operators=events, stages=stages)
        if activity:
            entry["gpu_activity"] = activity.since(operator_start)
            if entry["gpu_activity"]["foreign_samples"]:
                write(directory/"interference"/f"operators-{arm}-{operator_start:.6f}.json",entry)
                raise GPUInterferenceError(f"Another GPU process overlapped the {arm} operator trace")
        write(path, entry)
        prof.export_chrome_trace(str(directory/f"operators-{arm}.trace.json"))
        operators[arm] = entry
        del server, prof
    if layout is None:
        layout = operators["full"]["layout"]
    write(directory/"profile-summary.json", dict(**metadata, records=records,
          layout=layout,
          operator_files=[f"operators-{arm}.json" for arm in ARMS],
          note="Phase wall times include profiler overhead; primary throughput uses uninstrumented confirmation runs. GPU graph time excludes CPU scheduling."))
