"""Measure peak sustained serving at three model-specific memory budgets."""

import argparse
import hashlib
import random
import sys
import time
from pathlib import Path

import torch

from bench_serving_budget import GIB, Memory, POLICY, device_use, release
from convergence_infra_engine import NativeRunner, InklingRunner
from ouro_serving import ServingDecode
from recurrent_serving import RecurrentServing
from gpu_activity import GPUActivity, GPUInterferenceError
from serving_peak_protocol import ARMS, OUT, Workload, budget_plan, confirmation_seeds, digest, make_manifest, read, write
from steady_serving import window


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=POLICY)
    ap.add_argument("weights", type=Path)
    ap.add_argument("budget", type=int)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--ink-direct", action="store_true",
                    help="Read compact Inkling KV directly (use a separate output directory)")
    ap.add_argument("--cap", type=int)
    a = ap.parse_args()
    if a.ink_direct and (not a.model.startswith(("inkling", "tml-")) or a.out.resolve() == OUT.resolve()):
        ap.error("--ink-direct needs Inkling weights and a separate --out")
    if a.model == "tml-d24-varloop-research" and a.out.resolve() == OUT.resolve():
        ap.error("Use a separate --out for three passes. The archived sweep used five.")
    manifest = make_manifest(a.out)
    if a.ink_direct:
        manifest = dict(manifest, inkling_attention="direct")
    cap = a.cap or manifest["cap"]
    protocol_hash = digest(dict(protocol=manifest, cap=cap))
    root = a.out / a.model
    directory = root / ("pilot" if a.pilot else f"{a.budget}GiB")
    if cap != manifest["cap"]:
        directory = directory / f"cap{cap}"
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.init()
    card = str(torch.cuda.get_device_properties(0).uuid)
    activity = GPUActivity(card)
    activity.wait_exclusive()
    idle = device_use()
    if idle > GIB:
        raise GPUInterferenceError(f"GPU must be exclusive; device occupancy is {idle/GIB:.2f} GiB")
    limit = a.budget * GIB
    torch.cuda.set_per_process_memory_fraction((limit - idle - GIB/2) / torch.cuda.get_device_properties(0).total_memory)
    ink = a.model.startswith(("inkling", "tml-"))
    for attempt in range(3):
        activity.wait_exclusive()
        load_start = time.time()
        release()
        memory = Memory()
        runner = None
        try:
            runner = (InklingRunner if ink else NativeRunner)(a.model, a.weights)
            load_peak = memory.bound()
        except torch.OutOfMemoryError:
            if not activity.since(load_start)["foreign_samples"]:
                raise
        load_activity = activity.since(load_start)
        if not load_activity["foreign_samples"]:
            break
        write(directory/"interference"/f"loading-{load_start:.6f}.json", load_activity)
        runner = None
        release()
    else:
        raise GPUInterferenceError("Another process repeatedly overlapped checkpoint loading")
    runner.broadcast_warmup = True
    runner.ink_direct = a.ink_direct
    workload = Workload(a.weights, runner.bos, manifest)
    depth, donor = POLICY[a.model]
    source_files = ("bench_peak_serving.py", "serving_peak_protocol.py", "steady_serving.py",
                    "search_steady_serving.py", "ouro_serving.py", "recurrent_serving.py",
                    "inkling_continuous_stages.py", "continuous_kv_decode.py", "batch_kv_decode.py",
                    "profile_inkling_serving_peak.py", "convergence_infra_engine.py",
                    "bench_serving_budget.py", "kv_rounds.py", "gpu_activity.py")
    if a.ink_direct:
        source_files += ("inkling_direct.py",)
    sources = {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in source_files}
    metadata = dict(model=a.model, budget_gib=a.budget, gpu=card, cap=cap,
                    prompt_width=workload.width, protocol_hash=protocol_hash)
    if a.model == "tml-d24-varloop-research":
        metadata.update(loops=depth, draft_loop=(depth+1)//2, kv_loop=donor)
    environment_path = directory / ("profile-environment.json" if a.profile else "environment.json")
    if environment_path.exists():
        previous = read(environment_path)
        if ("inkling_direct.py" in previous.get("sources", {})) != a.ink_direct and previous.get("status") != "device reserved":
            ap.error("Use separate output directories for direct and packed attention")
        if previous.get("status") != "device reserved":
            write(directory / "environment_history" / f"{digest(previous)}.json", previous)
    for name, sha in sources.items():
        snapshot = a.out / "sources" / f"{sha}.py"
        if not snapshot.exists():
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes((Path(__file__).parent/name).read_bytes())
    write(environment_path, dict(**metadata, load_peak_bytes=load_peak, recorded_unix=time.time(),
        torch=torch.__version__, cuda=torch.version.cuda, python=sys.version, sources=sources,
        load_gpu_activity=load_activity,
        measurement_policy=read(a.out/"measurement_policy.json") if (a.out/"measurement_policy.json").exists() else None,
        parameter_bytes=sum(t.numel()*t.element_size() for t in runner.model.parameters())))

    def build(arm, b):
        arguments = (runner, workload.prompts[workload.warm], workload.warm, b,
                     arm in ("shared", "joint"), arm in ("spec", "joint"), workload.width, cap)
        return ServingDecode(*arguments) if a.model.startswith("ouro") else RecurrentServing(*arguments, depth=depth, donor=donor)

    def measure_once(arm, b, order, name, calibration=False):
        path = directory / f"{name}.json"
        if path.exists():
            row = read(path)
            assert all(row[k] == v for k, v in metadata.items()), (path, metadata)
            assert (row["arm"], row["batch"], row["order"]) == (arm, b, order)
            return row
        started = time.time()
        release()
        mem = Memory()
        server = None
        try:
            server = build(arm, b)
            mem.sample()
            longest = max(workload.prompts, key=lambda i: len(workload.prompts[i]))
            server.admit(0, workload.prompts[longest], longest)
            mem.sample()
            record = {}
            if not calibration:
                confirm = name.startswith("confirm-")
                profiling = name.startswith("profile-")
                record = window(server, workload, order, mem, cap,
                    min_seconds=20 if profiling else manifest["confirm_seconds"] if confirm else manifest["search_seconds"],
                    min_ticks=64 if profiling else manifest["confirm_ticks"] if confirm else manifest["search_ticks"],
                    min_completions=max(8, b) if confirm else max(2, b//4),
                    collect_answers=confirm and name.endswith("-0"), profile=profiling)
            peak = max(load_peak, mem.bound())
            row = dict(**metadata, arm=arm, batch=b, order=order,
                       peak_bytes=peak, slot_bytes=server.engine.bytes//b,
                       tail_slot_bytes=server.engine.tail_bytes//b,
                       reserved_bytes=torch.cuda.max_memory_reserved(), outside_bytes=mem.outside_allocator,
                       allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                       kv_pack_max_bytes=server.engine.ink_pack_max_bytes if ink else 0,
                       convolution_scratch_bytes=(server.stages.cache.conv_scratch.nbytes
                           if ink and server.stages is not None else 0),
                       feasible=peak <= limit, **record)
        except torch.OutOfMemoryError:
            row = dict(**metadata, arm=arm, batch=b, order=order, feasible=False, reason="allocator OOM")
        finally:
            del server
        row["started_unix"] = started
        row["finished_unix"] = time.time()
        write(path, row)
        print(name, b, row["feasible"], round(row.get("tokens", 0)/row.get("seconds", 1), 2), flush=True)
        return row

    def measure(arm, b, order, name, calibration=False):
        path = directory / f"{name}.json"
        if path.exists():
            return measure_once(arm, b, order, name, calibration)
        for attempt in range(3):
            activity.wait_exclusive()
            row = measure_once(arm, b, order, name, calibration)
            row["gpu_activity"] = activity.since(row["started_unix"])
            if not row["gpu_activity"]["foreign_samples"]:
                write(path, row)
                return row
            row.update(feasible=False, reason="another GPU process overlapped this measurement")
            write(directory/"interference"/f"{name}-{row['started_unix']:.6f}.json", row)
            path.unlink()
            print("Excluded overlapping GPU activity:", name, flush=True)
            release()
            activity.wait_exclusive()
            time.sleep(1)
        raise GPUInterferenceError(f"Repeated overlapping GPU activity during {name}")

    if a.pilot:
        probes = {f"{arm}-1": measure(arm, 1, [], f"probe-{arm}-1", calibration=True) for arm in ARMS}
        assert all(r["feasible"] for r in probes.values())
        pilot = dict(**metadata, load_peak_bytes=load_peak, probes=probes)
        write(root / "pilot.json", pilot)
        write(root / "budgets.json", budget_plan(pilot, manifest))
        release()
        if a.model.startswith("ouro"):
            from check_serving_budget import check
            result = check(build, workload, ticks=2*cap+80)
        else:
            from check_recurrent_serving import check
            result = check(build, workload, **({"head": runner.model.logit_softcap} if ink else {}))
        write(root / "verifier_check.json", result)
        return
    if a.profile:
        from profile_inkling_serving_peak import profile
        profile(build, workload, measure, directory, metadata, activity=activity)
        return
    from search_steady_serving import fallback, select
    selection = {}
    for arm in ARMS:
        path = directory / f"selection-{arm}.json"
        if path.exists():
            result = read(path)
            assert result["protocol_hash"] == protocol_hash and result["gpu"] == card
        else:
            result = dict(**metadata, arm=arm, **select(arm, workload, measure, limit, manifest["tune_seed"]))
            write(path, result)
        selection[arm] = result
        if result["status"] != "selected":
            raise RuntimeError(f"No usable concurrency for {arm}: {result['status']}; inspect memory and device activity before retrying")
    # Method order is counterbalanced independently of the selected concurrency.
    seeds = confirmation_seeds(a.out, manifest)
    for rep in range(len(seeds)):
        arms = ARMS if rep == 0 else ARMS[::-1] if rep == 1 else ARMS[2:] + ARMS[:2]
        for arm in arms:
            chosen = selection[arm]
            if chosen["status"] != "selected":
                continue
            while True:
                b = chosen["batch"]
                # If a later repeat fails, the replacement must also pass every
                # earlier order; cached successful rows remain auditable.
                for check_rep in range(rep+1):
                    check_order = random.Random(manifest["seeds"][check_rep]).sample(workload.held, len(workload.held))
                    row = measure(arm, b, check_order, f"confirm-{arm}-{b}-{check_rep}")
                    if not row["feasible"]:
                        break
                if row["feasible"]:
                    break
                chosen = fallback(arm, chosen, workload, measure, manifest["tune_seed"], check_rep)
                selection[arm] = chosen
                write(directory/f"selection-{arm}.json", chosen)
                print("Feasibility fallback", arm, b, "to", chosen["batch"], flush=True)
    for arm, chosen in selection.items():
        result = dict(chosen)
        if chosen["status"] == "selected":
            b = chosen["batch"]
            runs = [read(directory/f"confirm-{arm}-{b}-{rep}.json") for rep in range(len(seeds))]
            result.update(status="measured", output_tokens_s=sum(r["tokens"] for r in runs)/sum(r["seconds"] for r in runs),
                          confirmation_repeats=len(seeds),
                          min_tokens_s=min(r["tokens"]/r["seconds"] for r in runs),
                          max_tokens_s=max(r["tokens"]/r["seconds"] for r in runs))
        write(directory / f"result-{arm}.json", result)


if __name__ == "__main__":
    try:
        main()
    except GPUInterferenceError as error:
        print("Temporary GPU contention:", error, flush=True)
        raise SystemExit(75)
