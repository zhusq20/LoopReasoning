"""Measure four load curves on one GPU using a frozen runtime snapshot."""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import torch

from bench_serving_budget import GIB, Memory, POLICY, device_use, release
from convergence_infra_engine import NativeRunner, InklingRunner
from gpu_activity import GPUActivity, GPUInterferenceError
from latency_serving import window
from ouro_serving import ServingDecode
from recurrent_serving import RecurrentServing
from serving_peak_protocol import ARMS, MODELS, Workload, digest, read, write


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model",choices=(*MODELS, "inkling-2-mini-base"))
    ap.add_argument("--weights",type=Path,default=Path("/tmp/lr-supp/models"))
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--smoke",action="store_true")
    a = ap.parse_args()
    protocol = read(a.out/"protocol.json")
    plan = protocol["models"][a.model]
    if a.model == "tml-d24-varloop-research" and plan.get("loops") != POLICY[a.model][0]:
        ap.error("Inkling-V needs a new three-pass protocol. Do not resume the archived sweep.")
    directory = a.out / ("smoke" if a.smoke else "measurements") / a.model
    directory.mkdir(parents=True,exist_ok=True)
    # Every runtime module must come from the pinned snapshot. Never silently
    # resume an experiment after another chat changes an engine implementation.
    source = Path(__file__).resolve().parent
    for name,sha in protocol["source_hashes"].items():
        assert hashlib.sha256((source/name).read_bytes()).hexdigest() == sha, name
    for name,sha in protocol["adapter_hashes"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == sha, name
    torch.set_num_threads(1)
    torch.cuda.init()
    card = str(torch.cuda.get_device_properties(0).uuid)
    activity = GPUActivity(card)
    activity.wait_exclusive()
    idle = device_use()
    limit = plan["budget_gib"] * GIB
    assert idle < GIB
    torch.cuda.set_per_process_memory_fraction(
        (limit-idle-GIB/2)/torch.cuda.get_device_properties(0).total_memory)
    metadata = dict(model=a.model,budget_gib=plan["budget_gib"],gpu=card,
                    cap=protocol["cap"],protocol_hash=digest(protocol))
    if a.model == "tml-d24-varloop-research":
        depth, donor = POLICY[a.model]
        metadata.update(loops=depth, draft_loop=(depth+1)//2, kv_loop=donor)
    env_path = directory/"environment.json"
    if env_path.exists():
        old = read(env_path)
        assert old["gpu"] == card
        if "protocol_hash" in old:
            assert old["protocol_hash"] == metadata["protocol_hash"]
    load_start = time.time()
    release()
    memory = Memory()
    weights = a.weights/a.model
    ink = a.model.startswith(("inkling", "tml-"))
    runner = (InklingRunner if ink else NativeRunner)(a.model,weights)
    runner.broadcast_warmup = True
    load_peak = memory.bound()
    load_activity = activity.since(load_start)
    if load_activity["foreign_samples"]:
        raise GPUInterferenceError("Another GPU process overlapped loading")
    write(env_path,dict(**metadata,torch=torch.__version__,cuda=torch.version.cuda,
        python=sys.version,load_peak_bytes=load_peak,load_gpu_activity=load_activity,
        source_directory=str(source),started_unix=load_start))
    workload = Workload(weights,runner.bos,protocol["workload"])
    depth,donor = POLICY[a.model]

    def build(arm,b):
        args = (runner,workload.prompts[workload.warm],workload.warm,b,
                arm in ("shared","joint"),arm in ("spec","joint"),
                workload.width,protocol["cap"])
        return ServingDecode(*args) if a.model.startswith("ouro") else RecurrentServing(*args,depth=depth,donor=donor)

    def measure(arm,b,probe=False):
        path = directory/f"{'capacity' if probe else 'point'}-{arm}-{b}.json"
        if path.exists():
            r = read(path)
            assert all(r[k] == v for k,v in metadata.items())
            return r
        activity.wait_exclusive()
        started = time.time()
        release()
        mem = Memory()
        server = None
        try:
            server = build(arm,b)
            longest = max(workload.prompts,key=lambda k:len(workload.prompts[k]))
            server.admit(0,workload.prompts[longest],longest)
            for _ in range(4):
                server.replay()
            record = {}
            if not probe:
                record = window(server,workload,protocol["order"],protocol["warm_order"],
                    mem,protocol["cap"],cohort_size=4 if a.smoke else protocol["cohort_size"],
                    min_seconds=2 if a.smoke else protocol["min_seconds"],
                    min_ticks=8 if a.smoke else protocol["min_ticks"])
            peak = max(load_peak,mem.bound())
            r = dict(**metadata,arm=arm,batch=b,feasible=peak<=limit,
                     peak_bytes=peak,slot_bytes=server.engine.bytes//b,**record)
            if not r["feasible"]:
                r["reason"] = "measured memory exceeds budget"
        except torch.OutOfMemoryError:
            r = dict(**metadata,arm=arm,batch=b,feasible=False,reason="allocator OOM")
        finally:
            del server
        r.update(started_unix=started,finished_unix=time.time(),gpu_activity=activity.since(started))
        if r["gpu_activity"]["foreign_samples"]:
            write(directory/"interference"/f"{path.stem}-{started:.6f}.json",r)
            raise GPUInterferenceError("Another GPU process overlapped a measurement")
        write(path,r)
        print(path.stem,r["feasible"],round(r.get("tokens",0)/r.get("seconds",1),2),flush=True)
        return r

    if a.smoke:
        for b in (1,2):
            for arm in ARMS:
                assert measure(arm,b)["feasible"]
        write(directory/"done.json",metadata)
        return
    capacities = {}
    for arm in ARMS:
        assert measure(arm,1,True)["feasible"], (arm,"single-request OOM")
        low,high = 1,max(2,plan["prior_capacity"][arm])
        while measure(arm,high,True)["feasible"]:
            low,high = high,max(high+1,int(high*1.25))
        while high-low>max(1,low//50):
            mid = (low+high)//2
            if measure(arm,mid,True)["feasible"]:
                low=mid
            else:
                high=mid
        capacities[arm] = dict(feasible=low,first_failure=high)
    write(directory/"capacities.json",capacities)
    mates = dict(full="spec",spec="full",shared="joint",joint="shared")
    grids = {}
    for arm in ARMS:
        top = capacities[arm]["feasible"]
        paired = min(top,capacities[mates[arm]]["feasible"])
        grids[arm] = sorted({b for b in protocol["base_concurrencies"]+
            [top,paired,plan["prior_selected"][arm]] if b<=top})
    write(directory/"grid.json",grids)
    # Rotate method order across concurrency levels to reduce time-order bias.
    for i,b in enumerate(sorted(set().union(*map(set,grids.values())))):
        order = ARMS[i%4:]+ARMS[:i%4]
        for arm in order:
            if b in grids[arm]:
                measure(arm,b)
    # Allocation-only limits can fail during real replacements. Keep the failure
    # and finish a nearby lower point instead of treating it as a speed result.
    for arm in ARMS:
        b = grids[arm][-1]
        while not measure(arm,b)["feasible"]:
            if b == 1:
                raise RuntimeError(f"{arm} cannot run one full request stream")
            b = max(1,b-max(1,b//50))
            grids[arm] = sorted(set(grids[arm]+[b]))
        capacities[arm]["largest_stream_feasible"] = b
    write(directory/"grid.json",grids)
    write(directory/"capacities.json",capacities)
    write(directory/"done.json",dict(**metadata,grids=grids,capacities=capacities))


if __name__ == "__main__":
    try:
        main()
    except GPUInterferenceError as error:
        print(error,flush=True)
        raise SystemExit(75)
