"""Freeze workload, runtime source and the load-sweep measurement contract."""

import hashlib
import random
import shutil
from pathlib import Path

from serving_peak_protocol import ARMS, MODELS, OUT as PRIOR, ROOT, digest, read, write

OUT = ROOT / "results/serving_latency"


def prepare(out=OUT):
    path = out / "protocol.json"
    if path.exists():
        return read(path)
    prior = read(PRIOR / "protocol.json")
    order = random.Random(prior["seeds"][0]).sample(prior["held"],len(prior["held"]))
    warm = random.Random(prior["tune_seed"]).sample(prior["tune"],len(prior["tune"]))
    plans = {}
    for model in MODELS:
        budget = read(PRIOR/model/"budgets.json")["budgets_gib"][-1]
        old = {arm:read(PRIOR/model/f"{budget}GiB"/f"result-{arm}.json") for arm in ARMS}
        plans[model] = dict(budget_gib=prior["maximum_budget_gib"],reference_budget_gib=budget,
            prior_capacity={a:r["largest_tested_feasible"] for a,r in old.items()},
            prior_selected={a:r["batch"] for a,r in old.items()})
    # Preserve a complete local Python-module snapshot; model adapters and weights
    # remain in their existing locations, with their source digests recorded.
    source = out / "source"
    source.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for p in sorted(ROOT.glob("*.py")):
        data = p.read_bytes()
        (source/p.name).write_bytes(data)
        hashes[p.name] = hashlib.sha256(data).hexdigest()
    for name in ("data", "results"):
        (source/name).symlink_to(ROOT/name,target_is_directory=True)
    adapters = {}
    for base in (ROOT.parent/"vllm-rlt/vllm_rlt",Path("/tmp/lr-supp/par")):
        for p in sorted(base.rglob("*.py")):
            adapters[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    protocol = dict(version=1,workload=prior,order=order,warm_order=warm,
        cohort_size=128,min_seconds=60,min_ticks=128,cap=prior["cap"],repeats=1,
        base_concurrencies=[1,2,4,8,16,32,48,64,96,128,192,256,384,512,768,1024],models=plans,
        source_hashes=hashes,adapter_hashes=adapters,
        load="Closed-loop fixed concurrent requests, zero think time; no external waiting queue.",
        latency="Host-visible first/each/last token minus request-ready timestamp; replacement prefill waiting included.",
        throughput="All emitted output in the same timed window, including first and stop tokens; excluding input and rejected guesses.",
        cohort="First 128 new admissions in the frozen 512-question evaluation permutation; all complete under sustained load before stopping.",
        capacity="Fresh allocation boundary per method, then full workload validation; failures retained.",
        memory_budget="Common 120 GiB single-GPU allowance; sweep extends beyond the prior model-specific budget to include high load.",
        boundary_tolerance="At most one slot or two percent of feasible concurrency.")
    write(path,protocol)
    return protocol


if __name__ == "__main__":
    p = prepare()
    print(digest(p))
