"""Frozen workloads and model-specific memory budgets for sustained serving."""

import hashlib
import json
import math
import random
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/serving_budget/model_budgets"
ARMS = ("full", "spec", "shared", "joint")
MODELS = ("ouro-1.4b", "ouro-2.6b", "dory1.0-4b-bf16", "huginn-0125",
          "parcae-770m", "inkling-2-mini", "tml-d24-varloop-research")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def confirmation_seeds(out, manifest):
    """Allow an explicitly recorded reduction of repeats without changing workloads."""
    path = Path(out) / "measurement_policy.json"
    repeats = read(path)["confirmation_repeats"] if path.exists() else len(manifest["seeds"])
    assert 1 <= repeats <= len(manifest["seeds"])
    return manifest["seeds"][:repeats]


def make_manifest(out=OUT):
    path = out / "protocol.json"
    if path.exists():
        return read(path)
    dataset = (ROOT / "data/gsm8k_test.jsonl").read_bytes()
    donor = read(ROOT / "results/kv_rounds/protocol.json")
    prior = read(ROOT / "results/terminal_kv/gsm128/protocol.json")
    excluded = (set(donor["ids"]) | set(prior["inherited"]) | set(prior["additional"])
                | set(read(ROOT / "results/batch_kv/confirmation_ids.json")))
    eligible = [i for i in range(len(dataset.splitlines())) if i not in excluded]
    ids = random.Random(12062026).sample(eligible, 769)
    manifest = dict(
        version=1, dataset_sha256=hashlib.sha256(dataset).hexdigest(),
        tune=ids[:256], held=ids[256:768], warm=ids[-1], excluded=sorted(excluded),
        examples=donor["examples"], template=donor["template"],
        cap=256, supplemental_cap=512, prompt_alignment=64,
        seeds=[61201, 61202, 61203], tune_seed=61200,
        target_full_kv_slots=[8, 32, 96], maximum_budget_gib=120,
        search_seconds=12, search_ticks=64, confirm_seconds=60, confirm_ticks=128,
        quality="First complete 512-request permutation in confirmation repeat zero.",
        token_count="Emitted output including first and stop tokens; excludes prompts and rejected guesses.",
    )
    write(path, manifest)
    return manifest


class Workload:
    def __init__(self, weights, bos, manifest):
        self.tune, self.held, self.warm = manifest["tune"], manifest["held"], manifest["warm"]
        assert len(set(self.tune)) == 256 and len(set(self.held)) == 512
        assert set(self.tune).isdisjoint(self.held)
        self.tk = Tokenizer.from_file(str(weights / "tokenizer.json"))
        self.eos = {1} if weights.name == "parcae-770m" else set()
        for name in ("config.json", "generation_config.json"):
            if (weights / name).exists():
                eos = read(weights / name).get("eos_token_id")
                if eos is not None:
                    self.eos.update(eos if isinstance(eos, list) else [eos])
        end = self.tk.token_to_id("<|im_end|>")
        if end is not None:
            self.eos.add(end)
        raw = (ROOT / "data/gsm8k_test.jsonl").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == manifest["dataset_sha256"]
        data = [json.loads(x) for x in raw.splitlines()]
        self.prompts, self.gold = {}, {}
        for item in self.tune + self.held + [self.warm]:
            prompt = manifest["examples"] + manifest["template"].format(question=data[item]["question"])
            self.prompts[item] = ([] if bos is None else [bos]) + self.tk.encode(prompt, add_special_tokens=False).ids
            self.gold[item] = data[item]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        alignment = manifest["prompt_alignment"]
        self.width = alignment * math.ceil(max(map(len, self.prompts.values())) / alignment)


def budget_plan(pilot, manifest):
    """Use measured fixed and per-slot costs, without examining throughput."""
    probes = pilot["probes"]
    full = probes["full-1"]
    slot = full["slot_bytes"]
    # Include graph/workspace costs of both full-KV arms. A safety allowance
    # makes the low point usable without excluding methods during point selection.
    fixed = max(probes[f"{arm}-1"]["peak_bytes"] - probes[f"{arm}-1"]["slot_bytes"]
                for arm in ARMS)
    fixed = max(fixed, pilot["load_peak_bytes"])
    gib = 2**30
    budgets = sorted(set(min(manifest["maximum_budget_gib"],
                             math.ceil((fixed + target * slot) / gib + 0.75))
                         for target in manifest["target_full_kv_slots"]))
    return dict(model=pilot["model"], budgets_gib=budgets,
                fixed_bound_gib=fixed / gib, full_slot_mib=slot / 2**20,
                shared_slot_mib=probes["shared-1"]["slot_bytes"] / 2**20,
                prompt_width=pilot["prompt_width"], cap=pilot["cap"],
                target_slots=manifest["target_full_kv_slots"],
                selection="ceil(fixed bound + target slots * full KV slot bytes + 0.75 GiB), capped at 120 GiB")


if __name__ == "__main__":
    print(json.dumps(make_manifest(), indent=2))
