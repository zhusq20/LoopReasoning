"""Check whether one update relatively favors successful complete responses on paired prompts."""

import argparse
from collections import defaultdict
import json

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from ouro_depth_update import OUT, SEED, checkpoint, write_json


def informative_answers(folder):
    groups = defaultdict(list)
    for row in map(json.loads, (folder / "samples.jsonl").open()):
        groups[row["id"]].append(row)
    return [r for group in groups.values() if len({r["score"]["reward"] for r in group}) == 2 for r in group]


@torch.inference_mode()
def scores(model, rows, depth):
    model.model.total_ut_steps = depth
    result = {}
    order = sorted(rows, key=lambda row: len(row["input_ids"])+len(row["output_ids"]))
    for start in range(0, len(order), 4):
        group = order[start:start+4]
        seqs = [r["input_ids"] + r["output_ids"] for r in group]
        max_len = max(map(len, seqs))
        ids = torch.tensor([s + [0]*(max_len-len(s)) for s in seqs], device="cuda")
        # Right padding only occurs after the scored response; attention is causal.
        state = model.model(ids[:, :-1], use_cache=False)[0].last_hidden_state
        for j, (r, seq) in enumerate(zip(group, seqs, strict=True)):
            begin = len(r["input_ids"])
            logits = model.lm_head(state[j, begin-1:len(seq)-1]).float()
            result[r["id"], r["repeat"]] = -F.cross_entropy(logits, ids[j, begin:len(seq)]).item()
    return result


def main(arm):
    summary = json.loads((OUT / f"rl-{arm}.json").read_text())
    data = {"held4": informative_answers(OUT / f"eval-{arm}-base")}
    data.update({f"train{d}": informative_answers(OUT / f"train-{arm}-{d}") for d in (3, 4)})
    reports, base = {}, {}
    for name, directory in [("base", checkpoint(arm))] + [(str(d), summary["exports"][str(d)]["output"]) for d in (3, 4)]:
        model = AutoModelForCausalLM.from_pretrained(directory, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                                      local_files_only=True, attn_implementation="sdpa").cuda().eval()
        for split, rows in data.items():
            if name != "base" and split.startswith("train") and split[-1] != name:
                continue
            logp = scores(model, rows, int(split[-1]))
            if name == "base":
                base[split] = logp
                continue
            deltas = defaultdict(lambda: defaultdict(list))
            for r in rows:
                key = (r["id"], r["repeat"])
                deltas[r["id"]][int(r["score"]["reward"])].append(logp[key] - base[split][key])
            # Positive values favor the draws scored correct over those scored incorrect, within each question.
            ids = sorted(deltas)
            diff = np.array([np.mean(deltas[k][1])-np.mean(deltas[k][0]) for k in ids])
            draws = np.random.default_rng(SEED).integers(len(ids), size=(30000, len(ids)))
            ci = np.quantile(diff[draws].mean(1), [.025, .975])
            reports[f"{name}_{split}"] = dict(question_ids=ids, changes=diff.tolist(), mean=diff.mean(),
                                               ci_low=ci[0], ci_high=ci[1])
        del model
        torch.cuda.empty_cache()
    write_json(OUT / f"rl-replay-{arm}.json", reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["fixed", "mixed"])
    main(parser.parse_args().arm)
