"""Teacher-force the same tokens through Hugging Face and the serial/pipelined KV readers."""

import argparse
import copy
import csv
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from bench_joint_loop import Decoder, ROOT, repack_projection_weights


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    hf = (
        AutoModelForCausalLM.from_pretrained(
            a.model,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )
    fused = copy.deepcopy(hf)
    repack_projection_weights(fused.model.layers)
    questions = [
        json.loads(s) for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    proto = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    # Gold solution text produces both accepted and rejected proposals along a common forced path.
    ids = [i for i in range(len(questions)) if i not in proto["ids"]][:8]
    rows = []
    for i in ids:
        q = questions[i]
        prompt = tok.encode(
            proto["examples"] + proto["template"].format(question=q["question"]),
            add_special_tokens=False,
            return_tensors="pt",
        ).cuda()
        path = tok.encode(
            " " + q["answer"], add_special_tokens=False, return_tensors="pt"
        )[0, :17].cuda()
        for shared in (False, True):
            d = Decoder(fused, hf, prompt, shared)
            pair = Decoder(fused, hf, prompt, True) if shared else None
            cache = hf(
                prompt, use_cache=True, logits_to_keep=1, exit_at_step=3
            ).past_key_values
            previous_pair = None
            for j, x in enumerate(path[:-1]):
                o = hf(
                    x.view(1, 1),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                    exit_at_step=3,
                )
                cache = o.past_key_values
                if shared:
                    for li in range(d.n):
                        for bank in (cache.key_cache, cache.value_cache):
                            source = bank[d.n + li][:, :, -1:]
                            for r in (0, 2, 3):
                                bank[r * d.n + li][:, :, -1:].copy_(source)
                first = d.halves(d.embed(x), (0,), (j,))
                deep = d.halves(first, (2,), (j,))
                native_logits = o.logits[0, -1].float()
                logits = fused.lm_head(deep)[0].float()
                top = native_logits.argmax().item()
                row = dict(
                    item=i,
                    shared=int(shared),
                    step=j,
                    hf_top=top,
                    serial_top=logits.argmax().item(),
                    serial_relative_l2=(logits - native_logits).norm().item()
                    / native_logits.norm().item(),
                )
                if shared:
                    if previous_pair is None:
                        previous_pair = pair.halves(pair.embed(x), (0,), (j,))
                    h = pair.halves(
                        torch.cat([previous_pair, pair.embed(path[j + 1])]),
                        (2, 0),
                        (j, j + 1),
                    )
                    previous_pair = h[1:]
                    row["pipeline_top"] = int(pair.readout(h[:1]).item())
                    row["pipeline_relative_l2"] = (
                        fused.lm_head(h[:1])[0].float() - native_logits
                    ).norm().item() / native_logits.norm().item()
                rows.append(row)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[-1]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
