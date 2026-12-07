"""Four-pass Ouro: share generated pass-2 KV and verify a pass-2 proposal in a two-row pipeline."""

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers import AutoModelForCausalLM, AutoTokenizer
from flashloop.weights import fused_mlp, project_qkv, repack_projection_weights
from kv_rounds import score, stop_reason
from loop_wavefront import decode_wavefront

ROOT = Path(__file__).resolve().parent
ARMS = ("full", "shared", "joint")
CAP = 256


class Decoder:
    def __init__(self, model, prefill_model, prompt, shared):
        self.model = model
        out = prefill_model(prompt, use_cache=True, logits_to_keep=1, exit_at_step=3)
        self.first = int(out.logits[0, -1].argmax())
        cache = out.past_key_values
        self.prompt = (cache.key_cache, cache.value_cache)
        self.prompt_length = prompt.size(1)
        self.layers = model.model.layers
        self.n = len(self.layers)
        self.shared = shared
        key = cache.key_cache[0]
        self.history = key.new_empty(
            2, 1 if shared else 4, self.n, key.size(1), CAP, key.size(3)
        )
        self.positions = torch.arange(
            self.prompt_length, self.prompt_length + CAP, device=key.device
        )
        cos, sin = model.model.rotary_emb(key, self.positions[None])
        self.cos, self.sin = cos[0], sin[0]
        self.rotate = sys.modules[type(model).__module__].rotate_half

    def embed(self, token):
        return self.model.model.embed_tokens(token.reshape(1)).reshape(1, -1)

    def readout(self, hidden):
        return self.model.lm_head(hidden).argmax(-1)

    def halves(self, hidden, offsets, positions, span=2):
        # In the pipeline row 0 verifies pass 3/4 of token x. Row 1 computes
        # passes 1/2 of the guessed next token, which may read x's committed pass-2 KV.
        cos = self.cos[list(positions)].unsqueeze(1)
        sin = self.sin[list(positions)].unsqueeze(1)
        for half in range(span):
            for li, layer in enumerate(self.layers):
                attention = layer.self_attn
                q, k, v = project_qkv(attention, layer.input_layernorm(hidden))
                q, k, v = (
                    t.view(len(positions), -1, attention.head_dim) for t in (q, k, v)
                )
                q = q * cos + self.rotate(q) * sin
                k = k * cos + self.rotate(k) * sin
                outputs = []
                for row, (offset, pos) in enumerate(zip(offsets, positions)):
                    loop = offset + half
                    slot = 0 if self.shared else loop
                    history = self.history[:, slot, li]
                    if not self.shared or loop == 1:
                        history[0, :, pos].copy_(k[row])
                        history[1, :, pos].copy_(v[row])
                    idx = loop * self.n + li
                    keys = torch.cat(
                        (
                            self.prompt[0][idx][0],
                            history[0, :, :pos],
                            k[row, :, None, :],
                        ),
                        dim=1,
                    )
                    vals = torch.cat(
                        (
                            self.prompt[1][idx][0],
                            history[1, :, :pos],
                            v[row, :, None, :],
                        ),
                        dim=1,
                    )
                    outputs.append(
                        scaled_dot_product_attention(
                            q[row, None, :, None, :], keys[None], vals[None]
                        ).reshape(-1)
                    )
                attended = attention.o_proj(torch.stack(outputs))
                hidden = hidden + layer.input_layernorm_2(attended)
                hidden = hidden + layer.post_attention_layernorm_2(
                    fused_mlp(layer.mlp, layer.post_attention_layernorm(hidden))
                )
            hidden = self.model.model.norm(hidden)
        return hidden

    def start(self, token, pos):
        return self.embed(self.history.new_tensor([token], dtype=torch.long))

    def advance(self, live, rounds, positions, span):
        return list(self.halves(torch.cat(live), rounds, positions, span).split(1))

    def top(self, hidden, pos, shallow):
        return int(self.readout(hidden).item())

    def rollback(self, pos):
        # Each row overwrites its own slot and reads only positions before it.
        pass

    def generate(self, tok, mode):
        result = [self.first]
        stops = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
        if mode == "pipe1":
            run = decode_wavefront(
                self, self.first, 4, 1, CAP, lambda out: stop_reason(tok, out, stops)
            )
            return run["tokens"], run["reason"], run["accepted"], run["proposed"]
        accepted = proposed = 0
        shallow = None
        reason = stop_reason(tok, result, stops)
        while reason is None and len(result) < CAP:
            pos = len(result) - 1
            if shallow is None:
                x = self.history.new_tensor([result[-1]], dtype=torch.long)
                shallow = self.halves(self.embed(x), (0,), (pos,))
            if mode in ("joint", "pipe2"):
                draft = self.readout(shallow)
                paired = torch.cat((shallow, self.embed(draft)), dim=0)
                both = self.halves(paired, (2, 0), (pos, pos + 1))
                verdict = self.readout(both[:1])
                hit = bool((verdict == draft).item())
                accepted += hit
                proposed += 1
                shallow = both[1:] if hit else None
            else:
                deep = self.halves(shallow, (2,), (pos,))
                verdict = self.readout(deep)
                shallow = None
            result.append(int(verdict.item()))
            reason = stop_reason(tok, result, stops)
        return result, reason or "limit", accepted, proposed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--arms", nargs="+", choices=(*ARMS, "pipe1", "pipe2"))
    p.add_argument(
        "--items-file", type=Path, help="JSON subset of the original selected IDs"
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            a.model,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )
    import copy

    prefill_model = copy.deepcopy(model)
    repack_projection_weights(model.model.layers)
    proto = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    data = [
        json.loads(s) for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]

    @torch.inference_mode()
    def run(i, mode):
        raw = data[i]
        prompt = proto["examples"] + proto["template"].format(question=raw["question"])
        ids = tok.encode(prompt, add_special_tokens=False, return_tensors="pt").cuda()
        torch.cuda.synchronize()
        start = time.perf_counter()
        d = Decoder(model, prefill_model, ids, mode in ("shared", "joint"))
        torch.cuda.synchronize()
        read = time.perf_counter()
        tokens, reason, hits, proposals = d.generate(tok, mode)
        torch.cuda.synchronize()
        end = time.perf_counter()
        text = tok.decode(tokens, skip_special_tokens=False)
        parsed = score(text, reason)
        prompt_size = sum(x.nbytes for bank in d.prompt for x in bank)
        return dict(
            item=i,
            mode=mode,
            gold=raw["answer"].rsplit("####", 1)[1].strip().replace(",", ""),
            answer=parsed,
            reason=reason,
            prompt_tokens=ids.numel(),
            out_tokens=len(tokens),
            prompt_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
            output_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
            prefill_s=read - start,
            decode_s=end - read,
            kv_prompt_bytes=prompt_size,
            kv_decode_capacity_bytes=d.history.nbytes,
            accepted=hits,
            proposed=proposals,
            text=text,
        )

    selected = proto["ids"][: a.count]
    arms = ARMS
    if a.confirm:
        unused = [i for i in range(len(data)) if i not in proto["ids"]]
        selected = random.Random(1202).sample(unused, a.count)
        arms = ("full", "joint")
    if a.arms:
        arms = tuple(a.arms)
        if len(set(arms)) != len(arms):
            raise ValueError("Duplicate arm")
    warm_id = next(
        i for i in range(len(data)) if i not in selected and i not in proto["ids"]
    )
    subset = set(selected)
    if a.items_file:
        subset = set(json.loads(a.items_file.read_text()))
        if not subset.issubset(selected):
            raise ValueError("Requested item outside frozen selection")
    for mode in arms:
        run(warm_id, mode)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        with a.out.open(newline="") as f:
            done = {(int(row["item"]), row["mode"]) for row in csv.DictReader(f)}
    with a.out.open("a", newline="") as f:
        w = None
        for j, i in enumerate(selected):
            if i not in subset or j % a.shards != a.shard:
                continue
            k = j // a.shards % len(arms)
            for mode in arms[k:] + arms[:k]:
                if (i, mode) in done:
                    continue
                row = run(i, mode)
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(row))
                    if not f.tell():
                        w.writeheader()
                w.writerow(row)
                f.flush()


if __name__ == "__main__":
    main()
