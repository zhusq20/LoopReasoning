"""Paired interventions on the recurrent input paths of released language models."""

import argparse
import json
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import torch
from loop_roles_engine import Engine, ROOT, path_of
from safetensors import safe_open

OUT = ROOT / "results/real_loop_paths"
INK = ("inkling-2-mini", "tml-d24-varloop-research")
NATIVE = {"huginn-0125": 32, "ouro-1.4b": 4, "ouro-2.6b": 4, INK[0]: 3, INK[1]: 5}


def questions(count):
    def read(file):
        return [json.loads(s) for s in (ROOT / "data" / file).read_text().splitlines()][:count]

    arc = [(f"arc-{i}", r["prompt"], r["gold"]) for i, r in enumerate(read("pilot.jsonl"))]
    math = [
        (f"gsm-{i}", r["question"] + "\nAnswer:", None) for i, r in enumerate(read("gsm8k_test.jsonl"))
    ]
    return arc + math


def statistics(current, previous, first, earlier):
    cur, prev, start = current.float().flatten(), previous.float().flatten(), first.float().flatten()
    cn, pn, fn = cur.norm(), prev.norm(), start.norm()
    step = (cur - prev).norm()
    values = [step / pn, step / fn, cn / fn, (cur / cn - prev / pn).norm()]
    if earlier is not None:
        anchor = earlier.float().flatten()
        values.append((cur - anchor).norm() / anchor.norm())
    return torch.stack(values).tolist()


def encode_row(encode, prompt):
    ids = encode(prompt)
    letters = []
    for c in "ABCD":
        extended = encode(prompt + " " + c)
        if extended[:-1] != ids:
            break
        letters.append(extended[-1])
    return ids, letters if len(set(letters)) == 4 else []


def output_scores(logits, letters):
    top = logits.argmax(-1)
    probs = logits.float().log_softmax(-1)
    return [
        {
            "top": int(top[j]),
            "top_p": float(probs[j, top[j]].exp()),
            "letters_logp": probs[j, chars].tolist(),
        }
        for j, chars in enumerate(letters)
    ]


class GateWeights:
    """Only the Q, K, V and MLP message-mixing gates in the 12 repeated layers."""

    def __init__(self, model, name):
        sibling = next(m for m in INK if m != name)
        files = [next(path_of(m).glob("model-*.safetensors")) for m in (name, sibling)]
        self.values = []
        with safe_open(files[0], framework="pt") as own, safe_open(files[1], framework="pt") as other:
            for i in model.recurrent_kv_layers:
                for src, dst in (("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "mlp")):
                    module = getattr(model.tm.layers[i], dst + "_message_gate")
                    for raw, attr in (
                        ("down_weight", "down_proj"),
                        ("gain_weight", "message_gate_proj"),
                        ("forget_weight", "forget_gate_proj"),
                    ):
                        key = f"model.llm.layers.{i}.controllers.{src}.{raw}"
                        param = getattr(module, attr).weight
                        own_weight = own.get_tensor(key).to(param)
                        donor = other.get_tensor(key).to(param)
                        assert torch.equal(own_weight, param) and param.shape == donor.shape, key
                        self.values.append((param, own_weight, donor))
        assert len(self.values) == 144

    @contextmanager
    def swap(self):
        try:
            for param, _, donor in self.values:
                param.copy_(donor)
            yield
        finally:
            for param, own, _ in self.values:
                param.copy_(own)


@torch.inference_mode()
def measure(name):
    engine = Engine(name)
    model = engine.model
    is_ink = name in INK
    is_ouro = name.startswith("ouro")
    encode = lambda p: engine.backend.encode(p, add_special_tokens=False).ids
    gates = GateWeights(model, name) if is_ink else None
    arms = (
        ["native", "input90", "input50", "message50", "sibling_gates"]
        if is_ink
        else (
            ["native", "text10", "scrambled10", "text100", "scrambled100"]
            if is_ouro
            else ["native", "input90", "input50"]
        )
    )
    items = questions(16)
    result = []
    for offset in range(0, len(items), 4):
        group = items[offset : offset + 4]
        ids, letters = zip(*(encode_row(encode, p) for _, p, _ in group), strict=True)
        if is_ink:
            tokens, n, initial, boundary = engine._ink_setup(ids)
            slices = [slice(i * n, i * n + len(seq)) for i, seq in enumerate(ids)]
            ends = torch.tensor([s.stop - 1 for s in slices], device="cuda")
            meta1 = SimpleNamespace(positions=range(tokens.numel()), graph_variant="first")
            meta = SimpleNamespace(positions=meta1.positions, graph_variant="later")
            cache = None
            variable = slice(boundary, -1)
            fixed = slice(None, boundary)
        else:
            cache, meta, initial, width, offsets, lens = engine._rlt_setup(
                ids, range(100 + offset, 104 + offset)
            )
            meta1 = meta
            slices = [slice(start, start + size) for start, size in zip(offsets, lens, strict=True)]
            ends = torch.tensor([s.stop - 1 for s in slices], device="cuda")
            variable = slice(0, width)
            fixed = slice(width, None)
        first, _ = model.recurrent_prepared(initial, meta1, cache, compute_gate=False)
        if is_ouro:
            original = torch.nn.functional.normalize(initial.float(), dim=-1)
            perm = torch.randperm(original.size(-1), generator=torch.Generator().manual_seed(831)).to(
                "cuda"
            )
        for arm in arms:
            state = first
            rows = [
                {
                    "id": key,
                    "arm": arm,
                    "gold": gold,
                    "ids": seq,
                    "letter_ids": chars,
                    "movement": {},
                    "readout": {},
                }
                for (key, _, gold), seq, chars in zip(group, ids, letters, strict=True)
            ]
            ctx = nullcontext()
            if arm == "sibling_gates":
                ctx = gates.swap()
            elif arm == "message50":
                ctx = model.tm.message_input.register_forward_hook(lambda m, args, output: output * 0.5)
            with ctx:
                anchor = None
                for depth in range(2, 33):
                    recurrent_input = state
                    if arm.startswith("input"):
                        recurrent_input = state.clone()
                        recurrent_input[:, fixed] = first[:, fixed] * (0.9 if arm == "input90" else 0.5)
                    elif is_ouro and arm != "native":
                        weight = 0.1 if arm.endswith("10") else 1.0
                        source = original if arm.startswith("text") else original[:, perm]
                        prev = state.float()
                        magnitude = prev.norm(dim=-1, keepdim=True)
                        mixed = prev + weight * magnitude * source
                        recurrent_input = (torch.nn.functional.normalize(mixed, dim=-1) * magnitude).to(
                            state
                        )
                    new, _ = model.recurrent_prepared(recurrent_input, meta, cache, compute_gate=False)
                    if arm.startswith("input"):
                        new[:, fixed] = first[
                            :, fixed
                        ]  # coda and subsequent steps see the original stored input
                    for j, s in enumerate(slices):
                        rows[j]["movement"][depth] = statistics(
                            new[s, variable],
                            state[s, variable],
                            first[s, variable],
                            anchor[s, variable] if depth == 32 else None,
                        )
                    if depth == 24:
                        anchor = new
                    if depth in (3, 4, 5, 8, 28, 29, 30, 31, 32):
                        z = (
                            engine._ink_exit(new, meta, ends)
                            if is_ink
                            else engine._rlt_exit(new, meta, cache, ends)
                        )
                        for row, score in zip(rows, output_scores(z, letters), strict=True):
                            row["readout"][depth] = score
                    state = new
            result.extend(rows)
        if offset == 0 and is_ink:
            err = engine.verify_ink(ids, NATIVE[name])
            assert err < 1e-4, err
        print(name, offset + len(group), flush=True)
    OUT.mkdir(exist_ok=True)
    dest = OUT / f"{name}.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=NATIVE)
    measure(parser.parse_args().model)
