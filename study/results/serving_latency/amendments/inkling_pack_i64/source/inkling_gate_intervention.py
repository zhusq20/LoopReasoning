"""Intervene on Inkling's message gates at chosen rounds and measure the loop cycle.

Each core layer mixes the previous round's message into the current round as
    hidden * (1 - tanh(forget_proj(g))) + message * tanh(message_proj(g)).
A forward hook on message_proj (and optionally forget_proj) rewrites its output:

  copy   use the pre-tanh value this same hook produced one round earlier
         (same layer, message kind, position and dimension): the gate does not close.
  scale  multiply the gate value tanh(.) by the released fixed model's own closing
         ratio for that layer and message kind (late rounds = 1 mod 3 over the others).

Everything else is computed normally. The trajectory without intervention is
recomputed with the same hooks installed and must equal the archived one.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from inkling_jacobian import InklingModel
from inkling_phase_probe import DEST as PROBE, KINDS, GateRecorder, apply, check_groups, heldout, load, resolve
from inkling_schedule_training import windows
from loop_roles_engine import ROOT
from real_loop_paths import encode_row, questions

DEST = PROBE / "gate_intervention"
RULES = {
    "none": None,
    "open1": dict(op="copy", when=lambda k: k >= 4 and k % 3 == 1, gates=(1,)),
    "open1both": dict(op="copy", when=lambda k: k >= 4 and k % 3 == 1, gates=(0, 1)),
    "open0": dict(op="copy", when=lambda k: k >= 3 and k % 3 == 0, gates=(1,)),
    "open4": dict(op="copy", when=lambda k: k == 4, gates=(1,)),
    "close5": dict(op="scale", when=lambda k: k == 5, gates=(1,)),
    "close7": dict(op="scale", when=lambda k: k == 7, gates=(1,)),
    "close1": dict(op="scale", when=lambda k: k >= 4 and k % 3 == 1, gates=(1,)),
    # Also hold the forget gate and/or the expert choice at the previous round's value.
    "open1route": dict(op="copy", when=lambda k: k >= 4 and k % 3 == 1, gates=(1,), routes=True),
    "open1all3": dict(op="copy", when=lambda k: k >= 4 and k % 3 == 1, gates=(0, 1), routes=True),
    # From round 4 on, every round: the held part stays at its round-3 value.
    "hold_msg": dict(op="copy", when=lambda k: k >= 4, gates=(1,)),
    "hold_gates": dict(op="copy", when=lambda k: k >= 4, gates=(0, 1)),
    "hold_route": dict(op="copy", when=lambda k: k >= 4, gates=(), routes=True),
    "hold_all": dict(op="copy", when=lambda k: k >= 4, gates=(0, 1), routes=True),
}
# Hold the message gate from round 4 on in some core layers only (model layer = core index + 6).
for _li in range(12):
    RULES[f"hold_msg_L{_li + 6}"] = dict(op="copy", when=lambda k: k >= 4, gates=(1,), layers={_li})
RULES["hold_msg_L11_17"] = dict(op="copy", when=lambda k: k >= 4, gates=(1,), layers={5, 11})
RULES["hold_msg_not11_17"] = dict(op="copy", when=lambda k: k >= 4, gates=(1,), layers=set(range(12)) - {5, 11})
RULES["hold_msg_not12"] = dict(op="copy", when=lambda k: k >= 4, gates=(1,), layers=set(range(12)) - {6})
RULES["hold_msg_L12_14"] = dict(op="copy", when=lambda k: k >= 4, gates=(1,), layers={6, 7, 8})
RULES["hold_msg_L12_mlp"] = dict(op="copy", when=lambda k: k >= 4, gates=(1,), layers={6}, kinds={3})
RULES["hold_msg_L12_attn"] = dict(op="copy", when=lambda k: k >= 4, gates=(1,), layers={6}, kinds={0, 1, 2})


def closing_ratio():
    """Released fixed model: mean message gate on late rounds = 1 mod 3 over the other late rounds."""
    g = np.load(PROBE / "inkling-2-mini" / "states_released.npz")["gates"][..., 1, 0]  # [Q, rounds, layers, kinds]
    rounds = np.arange(34, 64)
    closed = np.nanmean(g[:, rounds[rounds % 3 == 1] - 1], axis=(0, 1))
    other = np.nanmean(g[:, rounds[rounds % 3 != 1] - 1], axis=(0, 1))
    return np.clip(closed / other, 0.0, 1.0)


class GateControl:
    def __init__(self, layers, ratio):
        self.rule, self.ratio = None, ratio
        self.calls, self.prev, self.handles = {}, {}, []
        for li, layer in enumerate(layers):
            for ki, kind in enumerate(KINDS):
                gate = getattr(layer, f"{kind}_message_gate")
                for gi, proj in enumerate((gate.forget_gate_proj, gate.message_gate_proj)):
                    self.handles.append(proj.register_forward_hook(self._hook(li, ki, gi)))
            self.handles.append(layer.mlp.gate.register_forward_hook(self._route_hook(li)))

    def _route_hook(self, li):
        """Keep the previous round's eight experts per position; weights still come from this round's scores."""
        key = ("route", li)

        def hook(module, args, out):
            n = self.calls.get(key, 0)
            self.calls[key] = n + 1
            k = n + 1  # the router also runs in round 1
            logits, _, indices = out
            rule, new = self.rule, None
            if rule is not None and rule.get("routes") and rule["when"](k):
                idx = self.prev[key]
                w = module.score_fn(logits).gather(1, idx)
                w = w / (w.sum(-1, keepdim=True) + 1e-20)
                new = (logits, w * module.routed_scaling_factor, idx)
            self.prev[key] = (indices if new is None else new[2]).detach()
            return new

        return hook

    def reset(self):
        self.calls, self.prev = {}, {}

    def _hook(self, li, ki, gi):
        key = (li, ki, gi)

        def hook(module, args, out):
            n = self.calls.get(key, 0)
            self.calls[key] = n + 1
            k = n + 2  # round 1 reads no message, so the first gate call is round 2
            rule, new = self.rule, None
            if (
                rule is not None
                and gi in rule["gates"]
                and rule["when"](k)
                and (rule.get("layers") is None or li in rule["layers"])
                and (rule.get("kinds") is None or ki in rule["kinds"])
            ):
                if rule["op"] == "copy":
                    new = self.prev[key]
                else:
                    r = float(self.ratio[li, ki])
                    new = torch.atanh((r * torch.tanh(out.float())).clamp(-0.999999, 0.999999)).to(out.dtype)
            self.prev[key] = (out if new is None else new).detach()
            return new

        return hook


def install(engine, ratio):
    m = engine.model
    start, end = m.config.core_start, m.config.core_end
    ctrl = GateControl(m.tm.layers[start:end], ratio)
    original = m.prefill

    def prefill(ids):
        ctrl.reset()
        return original(ids)

    m.prefill = prefill
    return ctrl


@torch.no_grad()
def trajectory(engine, ctrl, gates, item, prompt, rule):
    index = int(item.split("-")[1])
    seed = 100 + index + 16 * item.startswith("gsm")
    ctrl.rule = RULES[rule]
    rec = []
    gates.pop()
    with engine.routes(record=rec):
        _, h, step, _ = engine.setup(prompt, seed)
    routes, gate_rows, states = [torch.stack(rec)], [gates.pop()], [h]
    for _ in range(1, 64):
        rec = []
        with engine.routes(record=rec):
            states.append(step(states[-1]))
        routes.append(torch.stack(rec))
        gate_rows.append(gates.pop())
    ctrl.rule = None
    S = torch.stack([s.double().flatten() for s in states])
    idx = torch.stack(routes)
    R, L, N, K = idx.shape
    hot = torch.zeros(R, L, N, engine.gates[0].weight.shape[0], device=idx.device).scatter_(-1, idx, 1.0)
    flat = hot.view(R, -1)
    return S, {
        "route_overlap": ((flat @ flat.T) / (L * N * K)).float().cpu().numpy(),
        "gates": torch.stack(gate_rows).numpy(),
    }


def run_states(args):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    engine = InklingModel("inkling-2-mini", validation_dir=DEST / "validation")
    items = questions(16)
    ids = engine.tokenizer.encode(items[0][1], add_special_tokens=False).ids
    engine.prepare(torch.tensor([ids], device="cuda"))
    params = dict(engine.model.tm.named_parameters())
    names = sorted(load(args.cache, "inkling-2-mini", "mixed_117"))
    check_groups(names)
    original = {k: params[k].detach().clone().cpu() for k in names}
    ctrl = install(engine, closing_ratio())
    start, end = engine.model.config.core_start, engine.model.config.core_end
    gates = GateRecorder(engine.model.tm.layers[start:end])
    apply(params, resolve(args.weights, original, args.cache, "inkling-2-mini"))
    rules = [r for r in args.rules if not (DEST / f"states_{args.weights}__{r}.npz").exists()]
    if not rules:
        return
    archived = np.load(PROBE / "inkling-2-mini" / f"states_{args.weights}.npz")
    rows = {r: [] for r in rules}
    for qi, (item, prompt, _) in enumerate(items):
        base, extra = trajectory(engine, ctrl, gates, item, prompt, "none")
        D0 = torch.stack([(base - base[i]).norm(dim=1) for i in range(64)]).cpu().numpy()
        # Hooks with no rule must leave the archived trajectory unchanged.
        np.testing.assert_allclose(D0, archived["distance"][qi], rtol=1e-12, atol=1e-9)
        for rule in rules:
            if rule == "none":
                S, x = base, extra
            else:
                S, x = trajectory(engine, ctrl, gates, item, prompt, rule)
            D = torch.stack([(S - S[i]).norm(dim=1) for i in range(64)])
            C = torch.stack([(S[i] - base).norm(dim=1) for i in range(64)])  # C[i, j] = |perturbed_i - baseline_j|
            rows[rule].append(
                {
                    "distance": D.cpu().numpy(),
                    "cross_to_baseline": C.cpu().numpy(),
                    "state_norm": S.norm(dim=1).cpu().numpy(),
                    **x,
                }
            )
            del S
        print(args.weights, "states", item, flush=True)
    DEST.mkdir(parents=True, exist_ok=True)
    for rule, qs in rows.items():
        dst = DEST / f"states_{args.weights}__{rule}.npz"
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, items=np.array([i for i, _, _ in items]), **{f: np.stack([q[f] for q in qs]) for f in qs[0]}
        )
        tmp.replace(dst)
        print(args.weights, "states", rule, "saved", flush=True)


@torch.no_grad()
def answers(model, tokenizer, rounds=63):
    """Four-option probabilities after every round; same items as inkling_phase_probe.answers."""
    examples = []
    for item, prompt, gold in questions(96)[32:96]:
        ids, letters = encode_row(lambda s: tokenizer.encode(s, add_special_tokens=False).ids, prompt)
        examples.append((item, ids, letters, gold))
    probs = np.zeros((len(examples), rounds, 4))
    for start in range(0, len(examples), 4):
        group = examples[start : start + 4]
        length = max(len(g[1]) for g in group)
        batch = torch.tensor([g[1] + [0] * (length - len(g[1])) for g in group], device="cuda")
        ends = torch.tensor([i * length + len(g[1]) - 1 for i, g in enumerate(group)], device="cuda")
        letters = torch.tensor([g[2] for g in group], device="cuda")
        state = model.prefill(batch)
        for k in range(1, rounds + 1):
            meta = SimpleNamespace(positions=range(batch.numel()), graph_variant="first" if k == 1 else "later")
            state, _ = model.recurrent_prepared(state, meta, None)
            head = model.coda_hidden_prepared(state, meta, None)
            logits = model.lm.logit_softcap(model.lm.lm_head(head[ends]).float())
            probs[start : start + len(group), k - 1] = logits.gather(1, letters).softmax(-1).cpu().numpy()
    return [e[0] for e in examples], np.array([e[3] for e in examples]), probs


def run_outputs(args):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    engine = InklingModel("inkling-2-mini")
    model, tokenizer = engine.model, engine.tokenizer
    params = dict(model.tm.named_parameters())
    names = sorted(load(args.cache, "inkling-2-mini", "mixed_117"))
    original = {k: params[k].detach().clone().cpu() for k in names}
    apply(params, resolve(args.weights, original, args.cache, "inkling-2-mini"))
    start, end = model.config.core_start, model.config.core_end
    ctrl = GateControl(model.tm.layers[start:end], closing_ratio())
    original_prefill = model.prefill

    def prefill(ids):
        ctrl.reset()
        return original_prefill(ids)

    model.prefill = prefill
    blocks, _ = windows(tokenizer, ROOT / "data/gsm8k_test.jsonl", 8670, 32)
    archived = np.load(PROBE / "inkling-2-mini" / f"outputs_{args.weights}.npz")
    for rule in args.rules:
        dst = DEST / f"outputs_{args.weights}__{rule}.npz"
        if dst.exists():
            continue
        ctrl.rule = RULES[rule]
        loss = heldout(model, blocks, 12)
        items, gold, probs = answers(model, tokenizer)
        ctrl.rule = None
        if rule == "none":
            np.testing.assert_allclose(loss, archived["heldout_loss"], rtol=1e-6)
            np.testing.assert_allclose(probs, archived["option_probs"], rtol=1e-5, atol=1e-6)
        DEST.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, heldout_loss=loss, items=np.array(items), gold=gold, option_probs=probs)
        tmp.replace(dst)
        print(args.weights, "outputs", rule, loss.mean(1).round(3).tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("states", "outputs"))
    parser.add_argument("weights")
    parser.add_argument("rules", nargs="+", choices=list(RULES))
    parser.add_argument("--cache", type=Path, default=Path("/tmp/inkling_schedule_weights"))
    args = parser.parse_args()
    (run_states if args.mode == "states" else run_outputs)(args)
