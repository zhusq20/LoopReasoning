"""Record what each loop round does in fixed- and variable-loop Inkling.

Two modes, run in separate processes because the state mode converts the core to FP32
and drops the output layer.

states   32 held-out prompts (16 ARC, 16 GSM8K) stop at "Answer:"; the text stays fixed
         and the core runs 64 rounds. For every pair of rounds we save the distance
         between full message states (FP64), the share of expert choices the two rounds
         have in common (all positions, and the last position only), and per round the
         mean opening of the forget and message gates in every core layer.
outputs  BF16 model with its output layer. (a) Loss of the next original token on 32
         GSM8K test windows (64 predictions each) after rounds 1-12. (b) 64 ARC questions,
         four-option probabilities after every round 1-63.

Conditions are weight overrides of the 177 trainable FP32 tensors:
  released                      the released weights
  <stem>                        /tmp/inkling_schedule_weights/<model>/<stem>.pt
  released+<stem>:<group>       released, with one parameter group taken from <stem>
  <stem>-<group>                <stem>, with one parameter group restored to released
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from inkling_jacobian import InklingModel
from inkling_schedule_training import OUT, scores, windows
from loop_roles_engine import ROOT
from real_loop_paths import encode_row, questions

DEST = OUT / "phase_probe"
GROUPS = {
    "gate": lambda n: "message_gate" in n or n.startswith("message_input"),
    "router": lambda n: n.endswith("mlp.gate.weight"),
    "inputconv": lambda n: any(
        s in n for s in ("attention_input.query", "mlp_input.query", "convolution", "sconv")
    ),
}
KINDS = ("q", "k", "v", "mlp")


def load(cache, model, stem):
    return torch.load(cache / model / f"{stem}.pt", map_location="cpu", weights_only=True)


def resolve(label, original, cache, model):
    if label == "released":
        return original
    if "+" in label:
        _, rest = label.split("+")
        stem, group = rest.split(":")
        w = load(cache, model, stem)
        return {k: (w[k] if GROUPS[group](k) else v) for k, v in original.items()}
    if "-" in label:
        stem, group = label.split("-")
        w = load(cache, model, stem)
        return {k: (v if GROUPS[group](k) else w[k]) for k, v in original.items()}
    return load(cache, model, label)


def check_groups(names):
    for n in names:
        hits = [g for g, f in GROUPS.items() if f(n)]
        assert len(hits) == 1, (n, hits)


def apply(params, weights):
    with torch.no_grad():
        for k, v in weights.items():
            assert params[k].shape == v.shape and params[k].dtype == v.dtype == torch.float32, k
            params[k].copy_(v)


class GateRecorder:
    """Mean tanh opening of each message gate's forget and message branch."""

    def __init__(self, layers):
        self.handles, self.buf = [], []
        for li, layer in enumerate(layers):
            for ki, kind in enumerate(KINDS):
                gate = getattr(layer, f"{kind}_message_gate")
                for gi, proj in enumerate((gate.forget_gate_proj, gate.message_gate_proj)):
                    self.handles.append(proj.register_forward_hook(self._hook(li, ki, gi)))
        self.shape = (len(layers), len(KINDS), 2, 3)

    def _hook(self, li, ki, gi):
        def hook(module, args, out):
            t = torch.tanh(out.float()).reshape(-1, out.shape[-1])
            self.buf.append((li, ki, gi, torch.stack([t.mean(), t[-1].mean(), t.abs().mean()])))

        return hook

    def pop(self):
        """[layers, kinds, (forget, message), (mean, last position mean, mean |.|)]"""
        out = torch.full(self.shape, float("nan"))
        values = torch.stack([v for *_, v in self.buf]).cpu() if self.buf else None
        for j, (li, ki, gi, _) in enumerate(self.buf):
            out[li, ki, gi] = values[j]
        self.buf = []
        return out

    def close(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def trajectory(engine, gates, item, prompt, rounds):
    index = int(item.split("-")[1])
    seed = 100 + index + 16 * item.startswith("gsm")
    rec = []
    gates.pop()
    with engine.routes(record=rec):
        _, h, step, _ = engine.setup(prompt, seed)
    routes, gate_rows, states = [torch.stack(rec)], [gates.pop()], [h]
    for _ in range(1, rounds):
        rec = []
        with engine.routes(record=rec):
            states.append(step(states[-1]))
        routes.append(torch.stack(rec))
        gate_rows.append(gates.pop())
    S = torch.stack([s.double().flatten() for s in states])
    D = torch.stack([(S - S[i]).norm(dim=1) for i in range(len(S))])
    norms = S.norm(dim=1)
    del S
    idx = torch.stack(routes)  # [rounds, layers, positions, k]
    R, L, N, K = idx.shape
    experts = engine.gates[0].weight.shape[0]
    hot = torch.zeros(R, L, N, experts, device=idx.device).scatter_(-1, idx, 1.0)
    flat = hot.view(R, -1)
    overlap_all = (flat @ flat.T) / (L * N * K)
    last = hot[:, :, -1].reshape(R, -1)
    overlap_last = (last @ last.T) / (L * K)
    return {
        "distance": D.cpu().numpy(),
        "state_norm": norms.cpu().numpy(),
        "route_overlap": overlap_all.float().cpu().numpy(),
        "route_overlap_last": overlap_last.float().cpu().numpy(),
        "gates": torch.stack(gate_rows).numpy(),
    }


def run_states(args):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    folder = DEST / args.model
    engine = InklingModel(args.model, validation_dir=folder / "validation" / "states")
    items = questions(16)
    ids = engine.tokenizer.encode(items[0][1], add_special_tokens=False).ids
    engine.prepare(torch.tensor([ids], device="cuda"))
    params = dict(engine.model.tm.named_parameters())
    names = sorted(load(args.cache, "inkling-2-mini", "mixed_117"))
    check_groups(names)
    original = {k: params[k].detach().clone().cpu() for k in names}
    start, end = engine.model.config.core_start, engine.model.config.core_end
    gates = GateRecorder(engine.model.tm.layers[start:end])
    baseline = json.loads((OUT / args.model / "trajectory_baseline.json").read_text())["questions"]
    for label in args.labels:
        dst = folder / f"states_{label}.npz"
        if dst.exists():
            continue
        apply(params, resolve(label, original, args.cache, args.model))
        rows = {}
        for item, prompt, _ in items:
            rows[item] = trajectory(engine, gates, item, prompt, args.rounds)
        if label == "released":
            # Agreement with the archived FP32 trajectories (step lengths and distance to round 64).
            worst = 0.0
            for item, r in rows.items():
                D = r["distance"]
                ref = baseline[item]
                for k in range(1, args.rounds):
                    worst = max(worst, abs(D[k, k - 1] - ref[k][2]) / ref[k][2])
                    rel = D[k, -1] / D[0, -1]
                    worst = max(worst, abs(rel - ref[k][1]) / max(ref[k][1], 1e-3))
            (folder / "validation").mkdir(parents=True, exist_ok=True)
            (folder / "validation" / "states_vs_archive.json").write_text(
                json.dumps({"max_relative_difference": worst}) + "\n"
            )
            print(args.model, "archive check", worst, flush=True)
        keys = list(rows)
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            items=np.array(keys),
            **{f: np.stack([rows[i][f] for i in keys]) for f in rows[keys[0]]},
        )
        tmp.replace(dst)
        print(args.model, "states", label, flush=True)
    apply(params, original)
    gates.close()


@torch.no_grad()
def heldout(model, blocks, rounds):
    by_depth = {d: [] for d in range(1, rounds + 1)}
    for batch in blocks.split(2):
        for d, logits in scores(model, batch[:, :-1], by_depth):
            loss = F.cross_entropy(logits.transpose(1, 2), batch[:, 1:], reduction="none")
            by_depth[d].extend(loss.mean(1).tolist())
    return np.array([by_depth[d] for d in range(1, rounds + 1)])  # [rounds, windows]


@torch.no_grad()
def answers(model, tokenizer, rounds):
    examples = []
    for item, prompt, gold in questions(96)[32:96]:
        ids, letters = encode_row(lambda s: tokenizer.encode(s, add_special_tokens=False).ids, prompt)
        assert item.startswith("arc") and len(letters) == 4
        examples.append((item, ids, letters, gold))
    probs = np.zeros((len(examples), rounds, 4))
    check = None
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
            if start == 0 and k == 3:
                model.tm.config.loop_num_passes = 3
                ref = model.lm(input_ids=batch, use_cache=False).logits.flatten(0, 1)[ends].float()
                full = model.lm.logit_softcap(model.lm.lm_head(head.view(len(group), length, -1)).float())
                actual = full.flatten(0, 1)[ends]
                torch.testing.assert_close(actual, ref, rtol=0, atol=0)
                check = float((actual - ref).abs().max())
            logits = model.lm.logit_softcap(model.lm.lm_head(head[ends]).float())
            probs[start : start + len(group), k - 1] = logits.gather(1, letters).softmax(-1).cpu().numpy()
    return [e[0] for e in examples], np.array([e[3] for e in examples]), probs, check


def run_outputs(args):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    folder = DEST / args.model
    engine = InklingModel(args.model)
    model, tokenizer = engine.model, engine.tokenizer
    params = dict(model.tm.named_parameters())
    names = sorted(load(args.cache, "inkling-2-mini", "mixed_117"))
    check_groups(names)
    original = {k: params[k].detach().clone().cpu() for k in names}
    blocks, _ = windows(tokenizer, ROOT / "data/gsm8k_test.jsonl", 8670, 32)
    for label in args.labels:
        dst = folder / f"outputs_{label}.npz"
        if dst.exists():
            continue
        apply(params, resolve(label, original, args.cache, args.model))
        loss = heldout(model, blocks, args.loss_rounds)
        items, gold, probs, check = answers(model, tokenizer, args.answer_rounds)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, heldout_loss=loss, items=np.array(items), gold=gold, option_probs=probs,
            native_round3_max_logit_difference=np.array(check),
        )
        tmp.replace(dst)
        print(args.model, "outputs", label, loss.mean(1).round(3).tolist(), flush=True)
    apply(params, original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("states", "outputs"))
    parser.add_argument("labels", nargs="+")
    parser.add_argument("--model", default="inkling-2-mini", choices=("inkling-2-mini", "tml-d24-varloop-research"))
    parser.add_argument("--rounds", type=int, default=64)
    parser.add_argument("--loss-rounds", type=int, default=12)
    parser.add_argument("--answer-rounds", type=int, default=63)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/inkling_schedule_weights"))
    args = parser.parse_args()
    (run_states if args.mode == "states" else run_outputs)(args)
