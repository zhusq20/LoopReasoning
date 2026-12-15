"""Differentiate Inkling's full message bank, with dynamic and controlled expert routing."""

import json
from contextlib import contextmanager
from types import MethodType, SimpleNamespace

import torch
from tokenizers import Tokenizer

from inkling_batch import PackedPrompt
from loop_roles_engine import path_of
from paper_depths import BASE
from verify_loop_jacobian import ROOT


def expert_forward(module, x, indices, weights):
    # Arrange each expert's chosen tokens into its own small matrix; padded rows
    # are discarded. The order of the eight choices is preserved in the sum.
    n, k = indices.shape
    flat = indices.flatten()
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=module.num_experts)
    size = counts.max().item()
    starts = counts.cumsum(0) - counts
    dest = flat[order] * size + torch.arange(n * k, device=x.device) - starts[flat[order]]
    packed = x.new_zeros(module.num_experts * size, x.shape[-1]).index_copy(0, dest, x[order // k])
    gate_up = torch.bmm(
        packed.view(module.num_experts, size, -1), module.gate_up_proj.transpose(1, 2)
    )
    y = torch.bmm(module._apply_gate(gate_up), module.down_proj.transpose(1, 2))
    sorted_y = y.flatten(0, 1)[dest]
    y = torch.empty_like(sorted_y).index_copy(0, order, sorted_y).view(n, k, -1)
    return (y * weights.unsqueeze(-1)).sum(1)


class InklingModel:
    def __init__(self, name, validation_dir=None):
        self.name = name
        self.path = path_of(name)
        self.model = PackedPrompt(self.path).eval().requires_grad_(False)
        if name == BASE:
            record = json.loads((ROOT / "results/review2/inkling_base/checkpoints.json").read_text())["base"]
            import hashlib
            assert hashlib.sha256((self.path / "config.json").read_bytes()).hexdigest() == record["files_sha256"]["config.json"]
            self.revision = record["revision"]
        else:
            self.revision = (
                (
                    (self.path / "REVISION")
                    if (self.path / "REVISION").exists()
                    else self.path / ".cache/huggingface/download/config.json.metadata"
                )
                .read_text()
                .splitlines()[0]
            )
        self.tokenizer = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        self.prepared = False
        self.validation = {}
        self.validation_dir = validation_dir

    def prepare(self, tokens):
        m = self.model
        n = tokens.numel()
        meta = SimpleNamespace(positions=range(n), graph_variant="later")
        k = 5 if m.config.is_varloop else 3
        m.tm.config.loop_num_passes = k
        h = m.prefill(tokens)
        for i in range(k):
            h, _ = m.recurrent_prepared(
                h,
                SimpleNamespace(positions=range(n), graph_variant="first" if i == 0 else "later"),
                None,
            )
        y = m.lm.logit_softcap(m.lm.lm_head(m.coda_hidden_prepared(h, meta, None)[None]).float())[0]
        official = m.lm(input_ids=tokens, use_cache=False).logits[0].float()
        self.validation["native_logits_max_abs"] = float((y - official).abs().max())
        if self.validation["native_logits_max_abs"] > 1e-4:
            raise ValueError(self.validation)
        start, end = m.config.core_start, m.config.core_end
        self.validation["bf16_official_input_ids"] = tokens[0].tolist()
        output = self.validation_dir or ROOT / "results/loop_jacobian/families/validation"
        output.mkdir(exist_ok=True, parents=True)
        (output / f"{self.name}.json").write_text(json.dumps(self.validation, indent=2) + "\n")
        m.lm = None
        m.tm.layers = m.tm.layers[:end]
        m.tm.float()
        if self.name == BASE:
            # Torch 2.8 grouped_mm only supports BF16 on this GPU.
            for layer in m.tm.layers:
                if hasattr(layer.mlp, "experts"):
                    layer.mlp.experts.config._experts_implementation = "eager"
        self.experts = [layer.mlp.experts for layer in m.tm.layers[start:end]]
        self.gates = [layer.mlp.gate for layer in m.tm.layers[start:end]]
        self.original = [e.forward for e in self.experts]
        self.fast = [MethodType(expert_forward, e) for e in self.experts]
        self.prepared = True

    def setup(self, prompt, seed):
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        tokens = torch.tensor([ids], device="cuda")
        if not self.prepared:
            self.prepare(tokens)
        m = self.model
        n = len(ids)
        boundary = m.prelude_blocks * m.config.width
        # Keep the reference expert implementation for the first calibration prompt.
        initial_experts = self.original if seed == 100 else self.fast
        for e, f in zip(self.experts, initial_experts, strict=True):
            e.forward = f
        pre = m.prefill(tokens)
        h, _ = m.recurrent_prepared(
            pre, SimpleNamespace(positions=range(n), graph_variant="first"), None
        )
        fixed = h[:, :boundary]
        flag = h[:, -1:]
        meta = SimpleNamespace(positions=range(n), graph_variant="later")

        def run(bank):
            out, _ = m.recurrent_prepared(torch.cat([fixed, bank, flag], dim=-1), meta, None)
            return out[:, boundary:-1].contiguous()

        def native(bank):
            for e, f in zip(self.experts, self.original, strict=True):
                e.forward = f
            try:
                return run(bank)
            finally:
                for e, f in zip(self.experts, self.fast, strict=True):
                    e.forward = f

        for e, f in zip(self.experts, self.fast, strict=True):
            e.forward = f
        return ids, h[:, boundary:-1].contiguous(), run, native

    @contextmanager
    def routes(self, record=None, freeze=None):
        hooks = []
        for i, gate in enumerate(self.gates):

            def hook(module, args, out, i=i):
                logits, _, indices = out
                if record is not None:
                    record.append(indices.detach().clone())
                if freeze is not None:
                    indices = freeze[i]
                    weights = module.score_fn(logits).gather(1, indices)
                    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
                    return logits, weights * module.routed_scaling_factor, indices

            hooks.append(gate.register_forward_hook(hook))
        try:
            yield
        finally:
            for handle in hooks:
                handle.remove()

    def route_checks(self, step, h, nxt, actual):
        from check_jacobian_families import compare, integrate, length, ratio

        d = nxt - h
        left, right = [], []
        with self.routes(record=left):
            y0 = step(h)
        with self.routes(record=right):
            y1 = step(nxt)
        assert len(left) == len(right) == len(self.gates)
        a, b = torch.stack(left).sort(-1).values, torch.stack(right).sort(-1).values
        row = {
            "route_sets_changed": int((a != b).any(-1).sum()),
            "route_sets_total": a.shape[0] * a.shape[1],
        }
        for order in (4, 8):
            row[f"integral{order}"] = compare(integrate(step, h, d, order), actual)
        with self.routes(freeze=left):
            f0, f1 = step(h), step(nxt)
            smooth = f1 - f0
            jump = y1 - f1
            z = integrate(step, h, d, 8)
        row.update(
            frozen_left_identity=compare(f0, y0),
            frozen_integral8=compare(z, smooth),
            frozen_plus_switch=compare(z + jump, actual),
            switch_over_actual=ratio(length(jump), length(actual)),
        )
        return row
