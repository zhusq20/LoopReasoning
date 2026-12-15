"""Model-specific boundaries and physical-layer observers for the extended loop study."""

import contextlib
import hashlib
import json
import math
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer

from ifm_loop_vs_depth import MODELS as PRIMARY
from early_late_loop_data import rank
from loop_roles_engine import DEPTHS

IFM = {
    "ouro": PRIMARY["ouro"],
    "ouro-raw-injection": (
        "a218b790436c34985202a8ccb80c20ec42775982",
        "fb56d0f23f3a7e23fa282200e99dc2118cabb4bffa7dd8b8b4984d72ff5af43e",
    ),
    "middle": (
        "38a1464ce82cbb68e3d088fc2b87e5b2c5427482",
        "a2c92445a0c885c05094f78d9374109398c2237851e45bdce7d3bbfc38b99cc4",
    ),
    "middle-prelude-injection": (
        "dfaf77f443c9887cf5fae13bbbd88848df8d274e",
        "bc74536c6396c3d9839fb557b4ed90fe0445f4930f164da6739d902bdcf5f0f4",
    ),
    "huginn": (
        "e87780591bf62f453299f5056bb7f51884d84b84",
        "83814aa10cc6d5640725538077e53fffbf4beb970d3817fabb2b07346ed80e67",
    ),
}


def seed_for(key, alternate=False):
    return int(rank("alternate-initial" if alternate else "initial", key)[:8], 16)


class IFMFamily:
    def __init__(self, name, path):
        from xllm.modules.causal_attention import CausalSoftmaxAttention
        from xllm.paper_part1.native_inference import load_native_model

        self.m, self.tk, cfg = load_native_model(path)
        self.name = name
        self.R = self.m.loop_times
        self.ink = False
        self.bos = True
        self.eos = {self.tk.eos_id}
        self.middle = cfg.arch == "huginn"
        self.layers = list(self.m.layers)
        self.core = range(self.m.loop_start_layer, self.m.loop_end_layers)
        self.coda = range(self.m.loop_end_layers, self.m.num_layers)
        self.edge = range(self.m.loop_start_layer)
        self.injection = (
            self.m.input_injection
            if self.middle
            else self.m.loop_input_injection_module
        )
        for m in self.m.modules():
            if isinstance(m, CausalSoftmaxAttention):
                m.backend = None
        self.revision, digest = IFM[name]
        assert (
            json.loads((path / "artifact_manifest.json").read_text())["manifest_sha256"]
            == digest
        )
        self.meta = {
            "revision": self.revision,
            "manifest_sha256": digest,
            "precision": "BF16",
            "attention": "xLLM eager",
        }

    def encode(self, text):
        return self.tk.encode(text, True, False)

    def decode(self, ids):
        return self.tk.decode(ids, cut_at_eos=False)

    def begin(self, ids, key, alternate=False):
        tokens = torch.tensor([ids], device="cuda")
        h, _, _, self.ctx = self.m._begin_forward(
            tokens, False, None, None, None, False, True, None
        )
        self.fixed = self.m._run_layers(self.edge, h, self.ctx)
        if self.middle:
            self.fixed = self.m._recurrence_input(self.fixed)
            if self.m.huginn_state_init == "normal":
                # Same deterministic normal generator as xLLM, indexed by a fixed per-question phase.
                phase = (seed_for(key, alternate) / 2**32) * 2 * math.pi
                offset = torch.tensor(phase, device=h.device)
                return self.m._hashed_normal_state(
                    self.fixed, 0, offset, math.sqrt(2 / self.m.model_dim)
                )
            return self.m.initialize_recurrent_state(self.fixed)
        return self.fixed

    def step(self, h, k):
        if self.injection is not None:
            h = self.injection(h, self.fixed)
        return self.m._run_layers(self.core, h, self.ctx)

    def view(self, h):
        return h[0]

    def read(self, h, pos):
        v = self.m._run_layers(self.coda, h, self.ctx)
        return self.m.output(v[:, pos], None, None)[0]

    def entropy(self, enabled):
        from early_late_ifm import read_entropy

        return read_entropy(enabled)


def entropy_row(prob, window):
    # Inkling has a learned sink. Measure entropy conditional on attending to a real token.
    p = prob.float()
    mass = p.sum(-1, keepdim=True)
    p = p / mass.clamp_min(1e-30)
    counts = torch.arange(1, p.shape[-2] + 1, device=p.device)
    if window:
        counts = counts.clamp_max(window)
    entitled = (counts > 1) & (mass.squeeze(-1) > 0)
    ent = torch.special.entr(p).sum(-1) / counts.clamp_min(2).float().log()
    return torch.stack((ent[entitled.expand_as(ent)].mean(), ent[..., -1].mean()))


class PromptAttention:
    def __init__(self):
        self.ent = None

    def _write_prepared(self, layer, meta, k, v):
        self.k, self.v = k, v

    def _attend_prepared(self, layer, meta, q, window=None):
        q = q.transpose(0, 1)[None]
        k = self.k.transpose(0, 1)[None].repeat_interleave(
            q.shape[1] // self.k.shape[1], dim=1
        )
        v = self.v.transpose(0, 1)[None].repeat_interleave(
            q.shape[1] // self.v.shape[1], dim=1
        )
        n = q.shape[2]
        p = torch.arange(n, device=q.device)
        mask = p[:, None] >= p[None, :]
        if window:
            mask &= p[:, None] - p[None, :] < window
        scores = (q @ k.transpose(-1, -2)).float() / math.sqrt(q.shape[-1])
        prob = scores.masked_fill_(~mask, -torch.inf).softmax(-1)
        if getattr(self, "observer", None) is not None:
            self.observer(prob, window)
        if self.ent is not None:
            self.ent.append(entropy_row(prob, window))
        return (prob.to(v.dtype) @ v)[0].transpose(0, 1)


class ReleasedFamily:
    def __init__(self, name, path, *, initial_capacity=8192):
        self.name = name
        self.R = DEPTHS[name][0]
        self.ink = name.startswith(("inkling", "tml-"))
        self.seeded = name.startswith(("parcae", "huginn"))
        self.dory = name.startswith("dory")
        self.initial_capacity = initial_capacity
        self.tk = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.att = PromptAttention()
        cfg = json.loads((path / "config.json").read_text())
        if self.ink:
            from inkling_batch import PackedPrompt

            self.m = PackedPrompt(path)
            self.layers = list(self.m.tm.layers)
            self.start = self.m.prelude_blocks * self.m.config.width
            self.bos = False
        else:
            if name == "parcae-770m":
                from parcae_prefill import ParcaePrefill

                self.m = ParcaePrefill(path).eval()
            else:
                from vllm_rlt.models import AutoModelForCausalLM

                self.m = AutoModelForCausalLM.from_pretrained(
                    path, device="cuda", dtype=torch.bfloat16
                ).eval()
            self.bos = self.seeded
            if self.dory:
                self.layers = list(self.m.backbone.layers)
                self.width = self.m.config.d_model
            elif self.seeded:
                tr = (
                    self.m.m.transformer
                    if name.startswith("parcae")
                    else self.m.transformer
                )
                self.layers = [*tr.prelude, *tr.core_block, *tr.coda]
                self.width = self.m.config.n_embd
            else:
                self.layers = list(self.m.model.layers)
        val = cfg.get("eos_token_id", cfg.get("text_config", {}).get("eos_token_id"))
        gen = path / "generation_config.json"
        if gen.exists():
            val = json.loads(gen.read_text()).get("eos_token_id", val)
        if name.startswith("parcae"):
            val = 1
        self.eos = set(val if isinstance(val, list) else [val])
        if self.eos == {None}:
            from transformers import AutoTokenizer

            self.eos = {AutoTokenizer.from_pretrained(path).eos_token_id}
        assert None not in self.eos
        # Verify runtime inputs even when the checkpoint export lacks HF download metadata.
        self.meta = dict(
            config_sha256=hashlib.sha256(
                (path / "config.json").read_bytes()
            ).hexdigest(),
            tokenizer_sha256=hashlib.sha256(
                (path / "tokenizer.json").read_bytes()
            ).hexdigest(),
            precision="BF16",
            attention="eager full causal with configured window",
            eos=sorted(self.eos),
            bos=self.bos,
        )

    def encode(self, text):
        return ([self.m.config.bos_token_id] if self.bos else []) + self.tk.encode(
            text, add_special_tokens=False
        ).ids

    def decode(self, ids):
        return self.tk.decode(ids, skip_special_tokens=False)

    def begin(self, ids, key, alternate=False):
        v = torch.tensor(ids, device="cuda")
        self.ctx = SimpleNamespace(
            position_ids=torch.arange(len(ids), device="cuda"),
            start=0,
            positions=range(len(ids)),
            graph_variant="first",
        )
        if self.ink:
            return self.m.prefill(v[None])
        if not (self.dory or self.seeded):
            return self.m.prelude(v)
        if self.name == "parcae-770m" and len(ids) > self.m.m.freqs_cis.shape[1]:
            from parcae_lm.modules.utils import precompute_freqs_cis

            old = self.m.m.freqs_cis
            cfg = self.m.cfg
            extra = precompute_freqs_cis(
                old.shape[-2] * 2,
                len(ids),
                cfg.rope_settings.rope_base,
                cfg.rope_settings.rope_condense_ratio,
            ).to(old)
            self.m.m.freqs_cis = torch.cat([old, extra[:, old.shape[1] :]], dim=1)
        h = self.m.prelude_prepared(v, self.ctx, self.att)
        if self.seeded:
            if self.name.startswith("huginn"):
                std, scale = self.m.config.initializer_range, math.sqrt(self.width)
            else:
                std, scale = self.m.cfg.init.get_std("embedding"), self.m.m.emb_scale
            # Generate a fixed-capacity sequence so appending a correct or generated suffix preserves the initial prefix.
            cap = max(self.initial_capacity, len(ids))
            cache_key = (key, alternate, cap)
            if getattr(self, "seed_key", None) != cache_key:
                init = torch.empty(cap, self.width)
                torch.nn.init.trunc_normal_(
                    init,
                    std=std,
                    a=-3 * std,
                    b=3 * std,
                    generator=torch.Generator().manual_seed(seed_for(key, alternate)),
                )
                self.initial = (init * scale).to("cuda", torch.bfloat16)
                self.seed_key = cache_key
            h[:, : self.width] = self.initial[: len(ids)]
        return h

    def step(self, h, k):
        self.ctx.graph_variant = "first" if k == 1 else "later"
        return self.m.recurrent_prepared(
            h, self.ctx, None if self.ink else self.att, compute_gate=False
        )[0]

    def view(self, h):
        if self.ink:
            return h[:, self.start : -1]
        if self.seeded or self.dory:
            return h[:, : self.width]
        return h

    def read(self, h, pos):
        if self.ink:
            z = self.m.coda_hidden_prepared(h, self.ctx, None)
            return self.m.lm.logit_softcap(self.m.lm.lm_head(z[pos]).float())
        if self.seeded or self.dory:
            return self.m.coda_prepared(h, self.ctx, self.att)[pos].float()
        return self.m.coda(h[pos]).float()

    @contextlib.contextmanager
    def entropy(self, enabled):
        ent = []
        hooks = []
        if enabled and self.ink:

            def read(module, args, out):
                prob = out[1]
                assert prob is not None
                ent.append(entropy_row(prob, getattr(module, "sliding_window", None)))

            hooks = [
                layer.self_attn.register_forward_hook(read) for layer in self.layers
            ]
        self.att.ent = ent if enabled else None
        try:
            yield ent
        finally:
            self.att.ent = None
            for hook in hooks:
                hook.remove()


def load_family(name, path):
    return IFMFamily(name, path) if name in IFM else ReleasedFamily(name, path)
