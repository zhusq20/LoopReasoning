"""Small B=1 cached runners for a common greedy, one-proposal observation."""

import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn.functional import scaled_dot_product_attention


class AttentionCache:
    """Native recurrent layers write into a dense per-round prompt and generated history."""

    def __init__(self, runner, depth, prompt_length, capacity, source):
        self.runner = runner
        self.depth = depth
        self.prompt = prompt_length
        self.capacity = capacity
        self.source = source
        self.storage = {}
        self.end = 0

    def tensor(self, name, k, length):
        if name not in self.storage:
            self.storage[name] = k.new_empty(2, length, *k.shape[1:])
        return self.storage[name]

    def _write_prepared(self, layer, meta, k, v):
        is_core = layer in self.runner.core
        slot = self.loop if is_core else 0
        shared = is_core and self.source is not None
        bank = self.tensor((layer, slot), k, self.prompt if shared else self.capacity)
        start = meta.start
        if shared and start >= self.prompt:
            assert len(k) == 1  # only finalized generated positions are shared
            history = self.tensor((layer, -1), k, self.capacity - self.prompt)
            at = start - self.prompt
            if slot + 1 == self.source:
                history[0, at].copy_(k[0])
                history[1, at].copy_(v[0])
            self.keys = torch.cat((bank[0], history[0, :at], k))
            self.values = torch.cat((bank[1], history[1, :at], v))
        else:
            stop = start + len(k)
            bank[0, start:stop].copy_(k)
            bank[1, start:stop].copy_(v)
            self.keys, self.values = bank[0, :stop], bank[1, :stop]

    def _attend_prepared(self, layer, meta, q, window=None):
        keys, values = self.keys, self.values
        mask = meta.mask
        causal = meta.start == 0 and len(q) > 1
        if window and len(keys) > window:
            if len(q) == 1:
                keys, values = keys[-window:], values[-window:]
            else:
                offsets = meta.position_ids[:, None] - torch.arange(len(keys), device=q.device)
                mask = (offsets >= 0) & (offsets < window)
                causal = False

        def heads(x):
            return x.transpose(0, 1).unsqueeze(0)

        vals = scaled_dot_product_attention(
            heads(q),
            heads(keys),
            heads(values),
            attn_mask=mask,
            is_causal=causal,
            enable_gqa=q.shape[1] != self.keys.shape[1],
        )
        return vals[0].transpose(0, 1)

    def step(self, tokens, last=False, *, return_logits=False):
        r = self.runner
        ids = torch.tensor(tokens, device="cuda", dtype=torch.long)
        start = self.end
        pos = torch.arange(start, start + len(tokens), device="cuda")
        mask = None
        if start and len(tokens) > 1:
            mask = (
                torch.arange(start + len(tokens), device="cuda")[None] <= pos[:, None]
            )
        meta = SimpleNamespace(position_ids=pos, mask=mask, start=start)
        self.loop = 0
        if r.boundary:
            h = r.model.prelude_prepared(ids, meta, self)
            if r.init is not None:
                h[:, : r.init.shape[1]] = r.init[start : start + len(ids)]
        else:
            h = r.model.prelude(ids)
        for d in range(self.depth):
            self.loop = d
            h, _ = r.model.recurrent_prepared(h, meta, self, compute_gate=False)
        if r.boundary:
            logits = r.model.coda_prepared(h, meta, self)
        else:
            logits = r.model.coda(h[-1:] if last else h)
        self.end += len(tokens)
        readout = logits[-1:] if last else logits
        return readout if return_logits else readout.argmax(-1).tolist()

    def finish_verify(self, missed):
        self.end -= int(missed)


class NativeRunner:
    def __init__(self, name, path):
        self.name = name
        if name == "parcae-770m":
            from parcae_prefill import ParcaePrefill

            self.model = ParcaePrefill(Path(path)).eval()
        else:
            from vllm_rlt.models import AutoModelForCausalLM

            self.model = AutoModelForCausalLM.from_pretrained(
                path, dtype=torch.bfloat16, device="cuda"
            ).eval()
        self.boundary = hasattr(self.model, "prelude_prepared")
        self.core = set(
            getattr(
                self.model,
                "recurrent_kv_layers",
                range(self.model.config.num_hidden_layers),
            )
        )
        self.init = None
        self.bos = (
            self.model.config.bos_token_id
            if name in ("huginn-0125", "parcae-770m")
            else None
        )

    def seed(self, item, capacity):
        if self.name not in ("huginn-0125", "parcae-770m"):
            return
        m = self.model
        if self.name == "huginn-0125":
            d = m.config.n_embd
            std, scale = m.config.initializer_range, math.sqrt(d)
        else:
            d, std, scale = m.cfg.n_embd, m.cfg.init.get_std("embedding"), m.m.emb_scale
        initial = torch.empty(max(1024, capacity), d)
        torch.nn.init.trunc_normal_(
            initial,
            std=std,
            a=-3 * std,
            b=3 * std,
            generator=torch.Generator().manual_seed(11292027 + item),
        )
        assert capacity <= len(initial)
        self.init = (initial[:capacity] * scale).to("cuda", torch.bfloat16)

    def stream(self, depth, p, capacity, source=None):
        return AttentionCache(self, depth, p, capacity, source)


class InklingStream:
    """Use the release's crop support for per-pass attention and convolution history."""

    def __init__(self, runner, depth, source):
        from inkling_kv_rounds import core_groups

        self.r = runner
        self.depth = depth
        self.source = source
        self.groups = core_groups(runner.cfg, depth)
        self.cache = None

    def step(self, tokens, last=False, *, return_logits=False):
        r = self.r
        r.cfg.loop_num_passes = self.depth
        prefill = self.cache is None
        out = r.model(
            input_ids=torch.tensor([tokens], device="cuda"),
            cache=self.cache,
            use_cache=True,
            logits_to_keep=1 if last else 0,
        )
        self.cache = out.cache
        if self.source is not None and not prefill:
            assert len(tokens) == 1
            for group in self.groups:
                for attr in ("keys", "values"):
                    src = getattr(self.cache.layers[group[self.source - 1]], attr)
                    for idx in group:
                        if idx != group[self.source - 1]:
                            getattr(self.cache.layers[idx], attr)[:, :, -1].copy_(
                                src[:, :, -1]
                            )
        return out.logits[0] if return_logits else out.logits[0].argmax(-1).tolist()

    def enable_rollback(self):
        self.cache.activate_past_recording()

    def finish_verify(self, missed):
        self.cache.crop(-int(missed))


class InklingRunner:
    bos = None

    def __init__(self, name, path):
        from transformers import AutoModelForImageTextToText

        self.model, info = AutoModelForImageTextToText.from_pretrained(
            path,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="eager",
            experts_implementation="grouped_mm",
            output_loading_info=True,
        )
        for field in ("missing_keys", "mismatched_keys", "error_msgs"):
            if info.get(field):
                raise ValueError(f"{field}: {str(info[field])[:250]}")
        self.model.eval()
        self.cfg = self.model.model.language_model.config

    def seed(self, item, capacity):
        pass

    def stream(self, depth, p, capacity, source=None):
        return InklingStream(self, depth, source)
