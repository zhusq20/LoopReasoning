"""Pack Inkling positions across passes while retaining per-pass KV and convolution inputs."""

from contextlib import ExitStack
from unittest.mock import patch
from math import prod

import sys
import torch
from wavefront_norm import packed_norm
import wavefront_inkling_ops as ops
from wavefront_inkling_cache import PackedHistory


class InklingWave:
    def __init__(self, runner, ids, depth, draft, capacity):
        self.model = runner.model
        self.tm = runner.model.model.language_model
        self.cfg = runner.cfg
        self.begin, self.end = (
            self.cfg.loop_layer_index_start,
            self.cfg.loop_layer_index_end,
        )
        target = runner.stream(depth, len(ids), capacity)
        self.first = target.step(ids, last=True)[0]
        self.full = PackedHistory(
            target.cache, self.cfg, len(ids), capacity, range(len(target.cache.layers))
        )
        del target
        shallow = runner.stream(draft, len(ids), capacity)
        shallow.step(ids, last=True)
        self.shallow = PackedHistory(
            shallow.cache,
            self.cfg,
            len(ids),
            capacity,
            range(self.end, self.cfg.num_hidden_layers),
        )
        self.cfg.loop_num_passes = depth

    def layers(self, h, past, start, end, cache, previous=None):
        for i in range(start, end):
            layer = self.tm.layers[i]
            kw = (
                {}
                if previous is None
                else dict(messages=self.tm.message_input(*previous, i - self.begin))
            )
            out = layer(h, past, **kw, **cache.kwargs[layer.attention_type])
            if layer.is_block_boundary:
                past = torch.cat((past, h.unsqueeze(-2)), dim=-2)
            h = out
        return h, past

    def decode_context(self):
        stack = ExitStack()
        for module in self.tm.modules():
            name = type(module).__name__
            if name in ("Inkling2LoopRMSNorm", "Inkling2LoopUnweightedRMSNorm"):
                eps = getattr(module, "variance_epsilon", getattr(module, "eps", None))

                def norm(x, weight=getattr(module, "weight", None), eps=eps):
                    return packed_norm(
                        x,
                        weight,
                        eps,
                        cast_first=False,
                        vectors_per_position=prod(x.shape[1:-1]),
                    )

                stack.enter_context(patch.object(module, "forward", norm))
            elif name.endswith(("BlockAttentionResidual", "MessageAttentionResidual")):

                def residual(states, h, *args, mod=module, forward=module.forward):
                    if h.size(0) == 1:
                        return forward(states, h, *args)
                    return ops.residual(mod, states, h, *args)

                stack.enter_context(patch.object(module, "forward", residual))
            elif name.endswith("ShortConvolution"):

                def convolution(
                    hidden_states,
                    dynamic_input=None,
                    cache=None,
                    conv_mask=None,
                    cache_offset=0,
                    mod=module,
                    forward=module.forward,
                    **kwargs,
                ):
                    if (
                        conv_mask is not None
                        or hidden_states.size(1) != 1
                        or not isinstance(cache, PackedHistory)
                        or kwargs.get("seq_idx") is not None
                        or (hasattr(mod, "weight_proj") and mod.conv_kernel_size != 4)
                    ):
                        return forward(
                            hidden_states,
                            dynamic_input,
                            cache=cache,
                            conv_mask=conv_mask,
                            cache_offset=cache_offset,
                            **kwargs,
                        )
                    return ops.convolve(
                        mod, hidden_states, dynamic_input, cache, cache_offset
                    )

                stack.enter_context(patch.object(module, "forward", convolution))
            elif name.endswith("L2Clip"):

                def clipped(x, *args, forward=module.forward):
                    if x.size(0) == 1:
                        return forward(x, *args)
                    return torch.cat(
                        [
                            forward(
                                v,
                                *(
                                    a[j : j + 1] if isinstance(a, torch.Tensor) else a
                                    for a in args
                                ),
                            )
                            for j, v in enumerate(x.split(1))
                        ]
                    )

                stack.enter_context(patch.object(module, "forward", clipped))
            elif name.endswith("TopKRouter"):
                # The checkpoint routes in FP32. Small GEMMs over different row
                # counts select different cuBLAS reductions. Keep its logits at
                # the serial GEMV shape and batch the selection and weighting.
                def router(h, mod=module):
                    x = h.reshape(-1, mod.hidden_dim).float()
                    logits = torch.cat(
                        [torch.nn.functional.linear(v, mod.weight) for v in x.split(1)]
                    )
                    scores = mod.score_fn(logits)
                    indices = torch.topk(
                        scores + mod.e_score_correction_bias,
                        mod.top_k,
                        dim=-1,
                        sorted=False,
                    ).indices
                    weights = scores.gather(1, indices)
                    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
                    return logits, weights * mod.routed_scaling_factor, indices

                stack.enter_context(patch.object(module, "forward", router))
            elif name.endswith("MessageGate"):

                def mix(h, msg, mod=module):
                    return ops.mix(mod, h, msg)

                stack.enter_context(patch.object(module, "forward", mix))
        # Padding changes the dot/softmax reduction shape even with a correct
        # causal mask. Preserve each logical prefix for that part of attention.
        release = sys.modules[type(self.tm).__module__]
        eager = release.eager_attention_forward

        def causal_attention(layer, q, k, v, mask, *args, **kw):
            if q.size(0) == 1 or "position_bias" not in kw:
                return eager(layer, q, k, v, mask, *args, **kw)
            rows = []
            for j, pos in enumerate(self.full.positions):
                length = min(self.full.prompt + pos + 1, k.size(-2))
                local = dict(kw)
                local["position_bias"] = kw["position_bias"][j : j + 1, ..., -length:]
                local["sinks"] = kw["sinks"][j : j + 1]
                result, _ = eager(
                    layer,
                    q[j : j + 1],
                    k[j : j + 1, :, -length:, :].contiguous(),
                    v[j : j + 1, :, -length:, :].contiguous(),
                    None,
                    *args,
                    **local,
                )
                rows.append(result)
            return torch.cat(rows), None

        stack.enter_context(
            patch.object(release, "eager_attention_forward", causal_attention)
        )
        return stack

    def start(self, token, pos):
        h = self.tm.embed_tokens(torch.tensor([[token]], device="cuda"))
        past = h.new_empty(1, 1, 0, h.shape[-1])
        self.full.bind([0], [pos])
        h, past = self.layers(h, past, 0, self.begin, self.full)
        return (h, past, None, None)

    def advance(self, live, rounds, positions, span):
        for off in range(span):
            loops = [r + off for r in rounds]
            self.full.bind(loops, positions)
            # The youngest position may be on its first pass. Only predecessors
            # have messages, while all positions share the projections and experts.
            prior_rows = [row for row, step in zip(live, loops) if step]
            prior = None
            if prior_rows:
                prior = tuple(torch.cat([row[k] for row in prior_rows]) for k in (3, 2))
            pre, base = (torch.cat([row[k] for row in live]) for k in (0, 1))
            h, past = self.layers(pre, base, self.begin, self.end, self.full, prior)
            bank = past[..., base.size(-2) + 1 :, :]
            live = [
                (*row[:2], v, b) for row, v, b in zip(live, h.split(1), bank.split(1))
            ]
        return live

    def top(self, state, pos, shallow):
        pre, base, h, bank = state
        past = torch.cat([base, pre.unsqueeze(-2), bank], dim=-2)
        cache = self.shallow if shallow else self.full
        cache.bind([0], [pos])
        h, past = self.layers(h, past, self.end, self.cfg.num_hidden_layers, cache)
        h = self.tm.norm(self.tm.final_input(past, h)[0]).to(pre.dtype)
        return int(self.model.logit_softcap(self.model.lm_head(h).float()).argmax())

    def rollback(self, pos):
        # Both KV and conv banks use absolute generated positions. Replacing a
        # rejected token overwrites it; no read can include abandoned future inputs.
        pass
