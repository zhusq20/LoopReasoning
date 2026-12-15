"""One-position Inkling lookahead with pass-specific convolution state and compact KV."""

from copy import copy
from contextlib import ExitStack
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _step_conv(
    ring,
    inp,
    out,
    ages,
    C: tl.constexpr,
    W: tl.constexpr,
    s0: tl.constexpr,
    s1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ch, tap = i // (W + 1), i % (W + 1)
    age = tl.load(ages + row)
    # Ring contains W past inputs plus room for the current and speculative positions.
    pos = (age + tap + 2) % (W + 2)
    ptr = ring + (row * (W + 2) + pos) * C + ch
    new = tl.load(inp + row * s0 + ch * s1, (ch < C) & (tap == W), 0)
    old = tl.load(ptr, (ch < C) & (tap < W), 0)
    tl.store(ptr, new, (ch < C) & (tap == W))
    tl.store(out + row * C * (W + 1) + i, tl.where(tap == W, new, old), ch < C)


class VisitCache:
    """The verifier publishes each layer's selected history before the draft reads it."""

    def __init__(self, engine):
        self.engine = engine
        self.lower = copy(engine)
        self.lower.ages = torch.empty_like(engine.ages)
        self.rings = {}
        for idx, layer in enumerate(engine.cache.layers):
            for key, state in layer.conv_states.items():
                if state is not None:
                    b, c, w = state.shape
                    self.rings[idx, key] = state.new_empty(b, w + 2, c)
        # Preallocate the largest convolution gather once. Calls are sequential;
        # a gather is consumed before the next layer/state overwrites it.
        widest = max(r.size(2) * (r.size(1) - 1) for r in self.rings.values())
        self.conv_scratch = next(iter(self.rings.values())).new_empty(2 * engine.b * widest)
        self.reset(slice(None))

    def reset(self, row):
        for (idx, key), ring in self.rings.items():
            state = self.engine.cache.layers[idx].conv_states[key]
            ring[row, 2:].copy_(state[row].transpose(-1, -2))

    def bind(self, visits):
        self.visits = visits
        positions = torch.cat([e.lengths + e.ages for e, _ in visits])
        cols = self.engine.cols
        visible = cols[None] >= cols[-1] - positions[:, None]
        mask = torch.zeros_like(visible[:, None, None, :], dtype=torch.bfloat16)
        return dict(
            position_ids=positions[:, None],
            attention_mask=mask.masked_fill_(~visible[:, None, None, :], -torch.inf),
            relative_distance=(cols[-1] - cols)[None],
            cache=self,
            conv_mask=None,
        )

    def update(self, keys, values, layer_idx, **kwargs):
        if self.engine.ink_direct:
            visits = [(e, layer_idx + offset) for e, offset in self.visits]
            return (keys, visits), values
        b = self.engine.b
        n, heads, _, dim = keys.shape
        repeats = self.engine.ink_repeats[layer_idx + self.visits[0][1]]
        assert all(e.ink_repeats[layer_idx + offset] == repeats for e, offset in self.visits)
        packed = self.engine.ink_buffer(n, heads, self.engine.seen() + 1, dim, keys, repeats)
        # Preserve verifier-before-draft publication. Fusing these visits into
        # one unordered launch would race when they share the generated bank.
        for lane, ((e, offset), k, v) in enumerate(zip(
                self.visits, keys.split(b), values.split(b), strict=True
        )):
            e.ink_update(layer_idx + offset, packed[:, lane * b : (lane + 1) * b])(k, v)
        return packed.unbind(0)

    def get_conv_state(self, layer_idx, state_idx=0):
        return None

    def update_conv_state(self, values, layer_idx, state_idx, conv_kernel_size):
        n, c, _ = values.shape
        w = conv_kernel_size
        out = self.conv_scratch[:n * c * (w + 1)].view(n, c, w + 1)
        for lane, ((e, offset), x) in enumerate(zip(
            self.visits, values.split(self.engine.b), strict=True
        )):
            ring = self.rings[layer_idx + offset, state_idx]
            b, c, _ = x.shape
            w = conv_kernel_size
            y = out[lane * b : (lane + 1) * b]
            _step_conv[(triton.cdiv(c * (w + 1), 256), b)](
                ring, x, y, e.ages, c, w, x.stride(0), x.stride(1), 256
            )
        return out


class InklingStages:
    def __init__(self, engine):
        self.e = engine
        self.e.bucket = engine.cap - 1
        self.r = engine.r
        self.tm = self.r.model.model.language_model
        self.gates = [
            m for m in self.tm.modules() if type(m).__name__.endswith("MessageGate")
        ]
        self.begin = self.r.cfg.loop_layer_index_start
        self.end = self.r.cfg.loop_layer_index_end
        self.shallow = (engine.depth + 1) // 2
        self.cache = VisitCache(engine)
        self.cache.lower.ages.zero_()
        self.reset_conv = self.cache.reset
        state = self.start(engine.first)
        self.state = self.advance([state], [0], [self.cache.lower])[0]

    def layers(self, h, blocks, begin, end, kw, prior=None):
        with self.e.ink_attention_context():
            return self._layers(h, blocks, begin, end, kw, prior)

    def _layers(self, h, blocks, begin, end, kw, prior=None):
        for i in range(begin, end):
            layer = self.tm.layers[i]
            msg = (
                {}
                if prior is None
                else dict(messages=self.tm.message_input(*prior, i - self.begin))
            )
            value = layer(h, blocks, **msg, **kw)
            if layer.is_block_boundary:
                blocks = torch.cat((blocks, h.unsqueeze(-2)), dim=-2)
            h = value
        return h, blocks

    def start(self, tokens):
        h = self.tm.embed_tokens(tokens[:, None])
        blocks = h.new_empty(*h.shape[:-1], 0, h.size(-1))
        kw = self.cache.bind([(self.cache.lower, 0)])
        h, blocks = self.layers(h, blocks, 0, self.begin, kw)
        return h, blocks, None, None

    def advance(self, states, loops, engines):
        visits = [
            (
                e,
                self.r.cfg.num_hidden_layers
                + (v - 1) * (self.end - self.begin)
                - self.begin
                if v
                else 0,
            )
            for v, e in zip(loops, engines, strict=True)
        ]
        pre, base = (torch.cat([s[k] for s in states]) for k in (0, 1))
        prior = [s for s, v in zip(states, loops) if v]
        messages = (
            tuple(torch.cat([s[k] for s in prior]) for k in (3, 2)) if prior else None
        )
        with ExitStack() as patches:
            if 0 < len(prior) < len(states):
                # Release message gates run only on rows past their first pass.
                for module in self.gates:

                    def gate(h, msg, original=module.forward):
                        n = msg.size(0)
                        return torch.cat((original(h[:n], msg), h[n:].float()))

                    patches.enter_context(patch.object(module, "forward", gate))
            h, blocks = self.layers(
                pre, base, self.begin, self.end, self.cache.bind(visits), messages
            )
        bank = blocks[..., base.size(-2) + 1 :, :]
        return [
            (*s[:2], v, b)
            for s, v, b in zip(
                states, h.split(self.e.b), bank.split(self.e.b), strict=True
            )
        ]

    def propose_and_verify(self, tokens, guess, ready):
        e, low = self.e, self.cache.lower
        low.ages.copy_(e.ages + ready)
        lower = self.start(torch.where(ready, guess, tokens))
        upper = self.state
        overlap = e.depth - self.shallow
        for i in range(overlap):
            upper, lower = self.advance([upper, lower], [self.shallow + i, i], [e, low])
        for i in range(overlap, self.shallow):
            (lower,) = self.advance([lower], [i], [low])
        h = torch.cat((upper[2], lower[2]))
        past = torch.cat(
            [
                torch.cat((s[1], s[0].unsqueeze(-2), s[3]), dim=-2)
                for s in (upper, lower)
            ]
        )
        h, past = self.layers(
            h,
            past,
            self.end,
            self.r.cfg.num_hidden_layers,
            self.cache.bind([(e, 0), (low, 0)]),
        )
        h = self.tm.norm(self.tm.final_input(past, h)[0]).to(lower[0].dtype)
        logits = self.r.model.logit_softcap(self.r.model.lm_head(h).float())
        for dest, value in zip(self.state, lower, strict=True):
            dest.copy_(value)
        return logits[:, 0].argmax(-1).chunk(2)
