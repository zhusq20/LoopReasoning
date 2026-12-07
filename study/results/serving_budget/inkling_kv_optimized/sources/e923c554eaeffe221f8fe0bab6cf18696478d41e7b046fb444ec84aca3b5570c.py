"""Reuse physical KV slots while different requests advance at different positions."""

from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from batch_kv_decode import BatchDecode, _attention
from bench_partitioned_kv import descriptors


@triton.jit
def _row_attention(
    Q,
    K,
    V,
    PK,
    PV,
    GK,
    GV,
    OUT,
    LENGTHS,
    AGES,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    qs2: tl.constexpr,
    ks0: tl.constexpr,
    ks1: tl.constexpr,
    ks2: tl.constexpr,
    vs0: tl.constexpr,
    vs1: tl.constexpr,
    vs2: tl.constexpr,
    P: tl.constexpr,
    G: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
):
    age = tl.load(AGES + tl.program_id(0))
    _attention(
        Q,
        K,
        V,
        PK,
        PV,
        GK,
        GV,
        OUT,
        LENGTHS,
        age,
        qs0,
        qs1,
        qs2,
        ks0,
        ks1,
        ks2,
        vs0,
        vs1,
        vs2,
        P,
        G,
        H,
        R,
        D,
        W,
        32,
    )


@triton.jit
def _pack_ink(
    PK,
    PV,
    GK,
    GV,
    K,
    V,
    OUT,
    AGES,
    P: tl.constexpr,
    G: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    out_side: tl.constexpr,
    out_row: tl.constexpr,
    k0: tl.constexpr,
    k1: tl.constexpr,
    k3: tl.constexpr,
    v0: tl.constexpr,
    v1: tl.constexpr,
    v3: tl.constexpr,
    KEEP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, side = tl.program_id(1), tl.program_id(2)
    age = tl.load(AGES + row)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h, pos, d = i // (L * D), i // D % L, i % D
    # Right-align the entire true history. Inkling computes distance from the
    # last column, so an internal gap between prompt and output would change logits.
    p = pos - (L - 1 - P - age)
    g = p - P
    pre = tl.where(side == 0, PK, PV)
    gen = tl.where(side == 0, GK, GV)
    cur = tl.where(
        side == 0, K + row * k0 + h * k1 + d * k3, V + row * v0 + h * v1 + d * v3
    )
    x = tl.load(pre + ((row * H + h) * P + p) * D + d, (h < H) & (p >= 0) & (p < P), 0)
    y = tl.load(
        gen + ((row * H + h) * G + g) * D + d, (h < H) & (g >= 0) & (g < age), 0
    )
    z = tl.load(cur, (h < H) & (pos == L - 1), 0)
    tl.store(
        OUT + side * out_side + row * out_row + i,
        tl.where(pos == L - 1, z, tl.where(p < P, x, y)),
        h < H,
    )
    if KEEP:
        tl.store(gen + ((row * H + h) * G + age) * D + d, z, (h < H) & (pos == L - 1))


class ContinuousBatch(BatchDecode):
    def __init__(self, runner, prompts, items, depth, source, width, cap):
        super().__init__(runner, prompts, items, depth, source, width, cap)
        self.ages = torch.zeros_like(self.lengths)
        self.rows = torch.arange(self.b, device="cuda")
        self.bucket = 0
        # Only one attention consumes this scratch at a time, on the serving
        # stream. It is deliberately separate from persistent per-visit history.
        self.ink_scratch = None
        self.ink_max_rows = self.b

    def replace(self, row, tokens, item):
        n = len(tokens)
        assert 0 < n <= self.width
        self.r.seed(item, n + self.cap)
        if self.initial is not None:
            self.initial[row].copy_(self.r.init[n : n + self.cap])
        single = self.r.stream(self.depth, n, n)
        first = single.step(tokens, last=True)[0]
        pairs, _ = descriptors(single, n)
        assert self.prefix.keys() == pairs.keys()
        for key, pair in pairs.items():
            for dest, src in zip(self.prefix[key], pair):
                dest[row, :, : self.width - n].zero_()
                dest[row, :, self.width - n :].copy_(src[0])
        if self.cache is not None:
            for target, layer in zip(
                self.cache.layers, single.cache.layers, strict=True
            ):
                for key, values in layer.conv_states.items():
                    if values is not None:
                        target.conv_states[key][row].copy_(values[0])
        self.lengths[row] = n
        self.ages[row] = 0
        return first

    def seen(self, *args, **kwargs):
        return self.width + self.bucket

    def ink_buffer(self, rows, heads, length, dim, like):
        if self.ink_scratch is None:
            widest = max(p[0].size(1) * p[0].size(3) for p in self.prefix.values())
            size = 2 * self.ink_max_rows * (self.width + self.cap) * widest
            self.ink_scratch = like.new_empty(size)
        size = 2 * rows * heads * length * dim
        assert size <= self.ink_scratch.numel()
        return self.ink_scratch[:size].view(2, rows, heads, length, dim)

    def ink_update(self, idx, packed=None):
        def update(k, v, *args, **kwargs):
            pk, pv = self.prefix[idx]
            gk, gv = self.tail[self.route[idx]]
            length = self.seen() + 1
            b, heads, _, dim = k.shape
            out = self.ink_buffer(b, heads, length, dim, k) if packed is None else packed
            _pack_ink[(triton.cdiv(heads * length * dim, 256), b, 2)](
                pk,
                pv,
                gk,
                gv,
                k,
                v,
                out,
                self.ages,
                self.width,
                self.cap,
                length,
                heads,
                dim,
                out.stride(0),
                out.stride(1),
                k.stride(0),
                k.stride(1),
                k.stride(3),
                v.stride(0),
                v.stride(1),
                v.stride(3),
                self.route[idx] == idx,
                256,
            )
            return out[0], out[1]

        return update

    def _write_prepared(self, layer, meta, k, v):
        key = (layer, self.loop if layer in self.r.core else 0)
        self.current = k, v
        self.pk, self.pv = self.prefix[key]
        self.gk, self.gv = self.tail[self.route[key]]
        if key == self.route[key]:
            self.gk[self.rows, :, self.ages] = k
            self.gv[self.rows, :, self.ages] = v

    def _attend_prepared(self, layer, meta, q, window=None):
        if window and self.width + self.cap > window:
            raise ValueError("The prompt and output must fit the sliding window")
        k, v = self.current
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        _row_attention[(self.b, q.size(1))](
            q,
            k,
            v,
            self.pk,
            self.pv,
            self.gk,
            self.gv,
            out,
            self.lengths,
            self.ages,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            self.width,
            self.cap,
            k.size(1),
            q.size(1) // k.size(1),
            q.size(2),
            triton.next_power_of_2(q.size(2)),
        )
        return out

    def step(self, tokens, max_age):
        assert 0 <= max_age < self.cap
        r = self.r
        pos = self.lengths + self.ages
        if self.cache is not None:
            self.bucket = min(self.cap - 1, ((max_age + 31) // 32) * 32)
            if self.width + self.cap > r.cfg.sliding_window:
                raise ValueError("The prompt and output must fit the sliding window")
            left = self.seen() - pos
            ok = self.cols[None, : self.seen() + 1] >= left[:, None]
            mask = torch.zeros_like(
                ok[:, None, None, :], dtype=torch.bfloat16
            ).masked_fill_(~ok[:, None, None, :], -torch.inf)
            out = r.model(
                input_ids=tokens[:, None],
                position_ids=pos[:, None],
                attention_mask=dict(
                    full_attention=mask, sliding_attention=mask, linear_attention=None
                ),
                cache=self.cache,
                use_cache=True,
                logits_to_keep=1,
            )
            logits = out.logits[:, -1]
        else:
            m = r.model
            meta = SimpleNamespace(position_ids=pos)
            self.loop = 0
            if r.boundary:
                h = m.prelude_prepared(tokens, meta, self)
                if self.initial is not None:
                    h[:, : self.initial.size(2)] = self.initial[self.rows, self.ages]
            else:
                h = m.prelude(tokens)
            for self.loop in range(self.depth):
                h, _ = m.recurrent_prepared(h, meta, self, compute_gate=False)
            logits = m.coda_prepared(h, meta, self) if r.boundary else m.coda(h)
        self.ages.add_(1)
        return logits
