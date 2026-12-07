"""Batched greedy decode with per-visit prompt KV and selectable output KV."""

from contextlib import nullcontext
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from bench_partitioned_kv import descriptors


@triton.jit
def _attention(
    Q,
    K,
    V,
    PK,
    PV,
    GK,
    GV,
    OUT,
    LENGTHS,
    j,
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
    BLOCK: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    kv_head = head // R
    d = tl.arange(0, W)
    q = tl.load(Q + row * qs0 + head * qs1 + d * qs2, d < D, 0).to(tl.float32)
    k = tl.load(K + row * ks0 + kv_head * ks1 + d * ks2, d < D, 0).to(tl.float32)
    v = tl.load(V + row * vs0 + kv_head * vs1 + d * vs2, d < D, 0).to(tl.float32)
    # Start the online softmax with the current visit's own key and value.
    maximum = tl.sum(q * k, axis=0) * (1.0 / D**0.5)
    denom = 1.0
    acc = v
    left = P - tl.load(LENGTHS + row)
    for tile in range(tl.cdiv(P + j, BLOCK)):
        pos = tile * BLOCK + tl.arange(0, BLOCK)
        valid = (pos >= left) & (pos < P + j)
        mask = valid[:, None] & (d[None, :] < D)
        pi = ((row * H + kv_head) * P + pos[:, None]) * D + d[None, :]
        gi = ((row * H + kv_head) * G + pos[:, None] - P) * D + d[None, :]
        keys = tl.load(PK + pi, mask & (pos[:, None] < P), 0).to(tl.float32)
        keys += tl.load(GK + gi, mask & (pos[:, None] >= P), 0).to(tl.float32)
        vals = tl.load(PV + pi, mask & (pos[:, None] < P), 0).to(tl.float32)
        vals += tl.load(GV + gi, mask & (pos[:, None] >= P), 0).to(tl.float32)
        scores = tl.where(
            valid, tl.sum(keys * q[None, :], axis=1) * (1.0 / D**0.5), -float("inf")
        )
        peak = tl.maximum(maximum, tl.max(scores, axis=0))
        old = tl.exp(maximum - peak)
        probs = tl.exp(scores - peak)
        acc = acc * old + tl.sum(probs[:, None] * vals, axis=0)
        denom = denom * old + tl.sum(probs, axis=0)
        maximum = peak
    tl.store(OUT + ((row * H * R + head) * D + d), acc / denom, d < D)


class BatchDecode:
    def __init__(
        self, runner, prompts, items, depth, source, width, cap, mirrored=False
    ):
        self.mirrored = mirrored
        self.r, self.depth, self.source = runner, depth, source
        self.width, self.cap, self.b = width, cap, len(items)
        self.prefix, self.tail, self.route = {}, {}, {}
        self.cache = None
        self.lengths = torch.tensor([len(p) for p in prompts], device="cuda")
        self.j = 0
        first, initial = [], []
        ink = hasattr(runner, "cfg")
        broadcast = getattr(runner, "broadcast_warmup", False)
        if broadcast:
            assert all(p is prompts[0] for p in prompts) and all(i == items[0] for i in items)
        inputs = zip(prompts[:1], items[:1]) if broadcast else zip(prompts, items)
        for row, (tokens, item) in enumerate(inputs):
            dest_rows = slice(None) if broadcast else row
            n = len(tokens)
            runner.seed(item, n + cap)
            if getattr(runner, "init", None) is not None:
                initial.append(runner.init[n : n + cap])
            single = runner.stream(depth, n, n)
            first.extend(single.step(tokens, last=True))
            pairs, _ = descriptors(single, n)
            for key, pair in pairs.items():
                if not row:
                    donor = key
                    if source is not None:
                        if ink:
                            donor = next(
                                (g[source - 1] for g in single.groups if key in g), key
                            )
                        elif key[0] in runner.core:
                            donor = (key[0], source - 1)
                    self.route[key] = donor
                    _, heads, _, dim = pair[0].shape

                    def alloc(size):
                        return tuple(
                            t.new_empty(self.b, heads, size, dim) for t in pair
                        )

                    self.prefix[key] = alloc(width)
                    slot = key if mirrored else donor
                    if slot not in self.tail:
                        self.tail[slot] = alloc(cap)
                for dest, src in zip(self.prefix[key], pair):
                    dest[dest_rows, :, width - n :].copy_(src[0])
                    if n < width:
                        dest[dest_rows, :, : width - n].zero_()
            if ink:
                if row == 0:
                    self.cache = single.cache
                for idx, layer in enumerate(single.cache.layers):
                    target = self.cache.layers[idx]
                    for key, value in list(layer.conv_states.items()):
                        if value is None:
                            continue
                        if not row:
                            target.conv_states[key] = value.new_empty(
                                self.b, *value.shape[1:]
                            )
                        target.conv_states[key][dest_rows].copy_(value[0])
                    if not row:
                        target.keys, target.values = self.prefix[idx]
                        target.update = self.ink_update(idx)
                        target.get_seq_length = self.seen
            del pairs, single
        if broadcast:
            first, initial = first * self.b, initial * self.b
        self.first = torch.tensor(first, device="cuda")
        self.initial = torch.stack(initial) if initial else None
        if ink:
            self.cache.get_mask_sizes = lambda q, idx: (self.seen() + q, 0)
        self.bytes = sum(
            t.nbytes
            for banks in (self.prefix, self.tail)
            for pair in banks.values()
            for t in pair
        )
        self.tail_bytes = sum(t.nbytes for pair in self.tail.values() for t in pair)
        self.cols = torch.arange(width + cap, device="cuda")
        self.valid = self.cols[None] >= (width - self.lengths[:, None])

    def decode_context(self):
        if getattr(self.r, "name", None) == "parcae-770m":
            from wavefront_cache import NativeWave

            return NativeWave.decode_context(
                SimpleNamespace(model=self.r.model, runner=self.r)
            )
        return nullcontext()

    def seen(self, *args, **kwargs):
        return self.width + self.j

    def ink_update(self, idx):
        def update(k, v, *args, **kwargs):
            prefix = self.prefix[idx]
            suffix = self.tail[idx if self.mirrored else self.route[idx]]
            joined = tuple(
                torch.cat((p, s[:, :, : self.j], x), dim=2)
                for p, s, x in zip(prefix, suffix, (k, v))
            )
            if self.mirrored or self.route[idx] == idx:
                for s, x in zip(suffix, (k, v)):
                    s[:, :, self.j : self.j + 1].copy_(x)
            return joined

        return update

    def _write_prepared(self, layer, meta, k, v):
        key = (layer, self.loop if layer in self.r.core else 0)
        self.current = k, v
        self.pk, self.pv = self.prefix[key]
        self.gk, self.gv = self.tail[key if self.mirrored else self.route[key]]
        if self.mirrored or self.route[key] == key:
            self.gk[:, :, self.j].copy_(k)
            self.gv[:, :, self.j].copy_(v)

    def _attend_prepared(self, layer, meta, q, window=None):
        if window and self.width + self.cap > window:
            raise ValueError("Benchmark exceeds sliding attention window")
        k, v = self.current
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        _attention[(self.b, q.size(1))](
            q,
            k,
            v,
            self.pk,
            self.pv,
            self.gk,
            self.gv,
            out,
            self.lengths,
            self.j,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            self.width,
            self.cap,
            k.size(1),
            q.size(1) // k.size(1),
            q.size(2),
            triton.next_power_of_2(q.size(2)),
            32,
        )
        return out

    def step(self, tokens):
        r = self.r
        pos = self.lengths + self.j
        if self.cache is not None:
            if self.width + self.cap > r.cfg.sliding_window:
                raise ValueError("Decode exceeds the release sliding-window span")
            ok = self.valid[:, None, None, : self.seen() + 1]
            mask = torch.zeros_like(ok, dtype=torch.bfloat16).masked_fill_(
                ~ok, -torch.inf
            )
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
                    h[:, : self.initial.size(2)] = self.initial[:, self.j]
            else:
                h = m.prelude(tokens)
            for self.loop in range(self.depth):
                h, _ = m.recurrent_prepared(h, meta, self, compute_gate=False)
            logits = m.coda_prepared(h, meta, self) if r.boundary else m.coda(h)
        if self.mirrored:
            # Independent banks: after all visits finish, publish the selected
            # visit to every other copy for use by the next text position.
            for key, donor in self.route.items():
                if key != donor:
                    for target, chosen in zip(self.tail[key], self.tail[donor]):
                        target[:, :, self.j].copy_(chosen[:, :, self.j])
        self.j += 1
        return logits
