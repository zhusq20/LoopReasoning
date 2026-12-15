"""Inkling single-position attention on the original prompt and generated KV banks.

Each launch consumes a view of a single visit. Query heads in a GQA group
share a tile, and visits routed to the same history use the same device pointer.
Only scores and probabilities are materialized, never a dense history.
"""

from contextlib import contextmanager
from copy import copy

import torch
import triton
import triton.language as tl


@triton.jit
def _history(
    Prompt,
    Generated,
    Current,
    age,
    group,
    pos,
    d,
    P: tl.constexpr,
    G: tl.constexpr,
    L: tl.constexpr,
    D: tl.constexpr,
):
    # Preserve the release's right alignment for the bias, sink and causal mask.
    # Unwritten generated slots can contain arbitrary data from an earlier request.
    gen = pos - (L - 1 - age)
    pre = gen + P
    base = tl.where(
        gen < 0, Prompt + (group * P + pre) * D, Generated + (group * G + gen) * D
    )
    base = tl.where(pos == L - 1, Current + group * D, base)
    return tl.load(
        base[:, None] + d[None, :], (pre[:, None] >= 0) & (pos[:, None] < L), 0
    )


@triton.jit
def _scores(
    Q,
    PK,
    GK,
    K,
    Ages,
    Scores,
    P: tl.constexpr,
    G: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
):
    group = tl.program_id(1)
    age = tl.load(Ages + group // H)
    r, d = tl.arange(0, 16), tl.arange(0, D)
    pos = tl.program_id(0) * T + tl.arange(0, T)
    q = tl.load(Q + (group * R + r[:, None]) * D + d[None, :], r[:, None] < R, 0)
    k = _history(PK, GK, K, age, group, pos, d, P, G, L, D)
    dots = tl.dot(q, tl.trans(k))
    tl.store(
        Scores + (group * R + r[:, None]) * L + pos[None, :],
        dots,
        (r[:, None] < R) & (pos[None, :] < L),
    )


@triton.jit
def _values(
    Weights,
    PV,
    GV,
    V,
    Ages,
    Out,
    P: tl.constexpr,
    G: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
):
    group = tl.program_id(0)
    age = tl.load(Ages + group // H)
    r, d = tl.arange(0, 16), tl.arange(0, D)
    acc = tl.full((16, D), 0, tl.float32)
    for t in range(0, tl.cdiv(L, T)):
        pos = t * T + tl.arange(0, T)
        v = _history(PV, GV, V, age, group, pos, d, P, G, L, D)
        w = tl.load(
            Weights + (group * R + r[:, None]) * L + pos[None, :],
            (r[:, None] < R) & (pos[None, :] < L),
            0,
        )
        acc = tl.dot(w, v, acc)
    tl.store(Out + (group * R + r[:, None]) * D + d[None, :], acc, r[:, None] < R)


def attend(
    module,
    query,
    key,
    value,
    attention_mask,
    scaling,
    dropout=0.0,
    position_bias=None,
    sinks=None,
    **kwargs,
):
    keys, visits = key
    n, heads, seq, dim = keys.shape
    groups = module.num_key_value_groups
    assert seq == 1 and dim == 128 and 1 <= groups <= 16 and dropout == 0
    assert query.shape == (n, heads * groups, 1, dim) and query.dtype == torch.bfloat16
    assert keys.dtype == value.dtype == query.dtype
    b = visits[0][0].b
    length = position_bias.size(-1)
    q, k, v = query.contiguous(), keys.contiguous(), value.contiguous()
    scores = q.new_empty(n, heads * groups, 1, length)
    out = torch.empty_like(q)
    lanes = []
    for lane, (engine, idx) in enumerate(visits):
        rows = slice(lane * b, (lane + 1) * b)
        pk, pv = engine.prefix[idx]
        gk, gv = engine.tail[engine.route[idx]]
        # Ordered publication also handles a repair where both ages are equal.
        # The current column always comes from k/v, even for a non-donor pass.
        if engine.route[idx] == idx:
            gk[engine.rows, :, engine.ages] = k[rows, :, 0]
            gv[engine.rows, :, engine.ages] = v[rows, :, 0]
        shape = (engine.width, engine.cap, length, heads, groups, dim)
        _scores[(triton.cdiv(length, 64), b * heads)](
            q[rows], pk, gk, k[rows], engine.ages, scores[rows], *shape, 64, num_warps=2
        )
        lanes.append((rows, pv, gv, engine.ages, shape))
    # Keep BF16 roundings and the FP32 softmax over the extra zero-value sink.
    logits = scores * scaling + position_bias + attention_mask
    weights = (
        torch.cat((logits, sinks), dim=-1)
        .float()
        .softmax(-1)[..., :-1]
        .to(q.dtype)
        .contiguous()
    )
    for rows, pv, gv, ages, shape in lanes:
        _values[(b * heads,)](
            weights[rows], pv, gv, v[rows], ages, out[rows], *shape, 64, num_warps=2
        )
    return out.transpose(1, 2), weights


@contextmanager
def direct_context(attentions):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    name = "loopreasoning_inkling_direct"
    if name not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(name, attend)
    # Do not switch residual/message attention or prompt admission to the decode backend.
    originals = [(module, module.config) for module, _ in attentions]
    try:
        for module, config in originals:
            module.config = copy(config)
            module.config._attn_implementation = name
        yield
    finally:
        for module, config in originals:
            module.config = config
