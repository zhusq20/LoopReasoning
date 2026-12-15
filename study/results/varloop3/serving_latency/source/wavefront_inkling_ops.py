"""Packed single-token convolution and recurrent message operations for Inkling."""

from math import sqrt

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _convolve(
    bank,
    x,
    taps,
    dynamic,
    slots,
    out,
    first,
    stride,
    xs,
    xd,
    C: tl.constexpr,
    W: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = c < C
    slot = tl.load(slots + row)
    ptr = bank + (slot * C + c) * stride + first + row + W
    current = tl.load(x + row * xs + c * xd, valid, 0).to(tl.float32)
    tl.store(ptr, current, valid)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    even = tl.full((BLOCK,), 0.0, tl.float32)
    for tap in tl.static_range(W):
        if HEAD_SIZE:
            lag = tap
            w = tl.load(taps + lag * C + c, valid, 0).to(tl.float32)
            w += tl.load(
                dynamic + row * (C // HEAD_SIZE) * W + (c // HEAD_SIZE) * W + lag,
                valid,
                0,
            ).to(tl.float32)
        else:
            lag = W - 1 - tap
            w = tl.load(taps + c * W + tap, valid, 0).to(tl.float32)
        if lag == 0:
            value = current
        else:
            value = tl.load(ptr - lag, valid, 0).to(tl.float32)
        if HEAD_SIZE:
            # The four contiguous taps reduce in adjacent pairs in ATen.
            if tap % 2 == 0:
                even = value * w
            else:
                acc += even + value * w
        else:
            acc = tl.fma(value, w, acc)
    tl.store(out + row * C + c, (acc + current) * SCALE, valid)


def convolve(module, x, dynamic_input, cache, offset):
    n, _, width = x.shape
    window = module.conv_kernel_size
    bank = cache.conv[module.layer_idx + offset, module.conv_idx]
    if hasattr(module, "weight_proj"):
        dynamic = module.weight_proj(dynamic_input)
        taps = module.static_weight
        head_size = width // module.num_heads
        scale = 1.0 / sqrt(2 * window + 1)
    else:
        taps = module.conv1d.weight
        dynamic = taps
        head_size = 0
        scale = 1.0 / sqrt(window + 1)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _convolve[(triton.cdiv(width, 128), n)](
        bank,
        x,
        taps,
        dynamic,
        cache.slots,
        out,
        cache.positions[0],
        bank.stride(1),
        x.stride(0),
        x.stride(2),
        width,
        window,
        head_size,
        scale,
        128,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _gate(
    h, msg, f, m, out, hs, hd, ms, md, gated, D: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(1)
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = c < D
    val = tl.load(h + row * hs + c * hd, valid, 0).to(tl.float32)
    if row < gated:
        forget = libdevice.tanh(tl.load(f + row * D + c, valid, 0))
        weight = libdevice.tanh(tl.load(m + row * D + c, valid, 0))
        message = tl.load(msg + row * ms + c * md, valid, 0).to(tl.float32)
        val = (1.0 - forget) * val + weight * message
    tl.store(out + row * D + c, val, valid)


def mix(module, h, msg):
    count, _, dim = msg.shape
    joined = torch.cat(
        (module.norm(h[:count].float()), module.norm(msg.float())), dim=-1
    )
    small = module.down_proj(joined.to(module.down_proj.weight.dtype)).float()
    forget = module.forget_gate_proj(small)
    weight = module.message_gate_proj(small)
    out = torch.empty(h.shape, device=h.device, dtype=torch.float32)
    _gate[(triton.cdiv(dim, 256), h.size(0))](
        h,
        msg,
        forget,
        weight,
        out,
        h.stride(0),
        h.stride(-1),
        msg.stride(0),
        msg.stride(-1),
        count,
        dim,
        256,
        enable_fp_fusion=False,
    )
    return out


def residual(module, states, h, loop_index=None):
    stacked = module.norm(torch.cat((states, h.unsqueeze(-2)), dim=-2).float())
    dim = h.size(-1)
    query = module.query if loop_index is None else module.query[loop_index]
    query = query.float().view(1, 1, -1, dim)
    # Keep both inner products at the original cuBLAS shape. Concatenation,
    # normalization, scaling and softmax are shared by the live positions.
    rows = stacked.split(1)
    logits = torch.cat([query @ s.transpose(-1, -2) for s in rows]) * dim**-0.5
    weights = torch.softmax(logits, dim=-1, dtype=torch.float32)
    out = torch.cat([a @ s for a, s in zip(weights.split(1), rows)])
    return out.unbind(-2) if loop_index is None else out
