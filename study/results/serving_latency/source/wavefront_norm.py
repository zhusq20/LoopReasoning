"""Packed RMS normalization using the single-vector FP32 reduction order of E1's ATen build."""

import torch
import triton
import triton.language as tl


@triton.jit
def _norm_kernel(
    x,
    w,
    out,
    stride: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    SHARED_STAGES: tl.constexpr,
    WARP_STAGES: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
    WEIGHT: tl.constexpr,
    CAST_FIRST: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, W)
    a = tl.full((W,), 0, tl.float32)
    b = tl.full((W,), 0, tl.float32)
    c = tl.full((W,), 0, tl.float32)
    d = tl.full((W,), 0, tl.float32)
    for start in tl.static_range(0, D, 4 * W):
        # Short heads use ATen's scalar-strided reduction. Long vectors
        # use aligned groups of four adjacent elements.
        if D > 128:
            i = start + 4 * lane
            spacing = 1
        else:
            i = start + lane
            spacing = W
        x0 = tl.load(x + row * stride + i, i < D, 0).to(tl.float32)
        x1 = tl.load(x + row * stride + i + 1 * spacing, i + 1 * spacing < D, 0).to(
            tl.float32
        )
        x2 = tl.load(x + row * stride + i + 2 * spacing, i + 2 * spacing < D, 0).to(
            tl.float32
        )
        x3 = tl.load(x + row * stride + i + 3 * spacing, i + 3 * spacing < D, 0).to(
            tl.float32
        )
        a += x0 * x0
        b += x1 * x1
        c += x2 * x2
        d += x3 * x3
    v = ((a + b) + c) + d
    # ATen combines the shared-memory halves from far to near, then uses
    # increasing shuffle distances within the final warp.
    for k in tl.static_range(SHARED_STAGES):
        v += tl.gather(v, lane ^ (W >> (k + 1)), axis=0)
    for k in tl.static_range(WARP_STAGES):
        v += tl.gather(v, lane ^ (1 << k), axis=0)
    inv = tl.rsqrt(tl.sum(tl.where(lane == 0, v, 0.0), axis=0) * SCALE + EPS)
    for start in tl.static_range(0, D, W):
        i = start + lane
        val = tl.load(x + row * stride + i, i < D, 0).to(tl.float32) * inv
        if CAST_FIRST:
            val = val.to(x.dtype.element_ty).to(tl.float32)
        if WEIGHT:
            val *= tl.load(w + i, i < D, 0).to(tl.float32)
        tl.store(out + row * D + i, val, i < D)


def packed_norm(x, weight, eps, *, cast_first=True, mean=True, vectors_per_position=1):
    """The caller supplies an array of independent contiguous vectors."""
    dim = x.size(-1)
    values = x.reshape(-1, dim)
    if values.stride(1) != 1:
        values = values.contiguous()
    out = torch.empty(values.shape, device=x.device, dtype=x.dtype)
    height = min(16, 1 << (vectors_per_position.bit_length() - 1))
    extent = dim // 4 if dim > 128 else dim
    width = min(512 // height, 1 << (extent.bit_length() - 1))
    _norm_kernel[(values.size(0),)](
        values,
        weight if weight is not None else values,
        out,
        values.stride(0),
        dim,
        width,
        max(0, width.bit_length() - 6),
        min(5, width.bit_length() - 1),
        eps,
        1 / dim if mean else 1.0,
        weight is not None,
        cast_first,
        enable_fp_fusion=False,
    )
    return out.view(x.shape)
