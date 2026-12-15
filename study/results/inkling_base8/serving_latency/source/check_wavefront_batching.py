"""Check packed reductions and recurrent cache rollback against independent row operations."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from wavefront_norm import packed_norm
from wavefront_inkling_cache import PackedHistory


def check_norms():
    # A serial head projection already contains several vectors at a position.
    # The 128-wide case uses a different ATen reduction from the 2304-wide case.
    shapes = [
        (128, 8),
        (128, 16),
        (1280, 1),
        (2048, 1),
        (2304, 1),
        (2304, 3),
        (2304, 6),
        (2560, 1),
        (5280, 1),
        (7168, 1),
    ]
    checks = []
    for width, vectors in shapes:
        for dtype in (torch.bfloat16, torch.float32):
            x = torch.randn(16, vectors, width, device="cuda", dtype=dtype)
            w = torch.randn(width, device="cuda", dtype=torch.bfloat16)
            for cast_first in (False, True):
                expected = []
                for row in x.split(1):
                    value = row.float()
                    scaled = value * torch.rsqrt(
                        value.square().mean(-1, keepdim=True) + 1e-6
                    )
                    if cast_first:
                        scaled = scaled.to(dtype)
                    expected.append((scaled * w).to(dtype))
                packed = packed_norm(
                    x, w, 1e-6, cast_first=cast_first, vectors_per_position=vectors
                )
                assert torch.equal(torch.cat(expected), packed), (
                    width,
                    vectors,
                    dtype,
                    cast_first,
                )
                checks.append(
                    dict(
                        width=width,
                        vectors_per_position=vectors,
                        dtype=str(dtype),
                        cast_first=cast_first,
                        matched_elements=packed.numel(),
                    )
                )
    return checks


def check_history(sliding):
    cfg = SimpleNamespace(
        loop_layer_index_start=1,
        loop_layer_index_end=2,
        num_hidden_layers=3,
        sliding_window=5,
        layer_types=["full", "hybrid_sliding" if sliding else "full", "full"],
    )
    prompt, capacity = 9, 17
    past = 5 if sliding else prompt
    width = 3

    def random(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    layers = [
        SimpleNamespace(
            keys=random(1, 2, past, 8),
            values=random(1, 2, past, 8),
            conv_states={0: random(1, 6, width)},
        )
        for _ in range(5)
    ]
    slots = [1, 3, 4]
    engine = PackedHistory(SimpleNamespace(layers=layers), cfg, prompt, capacity, slots)
    history = [torch.stack((layers[i].keys[0], layers[i].values[0])) for i in slots]
    windows = [layers[i].conv_states[0][0].clone() for i in slots]
    # Prime all logical slots. Reuse two abandoned physical positions below.
    schedule = [
        ([0], [0]),
        ([1, 0], [0, 1]),
        ([2, 1, 0], [0, 1, 2]),
        ([0], [1]),
        ([1, 0], [1, 2]),
        ([2, 1, 0], [1, 2, 3]),
    ]
    for rounds, positions in schedule:
        n = len(rounds)
        engine.bind(rounds, positions)
        keys, values = (
            random(n, 1, 2, 8).transpose(1, 2),
            random(n, 1, 2, 8).transpose(1, 2),
        )
        conv = random(n, 1, 6).transpose(1, 2)
        expected_kv, expected_conv = [], []
        length = (
            min(prompt + max(positions) + 1, cfg.sliding_window)
            if sliding
            else prompt + max(positions) + 1
        )
        for j, (slot, pos) in enumerate(zip(rounds, positions)):
            kv = torch.stack((keys[j], values[j]))
            history[slot] = torch.cat([history[slot][:, :, : past + pos], kv], dim=2)
            view = history[slot][:, :, -length:]
            expected_kv.append(
                torch.nn.functional.pad(view, (0, 0, length - view.size(2), 0))
            )
            windows[slot] = torch.cat([windows[slot][:, : width + pos], conv[j]], dim=1)
            expected_conv.append(windows[slot][:, -width - 1 :])
        k, v = engine.update(keys, values, 1)
        assert torch.equal(torch.stack((k, v)), torch.stack(expected_kv, dim=1))
        assert torch.equal(
            engine.update_conv_state(conv, 1, 0, width), torch.stack(expected_conv)
        )
    return len(schedule)


def check_inkling_ops():
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopDynamicShortConvolution,
        Inkling2LoopMessageGate,
        Inkling2LoopShortConvolution,
    )
    from wavefront_inkling_ops import convolve, mix

    checks = []

    def compare(operation, expected, actual):
        assert torch.equal(expected, actual), (
            operation,
            expected.shape,
            expected.dtype,
        )
        checks.append(
            dict(
                operation=operation,
                rows=len(expected),
                dtype=str(expected.dtype),
                matched_elements=expected.numel(),
            )
        )

    channels, width, heads = 1024, 4, 8
    static = Inkling2LoopShortConvolution(channels, width, 0, 0).cuda()
    dynamic = Inkling2LoopDynamicShortConvolution(
        channels, channels, heads, width, 0, 0
    ).to(device="cuda", dtype=torch.bfloat16)
    static.conv1d.weight.normal_()
    dynamic.static_weight.normal_()
    dynamic.weight_proj.weight.normal_(0, 0.04)

    for label, module in (
        ("static convolution", static),
        ("dynamic convolution", dynamic),
    ):
        for n in (1, 3, 4):
            for dtype in (torch.float32, torch.bfloat16):
                bank = torch.randn(4, channels, 23, device="cuda")
                slots = list(reversed(range(n)))
                positions = list(range(3, 3 + n))
                h = torch.randn(n, 1, channels, device="cuda", dtype=dtype)
                y = torch.randn(n, 1, channels, device="cuda", dtype=torch.bfloat16)
                packed = SimpleNamespace(
                    conv={(0, 0): bank.clone()},
                    positions=positions,
                    slots=torch.tensor(slots, device="cuda"),
                )

                # Reconstruct the reference [old window, current token] independently.
                def update(x, *args, **kwargs):
                    return torch.stack(
                        [
                            torch.cat((bank[s, :, p : p + width], v), dim=-1)
                            for s, p, v in zip(slots, positions, x)
                        ]
                    )

                reference = SimpleNamespace(
                    get_conv_state=lambda *args, **kwargs: None,
                    update_conv_state=update,
                )
                compare(
                    label,
                    module(h, y, cache=reference),
                    convolve(module, h, y, packed, 0),
                )
                for row, slot, pos in zip(h, slots, positions):
                    bank[slot, :, pos + width].copy_(row[0])
                assert torch.equal(packed.conv[0, 0], bank)

    config = SimpleNamespace(hidden_size=2304, loop_gate_rank=32, rms_norm_eps=1e-6)
    gate = Inkling2LoopMessageGate(config).cuda()
    gate.down_proj.to(torch.bfloat16)
    for n in (1, 3, 4):
        for count in sorted({n, max(1, n - 1)}):
            h = torch.randn(n, 1, config.hidden_size, device="cuda")
            msg = torch.randn(count, 1, config.hidden_size, device="cuda")
            expected = torch.cat((gate(h[:count], msg), h[count:]))
            compare("message gate", expected, mix(gate, h, msg))
    return checks


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.manual_seed(421307)
    with torch.inference_mode():
        result = dict(
            norms=check_norms(),
            inkling_ops=check_inkling_ops(),
            full_kv_and_conv_steps=check_history(False),
            sliding_kv_and_conv_steps=check_history(True),
        )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
