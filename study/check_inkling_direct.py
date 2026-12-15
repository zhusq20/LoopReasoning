"""Compare direct reads to the packed reference, including recycled rows and rejected guesses."""

import json
from copy import copy
from types import SimpleNamespace

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    eager_attention_forward,
)

from continuous_kv_decode import ContinuousBatch
from inkling_continuous_stages import VisitCache
from inkling_direct import attend


@torch.inference_mode()
def check(batch, width, cap, mode):
    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    heads, dim, repeats = 8, 128, 3
    n = 2 * batch
    q = rand(n, heads * repeats, 1, dim)
    k, v = rand(2, n, heads, 1, 2 * dim)[..., ::2]
    main = ContinuousBatch.__new__(ContinuousBatch)
    main.b, main.width, main.cap, main.bucket = batch, width, cap, cap - 1
    main.prefix = {i: rand(2, batch, heads, width, dim).unbind() for i in [0, 1]}
    main.route = {0: 0, 1: 1 if mode == "independent" else 0}
    main.ink_pack_max_bytes = 0
    main.ink_repeats = {0: repeats, 1: repeats}
    main.rows = torch.arange(batch, device="cuda")
    main.ages = torch.randint(0, cap - 1, (batch,), device="cuda")
    main.ages[:2] = torch.tensor([0, cap - 2], device="cuda")
    main.tail = {
        i: rand(2, batch, heads, cap, dim).unbind() for i in set(main.route.values())
    }
    draft = copy(main)
    draft.ages = main.ages + (main.rows % 3 != 2)
    cache = VisitCache.__new__(VisitCache)
    cache.engine = main
    cache.visits = [(main, 0), (draft, 0 if mode == "suffix" else 1)]
    for bank, pair in main.tail.items():
        ages = draft.ages if bank == 1 else main.ages
        for row, age in enumerate(ages.tolist()):
            for tensor in pair:
                tensor[row, :, age:].fill_(torch.nan)
    original = {i: [t.clone() for t in pair] for i, pair in main.tail.items()}
    bias = rand(n, heads * repeats, 1, width + cap)
    sink = rand(n, heads * repeats, 1, 1)
    positions = torch.cat((main.ages, draft.ages)) + width
    mask = q.new_zeros(n, 1, 1, width + cap)
    mask.masked_fill_(
        torch.arange(width + cap, device="cuda")
        < cap - 1 - positions[:, None, None, None] + width,
        -torch.inf,
    )
    args = dict(attention_mask=mask, scaling=dim**-0.5, position_bias=bias, sinks=sink)
    module = SimpleNamespace(num_key_value_groups=1, training=False)
    pk, pv = cache.update(k, v, 0)
    expected = eager_attention_forward(module, q, pk, pv, **args)
    updates = {i: [t.clone() for t in pair] for i, pair in main.tail.items()}
    for i, pair in main.tail.items():
        for tensor, initial in zip(pair, original[i]):
            tensor.copy_(initial)
    module.num_key_value_groups = repeats
    main.ink_direct = True
    got = attend(module, q, *cache.update(k, v, 0), **args)
    for actual, ref in zip(got, expected):
        assert torch.isfinite(ref).all()
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    for i, pair in main.tail.items():
        for actual, ref in zip(pair, updates[i]):
            torch.testing.assert_close(actual, ref, rtol=0, atol=0, equal_nan=True)
    return dict(batch=batch, width=width, cap=cap, mode=mode, exact=True)


if __name__ == "__main__":
    torch.manual_seed(61207)
    cases = [
        check(*shape, mode)
        for shape in ((3, 7, 9), (3, 448, 32), (64, 448, 256))
        for mode in ("independent", "shared", "suffix")
    ]
    print(json.dumps(cases, indent=2))
