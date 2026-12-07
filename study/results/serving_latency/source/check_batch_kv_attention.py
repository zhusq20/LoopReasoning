"""Check segmented native batch attention against explicit unpadded FP64 attention."""

import json
from pathlib import Path

import torch

from batch_kv_decode import BatchDecode


@torch.inference_mode()
def main():
    torch.manual_seed(61027)
    torch.cuda.manual_seed_all(61027)
    cache = object.__new__(BatchDecode)
    cache.b, cache.width, cache.cap = 3, 384, 256
    cache.lengths = torch.tensor([269, 352, 384], device="cuda")
    results = []
    for heads, kvheads, dim in (
        (16, 16, 128),
        (55, 55, 96),
        (10, 10, 128),
        (16, 4, 256),
    ):

        def sample(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

        cache.pk, cache.pv = [
            sample(cache.b, kvheads, cache.width, dim) for _ in range(2)
        ]
        cache.gk, cache.gv = [
            sample(cache.b, kvheads, cache.cap, dim) for _ in range(2)
        ]
        # Interleaving tests the strides seen in fused projections.
        q = sample(cache.b, heads + 1, dim)[:, :heads]
        key, value = sample(cache.b, 2 * kvheads, dim).chunk(2, dim=1)
        cache.current = key, value
        for cache.j in (0, 1, 31, 32, 126, 254):
            actual = cache._attend_prepared(0, None, q)
            reference = []
            for b, n in enumerate(cache.lengths.tolist()):
                pairs = []
                for prefix, history, current in (
                    (cache.pk, cache.gk, key),
                    (cache.pv, cache.gv, value),
                ):
                    joined = torch.cat(
                        (
                            prefix[b, :, -n:],
                            history[b, :, : cache.j],
                            current[b, :, None],
                        ),
                        dim=1,
                    )
                    pairs.append(
                        joined.double().repeat_interleave(heads // kvheads, dim=0)
                    )
                keys, values = pairs
                scores = (q[b].double()[:, None] * keys).sum(-1) / dim**0.5
                reference.append((scores.softmax(-1)[:, :, None] * values).sum(1))
            expected = torch.stack(reference)
            torch.testing.assert_close(
                actual.double(), expected, atol=0.001, rtol=0.004
            )
            results.append(
                dict(
                    heads=heads,
                    kv_heads=kvheads,
                    dim=dim,
                    generated_history=cache.j,
                    elements=actual.numel(),
                    max_abs_error=(actual.double() - expected).abs().max().item(),
                )
            )
    path = Path(__file__).resolve().parent / "results/batch_kv/kernel_check.json"
    path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
