"""Check mixed-age KV reads and writes, including poisoned stale slots."""

import json
from pathlib import Path

import torch

from continuous_kv_decode import ContinuousBatch


@torch.inference_mode()
def main():
    torch.manual_seed(61103)
    cache = object.__new__(ContinuousBatch)
    cache.b, cache.width, cache.cap = 3, 384, 128
    lengths, ages = [269, 352, 384], [0, 31, 126]
    cache.ages = torch.tensor(ages, device="cuda")
    cache.lengths = torch.tensor(lengths, device="cuda")
    cache.bucket = 127
    results = []

    def sample(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    for heads, kvheads, dim in [
        (16, 16, 128),
        (55, 55, 96),
        (10, 10, 128),
        (16, 4, 256),
    ]:
        cache.pk, cache.pv = [
            sample(cache.b, kvheads, cache.width, dim) for _ in range(2)
        ]
        cache.gk, cache.gv = [
            sample(cache.b, kvheads, cache.cap, dim) for _ in range(2)
        ]
        for row, (n, age) in enumerate(zip(lengths, ages)):
            for bank in (cache.pk, cache.pv):
                bank[row, :, : cache.width - n].fill_(torch.nan)
            for bank in (cache.gk, cache.gv):
                bank[row, :, age:].fill_(torch.nan)
        q = sample(cache.b, heads + 1, dim)[:, :heads]
        cache.current = sample(cache.b, 2 * kvheads, dim).chunk(2, dim=1)
        expected = []
        packed_ref = torch.zeros(
            2, cache.b, kvheads, cache.seen() + 1, dim, dtype=q.dtype, device="cuda"
        )
        for row, (n, age) in enumerate(zip(lengths, ages)):
            pair = []
            for side, (prefix, history, current) in enumerate(
                zip((cache.pk, cache.pv), (cache.gk, cache.gv), cache.current)
            ):
                joined = torch.cat(
                    (prefix[row, :, -n:], history[row, :, :age], current[row, :, None]),
                    1,
                )
                pair.append(joined.double().repeat_interleave(heads // kvheads, 0))
                packed_ref[side, row, :, -joined.size(1) :] = joined
                left = cache.bucket - age
                packed_ref[side, row, :, left : left + cache.width - n] = torch.nan
            k, v = pair
            probabilities = ((q[row].double()[:, None] * k).sum(-1) / dim**0.5).softmax(
                -1
            )
            expected.append((probabilities[:, :, None] * v).sum(1))
        reference = torch.stack(expected)
        out = cache._attend_prepared(0, None, q).double()
        torch.testing.assert_close(out, reference, atol=0.001, rtol=0.004)
        # The packer copies masked prompt padding verbatim and zeroes extra bucket padding.
        cache.prefix = {0: (cache.pk, cache.pv)}
        for donor in (1, 0):
            cache.route = {0: donor}
            cache.tail = {donor: (cache.gk, cache.gv)}
            before = [b.clone() for b in cache.tail[donor]]
            packed = torch.stack(
                cache.ink_update(0)(*[x[:, :, None] for x in cache.current])
            )
            torch.testing.assert_close(
                packed, packed_ref, atol=0, rtol=0, equal_nan=True
            )
            for i, bank in enumerate(cache.tail[donor]):
                if donor == 0:
                    for row, age in enumerate(ages):
                        before[i][row, :, age] = cache.current[i][row]
                torch.testing.assert_close(
                    bank, before[i], atol=0, rtol=0, equal_nan=True
                )
        results.append(
            dict(
                heads=heads,
                kv_heads=kvheads,
                dim=dim,
                prompt_lengths=lengths,
                output_history_lengths=ages,
                reference_elements=out.numel(),
                max_abs_error=float((out - reference).abs().max()),
                pack_checks=2,
                bank_write_checks=4,
            )
        )
    file = Path(__file__).resolve().parent / "results/continuous_kv/kernel_check.json"
    file.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
