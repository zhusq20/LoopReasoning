"""Check every committed verifier token against a four-pass greedy reference."""

import torch


def check(build, workload, ticks=220):
    result = {}
    for shared in (False, True):
        spec = build("joint" if shared else "spec", 2)
        # Match the 2B projection shapes to control BF16 GEMM rounding. The
        # comparator performs four sequential loops on known inputs.
        ref = build("shared" if shared else "full", 4)
        for engine in (spec, ref):
            for bank in engine.engine.tail.values():
                for tensor in bank:
                    tensor.fill_(torch.nan)
        items = workload.tune[:4]
        for row, item in enumerate(items[:2]):
            for server in (spec, ref):
                server.admit(row, workload.prompts[item], item)
        committed = spec.tokens.tolist()
        ages = [0, 0]
        verified = rejected = forced = reuses = capped = 0
        for tick in range(ticks):
            for row in range(2):
                reached_cap = ages[row] + 1 == spec.engine.cap
                if not reached_cap and (tick, row) not in ((11, 0), (25, 1)):
                    continue
                capped += int(reached_cap)
                item = items[2 + row]
                first = spec.admit(row, workload.prompts[item], item)
                assert first == ref.admit(row, workload.prompts[item], item)
                for server in (spec, ref):
                    server.engine.tail[next(iter(server.engine.tail))][0][row].fill_(
                        torch.nan
                    )
                committed[row], ages[row] = first, 0
                reuses += 1
            valid = spec.ready.tolist()
            assert spec.engine.ages.tolist() == ages
            ref.tokens[:2].copy_(torch.tensor(committed, device="cuda"))
            ref.engine.ages[:2].copy_(torch.tensor(ages, device="cuda"))
            expected, _ = ref.replay()
            if tick % 7 == 3 and valid[0]:
                spec.guess[0] = (
                    expected[0] + 1
                ) % spec.engine.r.model.config.vocab_size
                forced += 1
            guesses = spec.guess.tolist()
            got, hits = spec.replay()
            for row in range(2):
                if not valid[row]:
                    assert got[row] == -1 and hits[row] == 0
                    continue
                assert got[row] == expected[row], (
                    shared,
                    tick,
                    row,
                    got[row],
                    expected[row],
                )
                assert hits[row] == int(got[row] == guesses[row])
                committed[row] = got[row]
                ages[row] += 1
                verified += 1
                rejected += 1 - hits[row]
        assert (
            verified > 220
            and rejected >= forced > 0
            and reuses == capped + 2
            and capped >= 2
        )
        result["shared" if shared else "full"] = dict(
            verified=verified,
            equal=verified,
            rejected=rejected,
            forced_mismatches=forced,
            replaced_slots=reuses,
            cap_refills=capped,
            ticks=ticks,
        )
    return result
