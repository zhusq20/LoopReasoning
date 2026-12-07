"""Search live slot counts under a hard memory budget with an always-full queue."""

import random


def output_rate(row):
    return row["tokens"] / row["seconds"]


def search(arm, workload, measure, budget_bytes, seeds):
    probe = measure(arm, 1, [], f"probe-{arm}", calibration=True)
    if not probe["feasible"]:
        return dict(status="one-slot OOM", reason=probe.get("reason", "over budget"))

    sampled = {}

    def time_size(batch):
        batch = max(1, batch)
        if batch not in sampled:
            sampled[batch] = measure(arm, batch, workload.tune, f"search-{arm}-{batch}")
        return sampled[batch]["feasible"]

    # The one-slot footprint includes checkpoint loading, which can substantially
    # overestimate the fixed live cost. Use the estimate only as a starting point.
    estimate = max(1, 1 + (budget_bytes - probe["peak_bytes"]) // probe["slot_bytes"])
    high = estimate
    low = 0

    def fits(batch):
        row = measure(arm, batch, [], f"capacity-{arm}-{batch}", calibration=True)
        return row["feasible"]

    while fits(high):
        low, high = high, 2 * high
    # Approach the upper boundary to within two percent (one slot for small batches).
    while high - low > max(1, low // 50):
        middle = (low + high) // 2
        if fits(middle):
            low = middle
        else:
            high = middle
    if not low:
        return dict(status="one-slot OOM", reason="one-slot stream exceeds budget")

    # A live replacement can need more memory than the probe. In that case
    # refine the boundary using real streams and retain every feasible timing.
    if not time_size(low):
        high, low = low, 0
        while high - low > max(1, low // 50):
            middle = (low + high) // 2
            if time_size(middle):
                low = middle
            else:
                high = middle
        if not low:
            return dict(status="one-slot OOM", reason="one-slot stream exceeds budget")

    # Sample the interior on a geometric grid. Include one and the old operating
    # boundary so the old ceiling can be crossed in either direction.
    batch = low
    while batch > 1:
        batch = max(1, batch // 2)
        time_size(batch)
    if low >= 48:
        time_size(48)
    best = max(
        (b for b in sampled if sampled[b]["feasible"]),
        key=lambda b: output_rate(sampled[b]),
    )
    grid = sorted(b for b in sampled if sampled[b]["feasible"])
    index = grid.index(best)
    for neighbor in grid[max(0, index - 1) : index + 2]:
        time_size((neighbor + best) // 2)

    ranked = sorted(
        (r for r in sampled.values() if r["feasible"]), key=output_rate, reverse=True
    )
    for candidate in ranked:
        batch = candidate["batch"]
        runs = []
        for rep, seed in enumerate(seeds):
            order = random.Random(seed).sample(workload.held, len(workload.held))
            row = measure(arm, batch, order, f"confirm-{arm}-{batch}-{rep}")
            if not row["feasible"]:
                break
            runs.append(row)
        if len(runs) == len(seeds):
            return dict(
                status="measured",
                batch=batch,
                search_tokens_s=output_rate(candidate),
                confirmed_tokens_s=sum(r["tokens"] for r in runs)
                / sum(r["seconds"] for r in runs),
                samples=len(sampled),
                largest_tested_feasible=low,
                first_larger_failure=high,
            )
    return dict(
        status="confirmation OOM", reason="no candidate fit all held-out orders"
    )
