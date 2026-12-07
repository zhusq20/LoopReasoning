"""Select concurrency exclusively on calibration requests under a memory cap."""

import random


def rate(row):
    return row["tokens"] / row["seconds"]


def select(arm, workload, measure, budget_bytes, tune_seed):
    probe = measure(arm, 1, [], f"probe-{arm}", calibration=True)
    if not probe["feasible"]:
        return dict(status="one-slot OOM")
    estimate = max(1, 1 + (budget_bytes - probe["peak_bytes"]) // probe["slot_bytes"])
    low, high = 0, estimate
    def fits(b):
        return measure(arm, b, [], f"capacity-{arm}-{b}", calibration=True)["feasible"]
    while fits(high):
        low, high = high, high * 2
    while high - low > max(1, low // 50):
        b = (low + high) // 2
        if fits(b):
            low = b
        else:
            high = b
    if low == 0:
        return dict(status="one-slot OOM")
    samples = {}
    first_order = random.Random(tune_seed).sample(workload.tune, len(workload.tune))
    second_order = random.Random(tune_seed + 1).sample(workload.tune, len(workload.tune))
    def sample(b):
        b = max(1, int(b))
        if b not in samples:
            samples[b] = measure(arm, b, first_order, f"search-{arm}-{b}")
        return samples[b]["feasible"]
    if not sample(low):
        high, low = low, 0
        while high - low > max(1, low // 50):
            b = (low + high) // 2
            if sample(b):
                low = b
            else:
                high = b
        if low == 0:
            return dict(status="one-slot OOM")
    sample(low)
    b = low
    while b > 1:
        b = max(1, b // 2)
        sample(b)
    if low >= 48:
        sample(48)
    # Refine both sides of the fastest observed point twice. Keep all points.
    for _ in range(2):
        grid = sorted(b for b, r in samples.items() if r["feasible"])
        best = max(grid, key=lambda b: rate(samples[b]))
        i = grid.index(best)
        neighbors = grid[max(0, i - 1):i + 2]
        for neighbor in neighbors:
            sample((best + neighbor) // 2)
    ranked = sorted((r for r in samples.values() if r["feasible"]), key=rate, reverse=True)
    finalists = []
    for candidate in ranked[:3]:
        b = candidate["batch"]
        repeat = measure(arm, b, second_order, f"retune-{arm}-{b}")
        if repeat["feasible"]:
            pooled = (candidate["tokens"] + repeat["tokens"]) / (candidate["seconds"] + repeat["seconds"])
            finalists.append(dict(batch=b, calibration_tokens_s=pooled))
    if not finalists:
        return dict(status="calibration OOM")
    finalists.sort(key=lambda r: r["calibration_tokens_s"], reverse=True)
    return dict(status="selected", **finalists[0], finalists=finalists,
                largest_tested_feasible=low, first_larger_failure=high,
                sampled_batches=sorted(samples))
