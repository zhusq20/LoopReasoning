"""Summarize the paired prompt-level checks of the loop update identity."""

import csv
import json
import math
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent / "results/loop_jacobian"
MODELS = ("huginn-0125", "ouro-2.6b")
DEPTHS = (1, 3, 8, 30)


def summarize(name, fixed_grid=False):
    folder = BASE / "fixed_grid" if fixed_grid else BASE
    indices = range(4, 6) if fixed_grid else range(4)
    items = [f"{task}-{i}" for task in ("arc", "gsm") for i in indices]
    records = []
    for item in items:
        obj = json.loads((folder / f"{name}_{item}.json").read_text())
        assert (obj["model"], obj["item"]) == (name, item)
        assert set(obj["results"]) == set(map(str, DEPTHS))
        records.append(obj["results"])
    for t in DEPTHS:
        rows = [r[str(t)] for r in records]
        orders = [max(map(int, row["quadrature"])) for row in rows]
        best = [row["quadrature"][str(k)] for row, k in zip(rows, orders, strict=True)]
        errors = [q["relative_vector_error"] for q in best]
        assert all(math.isfinite(x) for x in errors)
        shared_orders = set.intersection(*(set(r["quadrature"]) for r in rows))
        fixed_order_errors = {
            f"order{k}_error_median": (
                median(r["quadrature"][str(k)]["relative_vector_error"] for r in rows)
                if str(k) in shared_orders
                else None
            )
            for k in (2, 4, 8)
        }
        yield dict(
            model=name,
            sample="fixed_grid_holdout" if fixed_grid else "adaptive_pilot",
            input_round=t,
            n=len(rows),
            input_step_relative_median=median(r["input_step_relative_to_state"] for r in rows),
            actual_gain_median=median(r["observed_gain"] for r in rows),
            actual_shorten_count=sum(r["observed_gain"] < 1 for r in rows),
            start_gain_median=median(r["start_jvp_gain"] for r in rows),
            random_gain_median=median(r["start_random_direction_gain"] for r in rows),
            start_error_median=median(r["start_jvp"]["relative_vector_error"] for r in rows),
            start_cosine_median=median(r["start_jvp"]["cosine"] for r in rows),
            copy_error_median=median(
                r["copy_previous_step"]["relative_vector_error"] for r in rows
            ),
            midpoint_error_median=median(r["midpoint"]["relative_vector_error"] for r in rows),
            **fixed_order_errors,
            final_error_median=median(errors),
            final_error_max=max(errors),
            final_cosine_min=min(q["cosine"] for q in best),
            min_order=min(orders),
            max_order=max(orders),
            within_1e_3=sum(e < 1e-3 for e in errors),
            max_native_endpoint_error=max(r["native_endpoint_error"] for r in rows),
            max_native_update_error=max(r["native_update_error"] for r in rows),
            max_midpoint_fd_error=max(r["midpoint_finite_difference_error"] for r in rows),
        )


if __name__ == "__main__":
    table = [row for fixed in (False, True) for model in MODELS for row in summarize(model, fixed)]
    out = BASE / "summary.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, table[0])
        writer.writeheader()
        writer.writerows(table)
