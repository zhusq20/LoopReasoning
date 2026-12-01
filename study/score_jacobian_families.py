"""Summarize paired full-prefix Jacobian checks. All medians are across questions."""

import csv
import json
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parent / "results/loop_jacobian/families"


def save(name, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    records = {}
    for path in sorted(OUT.glob("*_*.json")):
        record = json.loads(path.read_text())
        records.setdefault(record["model"], []).append(record)
    assert set(records) == {
        "dory1.0-4b-bf16",
        "parcae-770m",
        "inkling-2-mini",
        "tml-d24-varloop-research",
    }
    expected_items = {f"{task}-{i}" for task in ("arc", "gsm") for i in range(8)}
    depth_summary, cross_summary = [], []
    for model, items in records.items():
        assert (
            len(items) == len(expected_items) and {item["item"] for item in items} == expected_items
        )
        assert all(item["rows"].keys() == items[0]["rows"].keys() for item in items)
        reference = {}
        if model in ("inkling-2-mini", "tml-d24-varloop-research"):
            other = OUT.parent.parent / "real_loop_paths" / f"{model}.json"
            reference = {r["id"]: r for r in json.loads(other.read_text()) if r["arm"] == "native"}
            assert all(item["ids"] == reference[item["item"]]["ids"] for item in items)
        for depth in sorted(items[0]["rows"], key=int):
            rows = [item["rows"][depth] for item in items]
            row = dict(model=model, start_round=int(depth), questions=len(rows))
            if model in ("dory1.0-4b-bf16", "parcae-770m") and int(depth) == 30:
                doubles = [
                    json.loads((OUT / "precision" / f"{model}_{item['item']}.json").read_text())[
                        "30"
                    ]
                    for item in items
                ]
                row["fp64_output_relative_step"] = median(r["output_over_state"] for r in doubles)
                row["fp64_actual_gain"] = median(r["actual_gain"] for r in doubles)
                row["fp64_integral8_error"] = median(r["8"]["relative_error"] for r in doubles)
            for key in (
                "input_relative_step",
                "output_relative_step",
                "actual_gain",
                "local_gain",
                "native_update_error",
                "native_abs_error_over_state",
                "switch_over_actual",
                "abs_error16_over_state",
            ):
                if key in rows[0]:
                    row[key] = median(r[key] for r in rows)
            random = [median(r["random_gains"]) for r in rows]
            row.update(
                random_gain=median(random),
                actual_gain_below_one=sum(r["actual_gain"] < 1 for r in rows),
                local_natural_above_random=sum(r["local_gain"] > g for r, g in zip(rows, random)),
            )
            for key in (
                "local",
                "integral4",
                "integral8",
                "integral16",
                "frozen_integral8",
                "frozen_plus_switch",
                "frozen_left_identity",
            ):
                if key in rows[0]:
                    errors = [r[key]["relative_error"] for r in rows]
                    row[key + "_error"] = median(errors)
                    row[key + "_error_under_0p1pct"] = sum(e < 1e-3 for e in errors)
            if "route_sets_total" in rows[0]:
                row["bf16_output_relative_step"] = median(
                    reference[item["item"]]["movement"][str(int(depth) + 2)][0] for item in items
                )
                row["fraction_layer_positions_changing_experts"] = median(
                    r["route_sets_changed"] / r["route_sets_total"] for r in rows
                )
                row["questions_changing_experts"] = sum(r["route_sets_changed"] > 0 for r in rows)
            depth_summary.append(row)
        early, late = items[0]["cross_depth_rounds"]
        for t, s in ((early, early), (early, late), (late, early), (late, late)):
            pairs = [item["cross_depth"] for item in items]
            vals = [p[f"{t},{s}"] for p in pairs]
            entry = dict(
                model=model,
                state_round=t,
                direction_from_round=s,
                questions=len(vals),
                local_gain=median(v["local_gain"] for v in vals),
                finite_gain=median(v["finite_gain"] for v in vals),
                finite_vs_local_error=median(v["finite_vs_local"]["relative_error"] for v in vals),
            )
            for key in ("local_gain", "finite_gain"):
                entry[key + "_late_direction_above_early_at_this_state"] = sum(
                    p[f"{t},{late}"][key] > p[f"{t},{early}"][key] for p in pairs
                )
                entry[key + "_late_state_above_early_for_this_direction"] = sum(
                    p[f"{late},{s}"][key] > p[f"{early},{s}"][key] for p in pairs
                )
            cross_summary.append(entry)
    save("by_depth.csv", depth_summary)
    save("by_state_and_direction.csv", cross_summary)


if __name__ == "__main__":
    summarize()
