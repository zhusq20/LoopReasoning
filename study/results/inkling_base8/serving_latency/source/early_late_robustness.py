"""Compare precision, random initial states and runs beyond the reference depth on fixed questions."""

import argparse

import numpy as np

from early_late_coverage import MODELS
from early_late_loop_data import rank
from early_late_report import inputs
from score_early_late import ROOT, interval, load, table


def main(dataset):
    micro = [r for r in inputs("eval") if r["micro"]]
    selected = sorted(micro, key=lambda r: rank("micro", r["id"]))[:128]
    rows = [r for r in micro if r["dataset"] == dataset]
    small = [r for r in selected if r["dataset"] == dataset]
    stats = []
    for m in MODELS:
        folder = ROOT / "eval" / m
        for stage, questions in (
            ("alternate", small),
            ("trace_fp32", small),
            ("extended", rows),
        ):
            if not all(
                (folder / s / (r["id"] + ".json.gz")).is_file()
                for r in questions
                for s in (stage, "trace")
            ):
                continue
            normal, repeat = [load(folder / s, questions) for s in ("trace", stage)]
            g = [r["group"] for r in questions]

            def report(metric, values, estimator="mean"):
                stats.append(
                    dict(
                        model=m,
                        condition=stage,
                        metric=metric,
                        estimator=estimator,
                        **interval(values, g, estimator),
                    )
                )

            def final_read(row):
                v = row["readout"]
                return v if "top" in v else v[str(max(map(int, v)))]

            baseline = [final_read(r) for r in normal]
            updated = [final_read(r) for r in repeat]
            report(
                "top_piece_changed",
                [a["top"] != b["top"] for a, b in zip(baseline, updated)],
            )
            report(
                "gold_first_piece_probability_change",
                [
                    b["gold_probability"] - a["gold_probability"]
                    for a, b in zip(baseline, updated)
                ],
            )
            for j, key in ((1, "early"), (-1, "late")):
                if stage == "extended" and j == 1:
                    continue
                a = [r["movement"][j]["absolute"] for r in normal]
                b = [r["movement"][j]["absolute"] for r in repeat]
                report("change_in_" + key + "_step", np.subtract(b, a), "median")
            if stage == "extended" and all("reference_to_double" in r for r in repeat):
                report(
                    "R_to_2R_net_step",
                    [r["reference_to_double"]["absolute"] for r in repeat],
                    "median",
                )
                report(
                    "R_to_2R_net_step_divided_by_R_state",
                    [r["reference_to_double"]["relative"] for r in repeat],
                    "median",
                )
            if stage == "trace_fp32" and all(
                (folder / "intervention_fp32" / (r["id"] + ".json.gz")).is_file()
                and (folder / "intervention" / (r["id"] + ".json.gz")).is_file()
                for r in questions
            ):
                bf, hp = [
                    load(folder / s, questions)
                    for s in ("intervention", "intervention_fp32")
                ]
                for arm in bf[0]["conditions"]:
                    if arm.startswith("zero") or arm == "normal":
                        continue
                    report(
                        "FP32_minus_BF16_H_" + arm,
                        [
                            b["conditions"][arm]["H"] - a["conditions"][arm]["H"]
                            for a, b in zip(bf, hp)
                        ],
                    )
    if stats:
        table(ROOT / "summary" / dataset / "model_robustness.csv", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("2Wiki", "MuSiQue"))
    main(p.parse_args().dataset)
