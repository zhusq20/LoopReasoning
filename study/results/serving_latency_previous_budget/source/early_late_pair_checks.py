"""Pair doses, direction controls, subgroup estimates and the high-precision sensitivity check."""

import json

import numpy as np

from early_late_report import inputs
from score_early_late import ROOT, interval, load, table
from early_late_loop_data import rank


def main():
    data = inputs("eval")
    wiki = {r["group"] for r in data if r["dataset"] == "2Wiki"}
    micro = [r for r in data if r["micro"]]
    high_ids = {
        r["id"] for r in sorted(micro, key=lambda r: rank("micro", r["id"]))[:128]
    }
    for ds in ("2Wiki", "MuSiQue"):
        dest = ROOT / "summary" / ds
        rows = [r for r in micro if r["dataset"] == ds]
        groups = np.array([r["group"] for r in rows])
        selected = [r for r in rows if r["id"] in high_ids]
        precision = []
        strata = []
        orientation = []
        pair = {}
        for m in ("ouro", "d112"):
            path = ROOT / "eval" / m
            vals = load(path / "intervention", rows)
            high = load(path / "intervention_fp32", selected)
            hightrace = load(path / "trace_fp32", selected)
            lowtrace = load(path / "trace", selected)
            low = {r["id"]: r for r in vals}

            def hd(v):
                c = v["conditions"]
                return c["equal_L"]["H"] - c["equal_E"]["H"]

            pair[m] = np.array(list(map(hd, vals)))
            whitespace_path = ROOT / "summary" / ("whitespace_" + m + ".json")
            if whitespace_path.exists():
                blank = set(json.loads(whitespace_path.read_text()))
                trimmed = []
                for v in vals:
                    first = next(
                        i for i, tok in enumerate(v["answer_ids"]) if tok not in blank
                    )
                    cond = v["conditions"]
                    trimmed.append(
                        np.mean(cond["equal_E"]["logprobs"][first:])
                        - np.mean(cond["equal_L"]["logprobs"][first:])
                    )
                pair[m + "_text"] = np.asarray(trimmed)
            for k in ("equal_E", "equal_L", "swap_E", "swap_L", "half_E", "half_L"):
                c = [r["conditions"][k] for r in vals]
                meaningful = sum(v["actual_write"] > 0 for v in c)
                precision.append(
                    dict(
                        model=m,
                        condition=k,
                        n=len(vals),
                        nonzero_dose=sum(v["requested_write"] > 0 for v in c),
                        nonzero_write=meaningful,
                        rounding_null=sum(
                            v["requested_write"] > 0 and v["actual_write"] == 0
                            for v in c
                        ),
                        fp32_n=len(high),
                        fp32_abs_H_difference_median=np.median(
                            [
                                abs(
                                    h["conditions"][k]["H"]
                                    - low[h["id"]]["conditions"][k]["H"]
                                )
                                for h in high
                            ]
                        ),
                        fp32_step_E_median=np.median(
                            [r["movement"][1]["absolute"] for r in hightrace]
                        ),
                        bf16_step_E_median=np.median(
                            [r["movement"][1]["absolute"] for r in lowtrace]
                        ),
                        fp32_top1_changes=sum(
                            a["readout"]["112"]["top"] != b["readout"]["112"]["top"]
                            for a, b in zip(hightrace, lowtrace)
                        ),
                    )
                )
            for arm in ("E", "L"):
                difference = [
                    r["conditions"]["equal_" + arm]["H"]
                    - r["conditions"]["swap_" + arm]["H"]
                    for r in vals
                ]
                orientation.append(
                    dict(
                        model=m,
                        metric="own_minus_swapped_" + arm,
                        **interval(difference, groups),
                    )
                )
            margins = np.array(
                [r["conditions"]["normal"]["first_prompt_only"]["margin"] for r in vals]
            )
            for k, mask in [
                ("all", np.ones(len(vals), bool)),
                ("tied", margins == 0),
                (
                    "positive_below_median",
                    (margins > 0) & (margins <= np.median(margins)),
                ),
                ("above_median", margins > np.median(margins)),
            ]:
                strata.append(
                    dict(
                        model=m,
                        group=k,
                        metric="H_L_minus_H_E",
                        **interval(pair[m][mask], groups[mask]),
                    )
                )
            # When full greedy answers exist, stratify by normal-answer correctness.
            files = [path / "answers" / (r["id"] + ".json.gz") for r in rows]
            if all(p.exists() for p in files):
                ans = load(path / "answers", rows)
                correct = np.array([v["answers"]["depth_112"]["em"] for v in ans])
                for k, mask in (
                    ("normal_correct", correct),
                    ("normal_wrong", ~correct),
                ):
                    strata.append(
                        dict(
                            model=m,
                            group=k,
                            metric="H_L_minus_H_E",
                            **interval(pair[m][mask], groups[mask]),
                        )
                    )
            pair[m + "_fp32"] = np.array(list(map(hd, high)))
        high_groups = [r["group"] for r in selected]
        higher = pair["ouro_fp32"] - pair["d112_fp32"]
        mask = np.array([r["id"] in high_ids for r in rows])
        diff = pair["ouro"] - pair["d112"]
        if "ouro_text" in pair and "d112_text" in pair:
            strata.append(
                dict(
                    model="ouro_minus_d112",
                    group="omit_separate_leading_whitespace",
                    metric="primary",
                    **interval(pair["ouro_text"] - pair["d112_text"], groups),
                )
            )
        for tag, a, g in (
            ("high_precision", higher, high_groups),
            ("same_questions_BF16", diff[mask], high_groups),
            ("FP32_minus_BF16", higher - diff[mask], high_groups),
        ):
            strata.append(
                dict(
                    model="ouro_minus_d112",
                    group=tag,
                    metric="primary",
                    **interval(a, g),
                )
            )
        if ds == "MuSiQue":
            keep = np.array([g not in wiki for g in groups])
            strata.append(
                dict(
                    model="ouro_minus_d112",
                    group="bridge_absent_from_2Wiki",
                    metric="primary",
                    **interval(diff[keep], groups[keep]),
                )
            )
        table(dest / "precision.csv", precision)
        table(dest / "direction.csv", orientation)
        table(dest / "subgroups.csv", strata)


if __name__ == "__main__":
    main()
