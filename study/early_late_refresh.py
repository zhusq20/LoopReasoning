"""Refresh coverage and publish complete model-by-dataset tables as the question workers finish."""

import argparse
import os
import time
import traceback
from datetime import datetime, timezone

from early_late_behavior_stats import main as behavior
from early_late_coverage import MODELS, ROOT, refresh
from early_late_cross_models import main as comparisons
from early_late_family_figures import draw
from early_late_report import inputs, probes
from early_late_position_stats import main as position_stats
from early_late_robustness import main as robustness


def complete(row):
    seed = row["model"] in ("huginn", "huginn-0125", "parcae-770m")
    loop = row["model"] not in ("d28", "d112")
    return (
        row["trajectory_done"] == row["answers_done"] == row["reference_done"] == 4616
        and row["text_positions_done"] == 4616
        and row["intervention_done"] == 1536
        and row["train_done"] == 4096
        and row["validation_done"] == 512
        and row["reverse_done"] == row["no_question_done"] == 3297
        and row["fp32_trajectory_done"] == row["fp32_intervention_done"] == 128
        and row["probe_conditions_done"] == 16
        and (not loop or row["extended_done"] == 1536)
        and (not seed or row["alternate_seed_done"] == 128)
    )


def status(rows):
    lines = [
        "# 逐题运行进度",
        "",
        "更新时间 "
        + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        + "。数据来自各题成功写出的完成记录。",
        "",
        "| 权重 | 正常轨迹 / 4,616 | 完整作答 / 4,616 | 标准答案干预 / 1,536 | 正确前缀回放 / 4,616 | 已拟合读出条件 / 16 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            "| {model} | {trajectory_done:,} | {answers_done:,} | {intervention_done:,} | {reference_done:,} | {probe_conditions_done} |".format(
                **r
            )
        )
    lines.extend(
        [
            "",
            "完整作答计数要求同题所有预定深度和适用干预条件均已结束。16 个读出条件为四种目标各自的正常、段落逆序、移除问题和打乱训练标签四项。",
            "",
            "[逐项覆盖，含高精度和延长运行](coverage.csv) · [主实验报告](README.md)",
            "",
        ]
    )
    tmp = ROOT / ("STATUS." + str(os.getpid()) + ".tmp")
    tmp.write_text("\n".join(lines))
    tmp.replace(ROOT / "STATUS.md")


def run(previous):
    rows = refresh()
    status(rows)
    questions = inputs("eval")
    finished = all(complete(row) for row in rows)
    fitted = tuple(r["model"] for r in rows if r["probe_conditions_done"] == 16)
    for ds in ("2Wiki", "MuSiQue", "GSM8K"):
        q = [r for r in questions if r["dataset"] == ds]
        ids = {r["id"] for r in q}
        micro = {r["id"] for r in q if r["micro"]}
        states = {}
        for stage, required in (
            ("trace", ids),
            ("intervention", micro),
            ("answers", ids),
            ("reference", ids),
            ("text_positions", ids),
        ):
            states[stage] = tuple(
                m
                for m in MODELS
                if required
                and required
                <= {p.name[:-8] for p in (ROOT / "eval" / m / stage).glob("*.json.gz")}
            )

        def update(name, signature, function):
            key = (ds, name)
            if previous.get(key) != signature:
                function()
                previous[key] = signature

        update(
            "comparisons",
            (states["trace"], states["intervention"]),
            lambda: comparisons(ds, True),
        )
        update("figures", states["trace"], lambda: draw(ds))
        update("text_positions", states["text_positions"], lambda: position_stats(ds))
        update(
            "behavior",
            (states["answers"], states["reference"], finished),
            lambda: behavior(ds),
        )
        if micro:
            flags = tuple(
                (
                    r["model"],
                    r["extended_done"] == 1536,
                    r["alternate_seed_done"] == 128,
                    r["fp32_intervention_done"] == 128,
                )
                for r in rows
            )
            update("robustness", (flags, finished), lambda: robustness(ds))
            if fitted:
                update("probes", fitted, lambda: probes(ds, fitted, "model_readout"))
    return finished


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--watch",
        type=int,
        metavar="SECONDS",
        help="Keep refreshing on this interval until every planned stage finishes.",
    )
    args = parser.parse_args()
    signatures = {}
    while True:
        try:
            if run(signatures) or not args.watch:
                break
        except Exception:
            if not args.watch:
                raise
            traceback.print_exc()
        time.sleep(args.watch)
