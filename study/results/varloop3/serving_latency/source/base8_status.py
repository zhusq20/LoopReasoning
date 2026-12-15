"""Keep progress separate from scored results. Can run without a GPU."""

import argparse
import csv
import json
import sqlite3
import time
from pathlib import Path
from score_base8 import BASE, RESULTS, OUT

PHASE = OUT / "phase"


def read(path):
    return json.loads(path.read_text())


def count_rows(path):
    if path.is_file():
        with path.open() as f:
            return len(list(csv.DictReader(f)))
    return 0


def update(work):
    table = []

    def add(figure, title, n, target, path, ready=None):
        done = n == target and (ready is None or ready)
        table.append(
            dict(figure=figure, name=title, n=n, target=target, done=done, path=path)
        )

    for mode, n in (("forward", 20965), ("skip", 6144)):
        src = work / mode / (BASE + ".db")
        if src.exists():
            with sqlite3.connect(src.as_uri() + "?mode=ro", uri=True, timeout=60) as db:
                count = db.execute("SELECT count(*) FROM records").fetchone()[0]
        else:
            count = read(OUT / "grid/status.json")["completed"][mode]
        add(
            "7、15",
            "逐层前向" if mode == "forward" else "逐层跳过",
            count,
            n,
            "grid/status.json",
        )
    add(
        "7、15",
        "逐层统计与普通模型对照",
        int((OUT / "grid/all_shares.csv").is_file()),
        1,
        "grid",
    )
    add(
        "2e、6a–b",
        "自然事实链和配对对照",
        read(RESULTS / f"paired_multihop/{BASE}_run.json")["rows"],
        33344,
        "paired_multihop",
        (OUT / "paired_multihop/cross_checkpoint.csv").exists(),
    )
    add(
        "4、5",
        "128 轮轨迹",
        len(list((RESULTS / "loop128_distance/prompts").glob(f"{BASE}_*.csv"))),
        16,
        "distance128.csv",
    )
    add(
        "4、5",
        "自然生成与重放",
        count_rows(OUT / "generations.csv"),
        48,
        "profile_check.csv",
        (
            RESULTS
            / f"natural_profile/mean_trajectories/movement_pca/coordinates/{BASE}.npz"
        ).exists(),
    )
    add(
        "8",
        "续训检查点",
        count_rows(PHASE / "checkpoints.csv"),
        14,
        "phase/checkpoints.csv",
    )
    add("8", "逐轮损失", len(list(PHASE.glob("outputs_*.npz"))), 16, "phase/losses.csv")
    add(
        "8",
        "64 轮状态和门值",
        len(list((PHASE / "parts").glob("*/*.npz"))),
        16 * 32,
        "phase/summary.csv",
        len(list(PHASE.glob("states_*.npz"))) == 16,
    )
    add(
        "2a、表 3",
        "查表探针",
        len(list((RESULTS / BASE / "probe_bank").glob("group_*.npz"))) * 8,
        3000,
        "probes.csv",
        count_rows(OUT / "probes.csv") == 45,
    )
    for suite, goal in [("fresh", 5000), ("twelve", 500)]:
        parts = list((OUT / "lookup" / suite).glob("*.jsonl"))
        finished = sum(p.read_bytes().count(b"\n") for p in parts)
        add(
            "2c",
            "一至十跳查表" if suite == "fresh" else "十二跳扩展",
            finished,
            goal,
            "lookup",
        )
    add(
        "2b",
        "原审稿完整数值候选",
        int((RESULTS / "review2/inkling_base/base_beam.json.gz").exists()) * 714,
        714,
        "../review2/inkling_base/candidate_summary.csv",
    )
    add(
        "2d、表 2",
        "按 12 个深度写出数值",
        count_rows(OUT / "math_depth.csv"),
        12,
        "math_depth.csv",
    )
    add(
        "2d、表 2",
        "与审稿读出方式对齐",
        count_rows(OUT / "matched_math/summary.csv"),
        12,
        "matched_math",
    )
    add("3a", "主体替换条件", count_rows(OUT / "spans.csv"), 9, "subject")
    add(
        "3b", "桥接向量和文字对照", count_rows(OUT / "transfer.csv"), 12, "transfer.csv"
    )
    add(
        "6c–d",
        "输出层前后状态和分布",
        count_rows(OUT / "coda_correlations.csv"),
        18,
        "coda_correlations.csv",
    )
    add(
        "10",
        "草稿和等长句点",
        sum(len(read(p)["rows"]) for p in (OUT / "budget").glob("depth_*.json")),
        3840,
        "budget",
        (OUT / "budget/summary.csv").exists(),
    )
    add(
        "11a",
        "给定答案与解析的位置",
        int((OUT / "positions.csv").exists()) * 264,
        264,
        "positions.csv",
        (OUT / "position_checks.csv").exists(),
    )
    add(
        "11c",
        "缓存共享",
        count_rows(RESULTS / f"kv_rounds/{BASE}/item_scores.csv"),
        512,
        f"../kv_rounds/{BASE}/summary.json",
    )
    add(
        "11d–f",
        "独占 GPU 吞吐和质量",
        len(list((OUT / "serving_budget" / BASE).glob("*GiB/result-*.json"))),
        12,
        "serving_budget",
        count_rows(OUT / "serving_budget/summary.csv") == 12,
    )
    arm_dir = OUT / "serving_latency/measurements" / BASE
    plan = arm_dir / "grid.json"
    points = [
        arm_dir / f"point-{method}-{batch}.json"
        for method, sizes in (read(plan) if plan.exists() else {}).items()
        for batch in sizes
    ]
    add(
        "11b",
        "不同并发数下每个输出 token 的耗时",
        sum(p.exists() for p in points),
        len(points) or 1,
        "serving_latency",
        (arm_dir / "done.json").exists()
        and (OUT / "serving_latency/metrics.csv").exists()
        and (OUT / "serving_latency/paired.csv").exists(),
    )
    date = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    failures = {
        p.stem: p.read_text().strip()
        for p in work.glob("*.exit")
        if p.stem not in {"skip", "skip2", "skipcheck", "status"}
        and p.read_text().strip() not in {"0", ""}
    }
    result = dict(
        model=BASE,
        updated=date,
        records=table,
        errors=failures,
        latency_points=len(list(arm_dir.glob("point-*.json"))),
        complete=all(t["done"] for t in table) and not failures,
    )
    path = OUT / "status.json"
    path.with_suffix(".tmp").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    path.with_suffix(".tmp").replace(path)
    notes = [
        "# Inkling 2 Mini Base 实验进度",
        "",
        date
        + " 更新。图 10 的计算成本只用 FLOPs。图 11 的测点数会随显存上限校准而调整，完成状态包含评分。逐层实验须先收齐前向与跳过记录，再做对照。",
        "",
        "| 图表 | 项目 | 进度 | 状态 |",
        "|---|---|---:|---|",
    ]
    for row in table:
        target = OUT / row["path"]
        label = f"[{row['name']}]({row['path']})" if target.exists() else row["name"]
        status = "完成" if row["done"] else "未完成"
        notes.append(
            f"| {row['figure']} | {label} | {row['n']:,} / {row['target']:,} | {status} |"
        )
    if failures:
        notes.extend(["", "需核查退出记录的任务有 " + "、".join(failures) + "。"])
    (OUT / "progress_zh.md").write_text("\n".join(notes) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    prev = None
    while True:
        n = len(list(PHASE.glob("states_*.npz")))
        if n and n != prev:
            from base8_phase_summary import summarize

            summarize()
            prev = n
        data = update(args.work.resolve())
        print(
            data["updated"],
            sum(r["done"] for r in data["records"]),
            data["errors"],
            flush=True,
        )
        if not args.wait or data["complete"]:
            break
        time.sleep(120)
