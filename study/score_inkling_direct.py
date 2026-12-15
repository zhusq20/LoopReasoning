"""Audit the paired serving windows and independent full-answer replays."""

import argparse
import csv
import json
import random
from pathlib import Path

from serving_peak_protocol import ROOT, digest, read, write


DEST = ROOT / "results/inkling_direct"
PRIOR = ROOT / "results/varloop3/serving_budget"
VAR = "tml-d24-varloop-research"


def save_csv(dest, name, rows):
    with (dest / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(dest):
    manifest = read(PRIOR / "protocol.json")
    order = random.Random(manifest["seeds"][0]).sample(manifest["held"], 512)
    summary, matched, checks = [], [], {}
    runs = {}
    for path in sorted((dest / "raw").glob("*/*GiB/*.json")):
        row = read(path)
        if row.get("status") == "OOM":
            continue
        repeat = int(path.stem.split("-")[-1])
        expected = random.Random(manifest["seeds"][repeat]).sample(
            manifest["held"], 512
        )
        assert row["order"] == expected and row["protocol"] == digest(manifest)
        assert not row["gpu_activity"]["foreign_samples"]
        assert row["seconds"] >= 60 and row["ticks"] >= 128
        assert row["peak_bytes"] <= row["budget_GiB"] * 2**30
        assert row["tokens"] == (
            sum(x["length"] for x in row["completions"])
            + sum(x[1] for x in row["end_slots"])
            - sum(x[1] for x in row["start_slots"])
        )
        assert row["tokens_s"] == row["tokens"] / row["seconds"]
        assert (row["kv_pack_max_bytes"] == 0) == (row["backend"] == "direct")
        model, budget, arm, b = [
            row[x] for x in ("model", "budget_GiB", "arm", "batch")
        ]
        key = (model, budget, arm, b, repeat)
        runs.setdefault(key, {})[row["backend"]] = row
        summary.append(
            dict(
                model=model,
                budget_GiB=budget,
                arm=arm,
                batch=b,
                repeat=repeat,
                backend=row["backend"],
                tokens_s=round(row["tokens_s"], 3),
                requests_s=round(row["requests"] / row["seconds"], 4),
                peak_GiB=round(row["peak_bytes"] / 2**30, 4),
                persistent_KV_MiB_per_request=row["slot_bytes"] / 2**20,
                packed_KV_MiB=row["kv_pack_max_bytes"] / 2**20,
                tokens=row["tokens"],
                seconds=round(row["seconds"], 4),
                accepted=row["accepted"],
                proposed=row["proposed"],
                source=str(path.relative_to(dest)),
            )
        )
    for key, pair in sorted(runs.items()):
        if set(pair) != {"packed", "direct"}:
            continue
        model, budget, arm, batch, repeat = key
        old, new = pair["packed"], pair["direct"]
        assert old["gpu"] == new["gpu"] and old["slot_bytes"] == new["slot_bytes"]
        n = min(len(old["completions"]), len(new["completions"]))
        assert old["start_slots"] == new["start_slots"]
        same = sum(x == y for x, y in zip(old["completions"], new["completions"]))
        matched.append(
            dict(
                model=model,
                budget_GiB=budget,
                arm=arm,
                batch=batch,
                repeat=repeat,
                packed_tokens_s=round(old["tokens_s"], 3),
                direct_tokens_s=round(new["tokens_s"], 3),
                gain_pct=round(100 * (new["tokens_s"] / old["tokens_s"] - 1), 3),
                saved_GiB=round((old["peak_bytes"] - new["peak_bytes"]) / 2**30, 4),
                same_completion_metadata=same,
                common_completions=n,
            )
        )
    save_csv(dest, "measurements.csv", summary)
    save_csv(dest, "matched.csv", matched)
    speculation = []
    for (model, budget, arm, batch, repeat), pair in sorted(runs.items()):
        if arm != "joint":
            continue
        base = runs.get((model, budget, "shared", batch, repeat), {})
        for backend in sorted(pair.keys() & base.keys()):
            joint, shared = pair[backend], base[backend]
            assert joint["gpu"] == shared["gpu"]
            speculation.append(
                dict(
                    model=model,
                    budget_GiB=budget,
                    batch=batch,
                    repeat=repeat,
                    backend=backend,
                    shared_tokens_s=round(shared["tokens_s"], 3),
                    joint_tokens_s=round(joint["tokens_s"], 3),
                    gain_pct=round(
                        100 * (joint["tokens_s"] / shared["tokens_s"] - 1), 3
                    ),
                    extra_GiB=round(
                        (joint["peak_bytes"] - shared["peak_bytes"]) / 2**30, 4
                    ),
                )
            )
    save_csv(dest, "speculation.csv", speculation)
    for arm, batch in [("joint", 55), ("shared", 69)]:
        old = read(PRIOR / VAR / "59GiB" / f"confirm-{arm}-{batch}-0.json")
        new = read(dest / "checks" / f"direct-{arm}-{batch}-0.json")
        assert new["order"] == old["order"] == order
        assert not new["gpu_activity"]["foreign_samples"]
        assert new["batch"] == batch and new["arm"] == arm
        a, b = old["answers"], new["answers"]
        assert [r["item"] for r in a] == [r["item"] for r in b] == order
        checks[arm] = dict(
            answers=len(b),
            batch=batch,
            correct_packed=sum(x["correct"] for x in a),
            correct_direct=sum(x["correct"] for x in b),
            identical_sequences_and_stops=sum(
                (x["tokens"], x["reason"]) == (y["tokens"], y["reason"])
                for x, y in zip(a, b, strict=True)
            ),
        )
    checks["windows"] = len(summary)
    checks["matched"] = len(matched)
    checks["verifier_matches_archive"] = read(
        dest / "checks/verifier_check.json"
    ) == read(PRIOR / VAR / "verifier_check.json")
    checks["model_replay"] = {}
    for model in [VAR, "inkling-2-mini", "inkling-2-mini-base"]:
        before = "check-old" if model == VAR else model + "-old"
        after = "recheck" if model == VAR else model + "-new"
        reference = read(dest / "checks" / (before + ".json"))
        replay = read(dest / "checks" / (after + ".json"))
        assert reference["model"] == replay["model"] == model
        checks["model_replay"][model] = all(
            replay["records"][arm][metric] == reference["records"][arm][metric]
            for arm in ("full", "shared", "spec", "joint")
            for metric in ("ticks", "admissions")
        )
    checks["attention_tests"] = sum(
        r["exact"] for r in read(dest / "checks/attention.json")
    )
    write(dest / "audit.json", checks)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEST)
    main(parser.parse_args().results)
