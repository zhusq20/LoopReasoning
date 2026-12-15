"""Reproduce the Inkling direct-KV search decisions and compare matched throughput windows."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer

from kv_rounds import ANSWER, score
from score_inkling_buffer_optimization import collect, csv_file
from score_model_budget_serving import audit_window
from search_steady_serving import select
from serving_peak_protocol import ARMS, ROOT, digest, read, write

MODEL = "tml-d24-varloop-research"
CONDITIONS = [(56, 256), (59, 256), (67, 256), (59, 512)]
DEFAULT = ROOT / "results/inkling_direct_retuned"


def slot_mib(arm, cap):
    layers = 24 if arm in ("shared", "joint") else 48
    return (448 * 48 + cap * layers) * 4 // 1024


def replay(root, directory, manifest, budget, cap, arm, searches):
    """Re-run the calibration algorithm, reading only the recorded probes."""
    env = read(directory / "environment.json")
    assert env["load_peak_bytes"] <= budget * 2**30 and not env["load_gpu_activity"]["foreign_samples"]
    assert "inkling_direct.py" in env["sources"]
    assert env["measurement_policy"] == read(root / "measurement_policy.json")
    for sha in env["sources"].values():
        assert hashlib.sha256((root / "sources" / f"{sha}.py").read_bytes()).hexdigest() == sha
    metadata = dict(model=MODEL, budget_gib=budget, cap=cap, gpu=env["gpu"], prompt_width=448,
                    loops=3, draft_loop=2, kv_loop=3, protocol_hash=digest(dict(protocol=manifest, cap=cap)))
    assert metadata.items() <= env.items()
    assert not (directory / "interference").exists()

    def lookup(method, batch, order, name, calibration=False):
        r = read(directory / f"{name}.json")
        assert metadata.items() <= r.items()
        assert (r["arm"], r["batch"], r["order"]) == (method, batch, order)
        assert not r["gpu_activity"]["foreign_samples"]
        if r["feasible"]:
            assert r["peak_bytes"] <= budget * 2**30
            assert r["slot_bytes"] == slot_mib(arm, cap) * 2**20 and r["kv_pack_max_bytes"] == 0
            if not calibration:
                audit_window(r, order, cap, budget)
        searches.append(dict(budget_GiB=budget, cap=cap, arm=method, stage=name.split("-")[0],
                             batch=batch, feasible=r["feasible"],
                             peak_GiB=r["peak_bytes"]/2**30 if "peak_bytes" in r else "",
                             tokens_s=r["tokens"]/r["seconds"] if "tokens" in r else ""))
        return r

    winner = select(arm, SimpleNamespace(tune=manifest["tune"]), lookup, budget * 2**30, manifest["tune_seed"])
    chosen = read(directory / f"selection-{arm}.json")
    assert chosen == dict(**metadata, arm=arm, **winner), directory
    return chosen


def endings(answers, tk, gold):
    """Examine the extension of each response without changing the serving benchmark."""
    counts = dict(multiple_markers=0, past_256=0, scored_at_256=0, corrected=0,
                  damaged=0, extra_tokens=0, repeated_8gram_endings=0)
    for a in answers:
        ids = a["tokens"]
        text = tk.decode(ids, skip_special_tokens=False).replace("€", "$")
        counts["multiple_markers"] += len(ANSWER.findall(text)) >= 2
        if len(ids) <= 256:
            continue
        counts["past_256"] += 1
        prefix = score(tk.decode(ids[:256], skip_special_tokens=False), "limit")
        counts["scored_at_256"] += prefix is not None
        before = prefix == gold[a["item"]]
        counts["corrected"] += a["correct"] and not before
        counts["damaged"] += before and not a["correct"]
        counts["extra_tokens"] += len(ids) - 256
        seen = set()
        for end in range(8, len(ids) + 1):
            span = tuple(ids[end-8:end])
            if end > 256 and span in seen:
                counts["repeated_8gram_endings"] += 1
            seen.add(span)
    return counts


def pool(runs, key="tokens"):
    return sum(r[key] for r in runs) / sum(r["seconds"] for r in runs)


def compare(rows, budget, cap):
    for arm, ref in [("spec", "full"), ("shared", "full"), ("joint", "spec"),
                     ("joint", "full"), ("joint", "shared")]:
        n = min(len(rows[arm]), len(rows[ref]))
        a, b = rows[arm][:n], rows[ref][:n]
        gains = [100 * (pool([x])/pool([y]) - 1) for x, y in zip(a, b)]
        yield dict(budget_GiB=budget, cap=cap, arm=arm, reference=ref, pairs=n,
                   gain_pct=100*(pool(a)/pool(b)-1), first_two_pct=100*(pool(a[:2])/pool(b[:2])-1),
                   requests_gain_pct=100*(pool(a, "requests")/pool(b, "requests")-1),
                   rep0_pct=gains[0], rep1_pct=gains[1], rep2_pct=gains[2] if n == 3 else "")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path, help="Model folder containing tokenizer.json")
    p.add_argument("--out", type=Path, default=DEFAULT)
    args = p.parse_args()
    root = args.out
    base = read(root / "protocol.json")
    assert base == read(ROOT / "results/varloop3/serving_budget/protocol.json")
    manifest = dict(base, inkling_attention="direct")
    dataset = (ROOT / "data/gsm8k_test.jsonl").read_bytes()
    assert hashlib.sha256(dataset).hexdigest() == base["dataset_sha256"]
    pools = [set(base[k]) for k in ("tune", "held", "excluded")] + [{base["warm"]}]
    assert len(pools[0]) == 256 and len(pools[1]) == 512
    assert sum(map(len, pools)) == len(set.union(*pools))
    gold = [json.loads(line)["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            for line in dataset.splitlines()]
    tk = Tokenizer.from_file(str(args.weights / "tokenizer.json"))
    checks = read(root / "check512.json")
    assert {c["mode"] for c in checks if c["exact"] and c["cap"] == 512} == {"independent", "shared", "suffix"}
    searches, comparisons, summary, windows, lengths, controls = [], [], [], [], [], []
    for budget, cap in CONDITIONS:
        relative = Path(MODEL) / f"{budget}GiB"
        if cap != base["cap"]:
            relative /= f"cap{cap}"
        directory = root / relative
        cohort = collect(root, MODEL, budget, cap, manifest, tk, gold)
        by_arm = {}
        for row in cohort:
            arm, b = row["arm"], row["concurrency"]
            choice = replay(root, directory, manifest, budget, cap, arm, searches)
            assert choice["batch"] == b
            key = dict(budget_GiB=budget, cap=cap, arm=arm)
            runs = [read(directory / f"confirm-{arm}-{b}-0.json")]
            assert runs[0]["gpu"] == choice["gpu"]
            extra = [("replicates", 1)]
            if arm in ("shared", "joint"):
                extra.append(("replicates", 2))
            if budget == 59:
                extra.append(("length_control", 2))
            for folder, rep in extra:
                run = read(root / folder / relative / f"direct-{arm}-{b}-{rep}.json")
                assert (run["model"], run["arm"], run["batch"], run["budget_GiB"], run["cap"]) == (MODEL, arm, b, budget, cap)
                assert run["backend"] == "direct" and run["protocol"] == digest(base)
                runs.append(run)
            for (folder, rep), run in zip([("primary", 0)] + extra, runs, strict=True):
                assert run["kv_pack_max_bytes"] == 0 and run["slot_bytes"] == slot_mib(arm, cap)*2**20
                assert not run["gpu_activity"]["foreign_samples"]
                order = random.Random(base["seeds"][rep]).sample(base["held"], 512)
                audit_window(dict(feasible=True, **run) if rep else run, order, cap, budget)
                assert run["seconds"] >= 60 and run["ticks"] >= 128 and run["requests"] >= b
                target = controls if folder == "length_control" else windows
                target.append(dict(**key, concurrency=b, repeat=rep, gpu=run["gpu"], tokens_s=pool([run]),
                                   requests_s=pool([run], "requests"), peak_GiB=run["peak_bytes"]/2**30,
                                   **{k:run[k] for k in ("seconds", "tokens", "requests", "ticks", "accepted", "proposed")}))
            if budget == 59:
                runs.pop()  # Separate matched-device analysis, never pooled with the main windows.
            by_arm[arm] = runs
            # Wall time includes server setup and continued refills while finishing the cohort.
            elapsed = runs[0]["finished_unix"] - runs[0]["started_unix"]
            assert elapsed >= runs[0]["seconds"]
            lengths.append(dict(**key, cohort_seconds=elapsed, correct_512=row["correct_512"],
                                mean_output_tokens=row["mean_output_tokens"],
                                capped_512=row["capped_512"], **endings(runs[0]["answers"], tk, gold)))
            pair = runs[:2]
            proposed = sum(r["proposed"] for r in pair)
            summary.append(dict(**key, concurrency=b, largest_feasible=choice["largest_tested_feasible"],
                                slot_MiB=slot_mib(arm, cap), tokens_s=pool(pair), requests_s=pool(pair, "requests"),
                                peak_GiB=max(r["peak_bytes"] for r in runs)/2**30, correct_512=row["correct_512"],
                                acceptance=sum(r["accepted"] for r in pair)/proposed if proposed else ""))
        for rep in range(3):
            cards = {runs[rep]["gpu"] for runs in by_arm.values() if rep < len(runs)}
            assert len(cards) == 1
        assert by_arm["joint"][0]["gpu"] != by_arm["joint"][1]["gpu"]
        comparisons.extend(compare(by_arm, budget, cap))
    assert len(controls) == 8 and len({r["gpu"] for r in controls}) == 1
    for name, rows in [("measurements", summary), ("windows", windows), ("search", searches), ("length_control", controls),
                       ("comparisons", comparisons), ("lengths", lengths)]:
        csv_file(root / f"{name}.csv", rows)
    write(root / "audit.json", dict(selections_replayed=len(summary), probes_and_tuning_windows=len(searches),
                                   held_out_windows=len(windows), length_control_windows=len(controls),
                                   answers_rescored=len(summary)*512,
                                   foreign_gpu_samples=0, budget_violations=0, direct_attention=True))


if __name__ == "__main__":
    main()
