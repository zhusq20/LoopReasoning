"""Independently score all generated requests, service budgets and paired TPOT ratios."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from tokenizers import Tokenizer
from base8_serving import LAT, PEAK, BASE, ROOT, read
from score_inkling_buffer_optimization import collect


def run(weights, *, model=BASE, peak=PEAK, latency=LAT):
    tok = Tokenizer.from_file(str(weights / "tokenizer.json"))
    gold = [
        json.loads(s)["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    manifest = read(peak / "protocol.json")
    records = []
    budgets = read(peak / model / "budgets.json")["budgets_gib"]
    for b in budgets:
        if len(list((peak / model / f"{b}GiB").glob("result-*.json"))) == 4:
            records += collect(peak, model, b, manifest["cap"], manifest, tok, gold)
    if records:
        df = pd.DataFrame(records)
        df.to_csv(peak / "summary.csv", index=False)
        table = df.pivot(index="budget_GiB", columns="arm", values="tokens_s")
        table["shared_over_full"] = table.shared / table.full
        table["joint_over_best_single"] = table.joint / table[["shared", "spec"]].max(
            axis=1
        )
        table.to_csv(peak / "throughput.csv")
    if (latency / "measurements" / model / "done.json").exists():
        import score_latency_serving as service

        assert len(records) == 12
        raw = {}
        with patch.object(service, "MODELS", (model,)):
            metrics = service.statistics(raw, latency, weights=weights.parent)
            service.paired(metrics, raw, latency)
        print("audited latency points", len(metrics))
    print("audited budget points", len(records))
    from paper_depths import VAR

    if model == VAR and len(records) == 12:
        from varloop3_figure11 import export

        export(peak.parent)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    run(p.parse_args().weights)
