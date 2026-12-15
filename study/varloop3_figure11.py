"""Convert the audited three-pass measurements to Inkling-V's six Figure 11 panels."""

from pathlib import Path
import pandas as pd
from paper_depths import VAR
from serving_peak_protocol import ARMS, read

ROOT = Path(__file__).resolve().parent / "results/varloop3"


def export(root=ROOT):
    dest = root / "figure11"
    dest.mkdir(exist_ok=True)
    positions = pd.read_csv(root / "positions.csv").set_index("role")
    assert positions.R.eq(3).all() and positions.model.eq(VAR).all()
    a = positions.loc[["direct_answer", "solution_word", "final_result_first"]]
    a = a[["questions", "positions", "mean_tv"]].copy()
    a["acceptance_pct"] = 100 * (1 - a.mean_tv)
    a.to_csv(dest / "a.csv")

    c = pd.read_csv(root / "kv.csv").set_index("source")
    assert set(c.index) == {0, 1, 2, 3} and c["size"].eq(128).all()
    c["accuracy_pct"] = 100 * c["sum"] / c["size"]
    c["delta_pp"] = c.accuracy_pct - c.loc[0, "accuracy_pct"]
    c.index.name = "kv_loop_zero_means_full"
    c.to_csv(dest / "c.csv")

    peak = root / "serving_budget"
    if not (peak / "summary.csv").exists():
        return
    df = pd.read_csv(peak / "summary.csv")
    assert read(peak / "protocol.json")["serving"] == dict(
        model=VAR, loops=3, draft_loop=2, kv_loop=3)
    assert df.model.eq(VAR).all() and len(df) == 12 and set(df.arm) == set(ARMS)
    speed = df.pivot(index="budget_GiB", columns="arm", values="tokens_s")
    assert speed.shape == (3, 4) and (speed > 0).all().all()
    speed["shared_vs_full_pct"] = 100 * (speed.shared / speed.full - 1)
    speed["both_vs_best_single_pct"] = 100 * (
        speed.joint / speed[["spec", "shared"]].max(axis=1) - 1)
    speed.to_csv(dest / "df_tokens_per_second.csv")
    correct = df.pivot(index="budget_GiB", columns="arm", values="correct_512")
    delta = correct.sub(correct.full, axis=0) * (100 / 512)
    delta.drop(columns="full").agg(["mean", "min", "max"]).T.to_csv(
        dest / "e_accuracy_delta_pp.csv")

    lat = root / "serving_latency"
    if not (lat / "paired.csv").exists():
        return
    done = read(lat / "measurements" / VAR / "done.json")
    assert done["model"] == VAR and done["loops"] == 3 and done["draft_loop"] == 2
    pairs = pd.read_csv(lat / "paired.csv")
    assert pairs.model.eq(VAR).all() and pairs.requests.eq(128).all()
    b = pairs[pairs.comparison == "spec/full"].set_index("concurrency")
    assert b.index.is_unique and 1 in b.index and (b.tpot_p50_speedup > 0).all()
    # The paper plots a percentage change in time, not the speedup factor.
    b = b[["requests", "tpot_p50_speedup"]].copy()
    b["delta_tpot_pct"] = 100 * (1 / b.tpot_p50_speedup - 1)
    b.to_csv(dest / "b.csv")


if __name__ == "__main__":
    export()
