"""Audit Dory's added fact-chain run and preservation of the six archived models."""

import hashlib
import io
import json
import subprocess

import numpy as np
import pandas as pd

from analyze_paired_multihop import DEPTHS, OUT, ROOT, check

BASELINE = "2bc6fe6ab8532a0730287131a4e89f22ad2fd466"
MODEL = "dory1.0-4b-bf16"


def archived(path):
    relative = path.relative_to(ROOT.parent)
    return subprocess.check_output(["git", "show", f"{BASELINE}:{relative}"], cwd=ROOT.parent)


def main():
    source = ROOT / "data/natural_khop.jsonl"
    assert source.read_bytes() == archived(source)
    meta = pd.read_json(source, lines=True).set_index("id")
    raw_path = OUT / f"{MODEL}.csv.gz"
    raw = pd.read_csv(raw_path)
    check(raw, 2)
    assert set(raw.id) == set(meta.index)
    for field, target in (("case_id", "case_id"), ("group", "group"),
                          ("hop", "k"), ("arm", "arm"), ("gold", "gold")):
        np.testing.assert_array_equal(raw[field], meta.loc[raw.id, target])
    for ident, rows in raw.groupby("id"):
        end = 128 if meta.loc[ident, "arm"] == "composed" else 4
        np.testing.assert_array_equal(np.sort(rows.loop), np.arange(1, end + 1))
        assert rows.tokens.nunique() == 1
    assert (raw.gold_logp <= 0).all() and (raw.top2_gap >= 0).all()
    assert (raw.filter(regex="^(prefix_|answer_)").dropna() >= 0).all().all()
    native = json.loads((OUT / f"{MODEL}_check.json").read_text())
    run = json.loads((OUT / f"{MODEL}_run.json").read_text())
    dataset_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    assert native["dataset_sha256"] == run["dataset_sha256"] == dataset_hash
    assert run["output_sha256"] == hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert {row["loop"] for row in native["checks"]} == {1, 2, 4, 128}
    assert all(row["exact_full_prefix_logits"] and row["max_abs_logit_error"] == 0
               for row in native["checks"])
    readout = pd.read_csv(OUT / f"{MODEL}_readout_check.csv").set_index("id").sort_index()
    assert len(readout) == len(meta) and readout.index.is_unique
    reference = raw[raw.loop == 2].set_index("id").sort_index()
    np.testing.assert_array_equal(readout.index, reference.index)
    np.testing.assert_array_equal(readout.five_choice_pred, reference.pred)
    assert readout.candidate_mass.between(0, 1.000001).all()

    unchanged_raw = {}
    for model in DEPTHS:
        if model == MODEL:
            continue
        path = OUT / f"{model}.csv.gz"
        content = path.read_bytes()
        assert content == archived(path)
        unchanged_raw[model] = hashlib.sha256(content).hexdigest()
    preserved = []
    for name in ("trajectories", "thresholds", "reference", "prospective", "transitions",
                 "archive_check", "online_stops", "early_contraction", "known_components"):
        path = OUT / f"{name}.csv"
        old = pd.read_csv(io.BytesIO(archived(path)))
        new = pd.read_csv(path)
        subset = new[new.model != MODEL].reset_index(drop=True)
        pd.testing.assert_frame_equal(old, subset, check_exact=False, rtol=1e-10, atol=1e-12)
        preserved.append(name)
    prospective = pd.read_csv(OUT / "prospective.csv")
    assert set(prospective.loc[prospective.model == MODEL, "window"]) == {"R_to_2R"}
    cross = pd.read_csv(OUT / "cross_checkpoint.csv")
    assert cross.weights.eq(7).all()
    assert set(pd.read_csv(OUT / "trajectories.csv").model) == set(DEPTHS)

    hops_path = ROOT / "results/khop/real_by_hop.csv"
    hops = pd.read_csv(hops_path)
    pd.testing.assert_frame_equal(
        pd.read_csv(io.BytesIO(archived(hops_path))),
        hops[hops.model != MODEL].reset_index(drop=True),
    )
    added = hops[hops.model == MODEL]
    assert len(added) == 12
    raw["ok"] = raw.gold.eq(raw.pred).astype(float)
    for row in added.itertuples():
        sample = raw[(raw.hop == row.k) & (raw.loop == row.depth) & (raw.arm == "composed")]
        expected = sample.groupby("group").ok.mean().mean()
        np.testing.assert_allclose(row.accuracy, expected, rtol=0, atol=1e-14)
        assert len(sample) == row.n and sample.group.nunique() == row.groups

    report = dict(status="passed", baseline_commit=BASELINE, dataset_sha256=dataset_hash,
                  prompts=len(meta), rows=len(raw), composed_rows=int(raw.arm.eq("composed").sum()),
                  control_rows=int(raw.arm.ne("composed").sum()),
                  unchanged_original_raw_sha256=unchanged_raw,
                  unchanged_original_summary_tables=preserved,
                  original_hop_rows_preserved=True, new_hop_rows=len(added),
                  native_logit_checks="exact at loops 1, 2, 4, 128 on four prompts",
                  independent_reference_predictions_matching=len(readout),
                  unrestricted_letter_top1=int(readout.top_is_letter.sum()),
                  unrestricted_letter_top1_composed=int(readout.loc[readout.arm == "composed", "top_is_letter"].sum()),
                  cross_checkpoint_weights=7, dory_2_to_R="omitted: identical endpoints")
    (OUT / f"{MODEL}_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
