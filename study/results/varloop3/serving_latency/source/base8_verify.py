"""Audit completed Base experiments and reconstruct paired draft comparisons."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from paper_depths import DEFAULTS
from score_base8 import BASE, OUT, RESULTS, R


def read(name):
    return pd.read_csv(OUT / name)


def architecture(path):
    import torch
    from transformers import AutoConfig, Inkling2LoopForConditionalGeneration

    weights = json.loads((OUT / "weights.json").read_text())
    for name, digest in weights["files_sha256"].items():
        with (path / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest, name
    cfg = AutoConfig.from_pretrained(path)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(cfg)
    text = cfg.text_config
    loops = text.loop_config
    pre, end = loops["core_start"], loops["core_end"]
    assert not loops["is_varloop"] and loops["num_passes"] == R == 3
    row = dict(
        model=BASE,
        checkpoint=weights["repo"],
        revision=weights["revision"],
        parameters=sum(p.numel() for p in model.parameters()),
        expert_parameters=sum(
            p.numel() for k, p in model.named_parameters() if "expert" in k
        ),
        routed_experts=text.n_routed_experts,
        selected_experts=text.num_experts_per_tok,
        pre=pre,
        core=end - pre,
        post=text.num_hidden_layers - end,
        hidden=text.hidden_size,
        default_loops=R,
        executions=text.num_hidden_layers + (R - 1) * (end - pre),
    )
    pd.DataFrame([row]).to_csv(OUT / "architecture.csv", index=False)


def check_core():
    ep = read("all_endpoints.csv")
    assert len(DEFAULTS) == 8 and not ep.duplicated(["model", "method"]).any()
    assert ep[ep.method.eq("manuscript")].set_index("model").loops.to_dict() == DEFAULTS
    raw = pd.read_csv(RESULTS / f"paired_multihop/{BASE}.csv.gz")
    assert len(raw) == 33344 and not raw.duplicated(["arm", "id", "loop"]).any()
    sizes = raw.groupby(["arm", "id"]).size()
    assert (sizes.loc["composed"] == 128).sum() == 220
    assert (sizes.drop(index="composed", level=0) == 6).sum() == 864
    assert read("paired_multihop/cross_checkpoint.csv").weights.eq(8).all()
    fact = raw.query("arm == 'composed' and loop==@R")
    assert (ep[ep.model == BASE].fact_correct == (fact.gold == fact.pred).sum()).all()
    for method, src in [
        ("manuscript", "math_cases.csv.gz"),
        ("answer_only_12", "matched_math/cases.csv.gz"),
    ]:
        data = read(src)
        assert data.shape[0] == 714 * 12 and not data.duplicated(["key", "loop"]).any()
        assert data.groupby("key").size().eq(12).sum() == 714
        right = data.groupby("loop").correct.sum()
        ref = (
            read("all_math_depth.csv")
            .query("model==@BASE and method==@method and steps=='all'")
            .set_index("loop")
        )
        assert right.to_dict() == ref.right.to_dict()
        assert (
            int(ep.query("model==@BASE and method==@method").math_correct.item())
            == right.at[R]
        )
        assert (ref.right.diff() - (ref.fixes - ref.losses)).iloc[1:].eq(0).all()
    assert len(read("matched_math/native_single.csv")) == 714
    assert read("matched_math/ties_summary.csv").different_without_tie.eq(0).all()
    assert len(read("distance128.csv")) == 128
    assert (
        read("generations.csv").generated_including_stop.sum()
        == read("profile_check.csv").positions.item()
    )
    phase = read("phase/summary.csv")
    assert len(phase) == 16 and phase.complete.all()
    assert (
        read("phase/by_question.csv")
        .groupby("condition")
        .question.nunique()
        .eq(32)
        .sum()
        == 16
    )
    assert (
        read("phase/gates.csv").groupby("condition").loop.nunique().eq(63).sum() == 16
    )
    assert (
        read("phase/losses.csv").groupby("condition").loop.nunique().eq(12).sum() == 16
    )
    assert read("phase/checkpoints.csv").sha256.nunique() == 14
    assert len(read("probes.csv")) == 45 and len(read("coda_correlations.csv")) == 18
    span = read("spans.csv")
    assert (
        len(span) == 9
        and (span[["used", "unaffected", "bridge", "other"]].sum(axis=1) == 150).all()
    )
    hits = read("transfer.csv")
    assert len(hits) == 12 and hits["size"].eq(176).all()
    assert (
        (hits.original_to_target <= hits.changed_to_target)
        & (hits.changed_to_target <= hits["sum"])
    ).all()
    assert read("position_checks.csv").eval("top_equal==suffix_checks").all()
    cache = pd.read_csv(RESULTS / f"kv_rounds/{BASE}/item_scores.csv")
    assert len(cache) == 512 and cache.groupby("source").id.nunique().eq(128).all()


def drafts():
    from review2_flops import CAPS, DEPTHS, IDS, comparisons

    dest = OUT / "budget"
    data = read("budget/cases.csv.gz")
    assert not data.duplicated(["condition", "depth", "budget", "id"]).any()
    assert len(data) == 2 * len(DEPTHS) * len(CAPS) * len(IDS)
    items, summary = [], []
    for depth in DEPTHS:
        for budget in CAPS:
            rows = data[(data.depth == depth) & (data.budget == budget)]
            main = (
                rows[rows.condition == "generated"]
                .set_index("id")
                .loc[IDS]
                .reset_index()
            )
            filler = (
                rows[rows.condition == "filler"].set_index("id").loc[IDS].reset_index()
            )
            assert main.draft_tokens.equals(filler.draft_tokens)
            assert main.draft_ended.eq(main.draft_tokens < budget).all()
            assert (main.answer_ended == (main.answer_tokens < 16)).all()
            main["correct"] = main.correct.astype(int)
            items.extend(main.to_dict("records"))
            summary.append(
                dict(
                    depth=depth,
                    budget=budget,
                    n=len(main),
                    right=main.correct.sum(),
                    filler_right=filler.correct.sum(),
                    draft_stopped=main.draft_ended.sum(),
                    at_cap=(main.draft_tokens == budget).sum() if budget else 0,
                    answer_stopped=main.answer_ended.sum(),
                    layers=main.layers.mean(),
                    total_flops=main.total_flops.mean(),
                    two_call_flops=main.two_call_flops.mean(),
                )
            )
    pd.DataFrame(summary).to_csv(dest / "stops.csv", index=False)
    comparisons(dest, items, summary)


def check_all():
    flag = json.loads((OUT / "status.json").read_text())
    assert flag["complete"] and not flag["errors"]
    grid = json.loads((OUT / "grid/status.json").read_text())
    assert grid["scored"] and grid["expected"] == grid["completed"] == grid["archived"]
    assert (
        json.loads((OUT / "grid/reuse_check.json").read_text())["full_logits_equal"]
        == 156
    )
    for which, n_models, n_text in [("fixed_pair", 2, 6144), ("matched", 11, 3072)]:
        parts = read(f"grid/{which}/matched_role_shares.csv")
        assert parts.common_texts.eq(n_text).all() and parts.model.nunique() == n_models
        total = parts.groupby(["model", "first_round"]).value.sum()
        assert np.allclose(total, 1)
        assert len(read(f"grid/{which}/matched_role_differences_pp.csv")) > 0
        assert len(read(f"grid/{which}/later_text_models.csv")) == n_models
    assert read("grid/all_shares.csv").model.nunique() == 11
    lookup = read("lookup/cases.csv.gz")
    assert (
        len(lookup) == 44000
        and lookup.groupby(["depth", "hop"]).size().eq(500).sum() == 88
    )
    assert not lookup.duplicated(["id", "depth", "hop"]).any()
    drafts()
    throughput = read("serving_budget/summary.csv")
    assert len(throughput) == 12 and (throughput.tokens_s > 0).all()
    assert throughput.groupby("budget_GiB").arm.nunique().eq(4).sum() == 3
    assert (throughput.peak_GiB <= throughput.budget_GiB).all()
    timings = read("serving_latency/metrics.csv")
    assert timings.arm.nunique() == 4 and (timings.tpot_p50_ms > 0).all()
    assert len(read("serving_latency/paired.csv")) > 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--core-only", action="store_true")
    a = p.parse_args()
    architecture(a.weights)
    check_core()
    print("Weights, math, facts, dynamics, controls and token checks passed.")
    if not a.core_only:
        check_all()
        print("Full grid, lookup, drafts and hardware audits passed.")
