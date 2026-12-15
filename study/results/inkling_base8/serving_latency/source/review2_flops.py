"""Reconstruct the 15 Figure 10b operating points without generating any text."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

import numpy as np
from paper_depths import VAR, VAR_LOOPS

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "review2/flops"
DEPTHS = (1, VAR_LOOPS, 5)
CAPS = (0, 32, 96, 192, 2048)
IDS = random.Random(50419).sample(range(1319), 128)
SECTIONS = ("prelude", "core", "coda")
OPS = (
    "dense",
    "router",
    "experts",
    "message_gates",
    "attention",
    "relative_bank",
    "convolution",
    "residual_attention",
    "expert_mix",
)


def rows(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def save(path, items):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, items[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pairs(n, window=None):
    """Total causal KV lengths including the current position in its own window."""
    excess = max(0, n - window) if window else 0
    return (n * (n + 1) - excess * (excess + 1)) // 2


class Inkling:
    """MACs in the text-only path of Inkling2LoopForCausalLM, then convert to FLOPs."""

    def __init__(self, cfg, *, is_varloop=True):
        self.c = c = cfg
        loop = c["loop_config"]
        self.begin, self.end = loop["core_start"], loop["core_end"]
        self.layers = c["num_hidden_layers"]
        assert (self.begin, self.end, self.layers) == (6, 18, 24)
        assert loop["is_varloop"] == is_varloop and loop["num_passes"] == VAR_LOOPS
        assert c["n_shared_experts"] == 0
        self.readout = 2 * c["hidden_size"] * c["unpadded_vocab_size"]

    @lru_cache(maxsize=None)
    def coefficients(self, loops):
        """Group token-linear work and variable pair costs by physical stack."""
        c = self.c
        h, k = c["hidden_size"], c["sconv_kernel_size"]
        top = c["num_experts_per_tok"]
        block = c["n_layers_per_attn_res_block"]
        out = {part: Counter() for part in SECTIONS}
        for i in range(self.layers):
            core = self.begin <= i < self.end
            part = "core" if core else ("prelude" if i < self.begin else "coda")
            count = loops if core else 1
            local = i in c["local_layer_ids"]
            prefix = "swa_" if local else ""
            heads = c[prefix + "num_attention_heads"]
            q = heads * c[prefix + "head_dim"]
            kv_heads = c[prefix + "num_key_value_heads"]
            kv = kv_heads * c[prefix + "head_dim"]
            # Q/K/V, gated output and its projection, sink and relative-position features.
            dense = h * (3 * q + 2 * kv + heads * (1 + c["d_rel"]))
            if not local:
                dense += 2 * h * kv_heads * k  # dynamic K and V convolution kernels
            attn_queries = 0 if i == 0 else (1 if local else 3)
            vectors = attn_queries * (1 + (i + block - 1) // block) + 2 + i // block
            macs = dict(
                dense=dense,
                router=h * c["n_routed_experts"],
                experts=3 * h * c["intermediate_size"] * top,
                expert_mix=top * h,
                convolution=(2 * kv + 2 * h) * k,
                relative_bank=heads
                * c["d_rel"]
                * (c["sliding_window_size"] if local else c["rel_extent"]),
                residual_attention=2 * h * vectors,
            )
            # 2 MACs per head dimension per valid query-key pair (QK and AV).
            macs["sliding" if local else "full"] = 2 * q
            out[part].update({op: 2 * num * count for op, num in macs.items()})
            if core:
                # Four message gates, each 2h -> rank and two rank -> h matrices.
                extra = loops - 1
                out[part]["message_gates"] += (
                    2 * extra * 16 * h * c["loop_config"]["gate_rank"]
                )
                out[part]["residual_attention"] += (
                    4 * h * extra * 4 * ((self.end - self.begin) // block)
                )
        out["coda"]["residual_attention"] += 4 * h * (1 + self.layers // block)
        return out

    @lru_cache(maxsize=None)
    def trunk(self, n, loops):
        assert n >= 0
        costs = Counter()
        for name, coeff in self.coefficients(loops).items():
            part = {key: n * coeff[key] for key in OPS}
            part["attention"] = coeff["full"] * pairs(n) + coeff["sliding"] * pairs(
                n, self.c["sliding_window_size"]
            )
            costs.update(part)
            costs[name] = sum(part.values())
        costs["trunk"] = sum(costs[key] for key in SECTIONS)
        return costs

    def question(
        self, depth, budget, prompt, draft, switch, answer, draft_end, answer_end
    ):
        # Stops are predicted. The fixed switch already contains the end-of-message ID.
        assert 0 <= draft <= budget and draft_end == (draft < budget)
        assert 0 <= answer <= 16 and answer_end == (answer < 16)
        fed_answer = answer - int(not answer_end)
        n = prompt + draft + switch + fed_answer
        draft_heads, answer_heads = draft + int(draft_end), answer + int(answer_end)
        heads = draft_heads + answer_heads
        cost = self.trunk(n, depth).copy()
        cost["lm_head"] = self.readout * heads
        cost["total"] = cost["trunk"] + cost["lm_head"]
        # Attribute the vocabulary projection to the output being predicted.
        end = previous = 0
        for part, positions, predictions in (
            ("prompt", prompt, 0),
            ("cot", draft, draft_heads),
            ("switch", switch, 0),
            ("answer", fed_answer, answer_heads),
        ):
            end += positions
            now = self.trunk(end, depth)["trunk"]
            cost[part] = now - previous + predictions * self.readout
            previous = now
        assert cost["total"] == sum(
            cost[k] for k in ("prompt", "cot", "switch", "answer")
        )
        assert cost["trunk"] == sum(cost[k] for k in OPS)
        # Independent two-call replay, sharing no KV across the draft/answer boundary.
        extra_positions = prompt + draft_heads - 1 if budget else 0
        cost["two_call"] = cost["total"] + self.trunk(extra_positions, depth)["trunk"]
        return dict(
            input_positions=n,
            head_calls=heads,
            **{k + "_flops": v for k, v in cost.items()},
        )


def read_sources():
    short, natural, overlap, hashes = {}, {}, {}, {}
    for d in DEPTHS:
        source = RESULTS / f"loop_evidence/cot_depth_{d}.csv"
        hashes[str(source.relative_to(RESULTS))] = digest(source)
        for r in rows(source):
            key = d, int(r["budget"]), int(r["id"])
            assert int(r["depth"]) == d and key not in short
            short[key] = r
        for source in sorted(
            (RESULTS / "paired_multihop").glob(f"long_gsm_d{d}_*_of_*.csv")
        ):
            hashes[str(source.relative_to(RESULTS))] = digest(source)
            for r in rows(source):
                if (
                    r["task"] != "GSM8K"
                    or r["condition"] != "generated"
                    or int(r["budget"]) not in (192, 2048)
                ):
                    continue
                key = d, int(r["id"])
                dest = natural if r["budget"] == "2048" else overlap
                assert key not in dest and int(r["depth"]) == d
                dest[key] = r
    assert set(short) == {(d, b, i) for d in DEPTHS for b in CAPS[:-1] for i in IDS}
    assert set(natural) == set(overlap) == {(d, i) for d in DEPTHS for i in IDS}
    for (d, i), r in overlap.items():
        s = short[d, 192, i]
        assert r["actual"] == s["draft_tokens"] and r["gold"] == s["gold"]
        assert r["correct"] == s["correct"] and r["answer"] == s["answer"]
    return short, natural, hashes


def validate_shapes(weights, model):
    """Cross-check input-dependent projections using only the transformer's meta tensors."""
    import torch
    import transformers
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForCausalLM,
    )

    cfg = transformers.AutoConfig.from_pretrained(
        weights, local_files_only=True
    ).text_config
    with torch.device("meta"):
        hf = Inkling2LoopForCausalLM(cfg)
    assert 2 * hf.lm_head.weight.numel() == model.readout
    for d in DEPTHS:
        counts = Counter()
        for i, layer in enumerate(hf.model.layers):
            core = model.begin <= i < model.end
            runs = d if core else 1
            counts["dense"] += (
                2
                * runs
                * sum(
                    w.numel()
                    for key, w in layer.self_attn.named_parameters()
                    if key.endswith(".weight") and w.ndim == 2
                )
            )
            counts["router"] += 2 * runs * layer.mlp.gate.weight.numel()
            e = layer.mlp.experts
            counts["experts"] += (
                2
                * runs
                * cfg.num_experts_per_tok
                * (e.gate_up_proj[0].numel() + e.down_proj[0].numel())
            )
            counts["message_gates"] += (
                2
                * (runs - 1)
                * sum(
                    w.numel()
                    for key, w in layer.named_parameters()
                    if "_message_gate." in key and key.endswith(".weight")
                )
            )
            att = layer.self_attn
            assert (att.sliding_window is not None) == (i in cfg.local_layer_ids)
            counts["relative_bank"] += (
                2 * runs * att.relative_position_bias.proj.numel() * att.num_heads
            )
        for op, value in counts.items():
            assert value == model.trunk(1, d)[op], (d, op, value, model.trunk(1, d)[op])
    return dict(
        transformers=transformers.__version__,
        checked_layers=len(hf.model.layers),
        lm_head=list(hf.lm_head.weight.shape),
        checked_projections=sorted(counts),
    )


def prepare(weights, out, short, natural, hashes):
    """Optional refresh from pinned tokenizer files only. No weights are loaded."""
    from inkling_reasoning_length import render_question
    from transformers import AutoTokenizer

    pinned = json.loads((RESULTS / "section5_grid/provenance.json").read_text())[
        "models"
    ][VAR]["files_sha256"]
    files = {
        p: digest(weights / p)
        for p in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        )
    }
    assert all(pinned[p] == v for p, v in files.items())
    tk = AutoTokenizer.from_pretrained(weights, local_files_only=True)

    def encode(text):
        return tk.encode(text, add_special_tokens=False)

    data = [
        json.loads(line)
        for line in (RESULTS.parent / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    switch = encode("<|end_message|><|message_model|><|content_text|>ANSWER: ")
    for i in IDS:
        p = (
            render_question(tk, data[i]["question"])
            + "<|message_model|><|content_thinking|>"
        )
        assert len(encode(p)) == int(short[1, 0, i]["prompt_tokens"])
        assert data[i]["answer"].split("#### ")[-1] == short[1, 0, i]["gold"]
    for r in short.values():
        assert len(switch) == int(r["switch_tokens"])
        assert len(encode(r["answer"])) == int(r["answer_tokens"])
    lengths = []
    for (d, i), r in sorted(natural.items()):
        ids = encode(r["answer"])
        assert tk.decode(ids) == r["answer"]
        lengths.append(
            dict(
                depth=d, id=i, answer_tokens=len(ids), token_ids=" ".join(map(str, ids))
            )
        )
    save(out / "natural_answer_tokens.csv", lengths)
    config = json.loads((weights / "config.json").read_text())["text_config"]
    meta = dict(
        model=VAR,
        validated=validate_shapes(weights, Inkling(config)),
        files_sha256=files,
        sources_sha256=hashes,
        text_config=config,
        answer_lengths_sha256=digest(out / "natural_answer_tokens.csv"),
        verified_short_answers=len(short),
        verified_prompts=len(IDS),
    )
    (out / "inputs.json").write_text(json.dumps(meta, indent=2) + "\n")


def flag(s):
    assert s in ("True", "False")
    return s == "True"


def correct(answer, gold):
    try:
        return Decimal(answer.strip().replace(",", "").removeprefix("$")) == Decimal(
            gold.replace(",", "")
        )
    except InvalidOperation:
        return False


def collect(out, weights=None):
    short, natural, hashes = read_sources()
    if weights:
        out.mkdir(parents=True, exist_ok=True)
        prepare(weights, out, short, natural, hashes)
    meta = json.loads((out / "inputs.json").read_text())
    assert meta["sources_sha256"] == hashes and meta["model"] == VAR
    assert digest(out / "natural_answer_tokens.csv") == meta["answer_lengths_sha256"]
    lengths = {
        (int(r["depth"]), int(r["id"])): int(r["answer_tokens"])
        for r in rows(out / "natural_answer_tokens.csv")
    }
    assert set(lengths) == set(natural)
    model = Inkling(meta["text_config"])
    expected = {
        (int(r["depth"]), int(r["budget"])): r
        for r in rows(RESULTS / "paired_multihop/budget_surface.csv")
        if r["condition"] == "generated" and r["task"] == "GSM8K"
    }
    items, summary = [], []
    for d in DEPTHS:
        for b in CAPS:
            group = []
            for i in IDS:
                ref = short[1, 0, i]
                prompt, switch = int(ref["prompt_tokens"]), int(ref["switch_tokens"])
                if b == CAPS[-1]:
                    r = natural[d, i]
                    draft, answer, ended = (
                        int(r["actual"]),
                        lengths[d, i],
                        flag(r["ended"]),
                    )
                    assert flag(r["draft_ended"])
                else:
                    r = short[d, b, i]
                    assert prompt == int(r["prompt_tokens"]) and switch == int(
                        r["switch_tokens"]
                    )
                    draft, answer, ended = (
                        int(r["draft_tokens"]),
                        int(r["answer_tokens"]),
                        flag(r["answer_ended"]),
                    )
                assert ref["gold"] == r["gold"]
                ok = flag(r["correct"])
                assert ok == (ended and correct(r["answer"], r["gold"]))
                draft_end = flag(r["draft_ended"])
                costs = model.question(
                    d, b, prompt, draft, switch, answer, draft_end, ended
                )
                group.append(
                    dict(
                        depth=d,
                        budget=b,
                        id=i,
                        correct=int(ok),
                        prompt_tokens=prompt,
                        draft_tokens=draft,
                        switch_tokens=switch,
                        answer_tokens=answer,
                        draft_ended=int(draft_end),
                        answer_ended=int(ended),
                        **costs,
                    )
                )
            items.extend(group)
            n = len(group)
            right = sum(r["correct"] for r in group)
            ref = expected[d, b]
            assert n == int(ref["n"]) == 128 and right == int(ref["right"])
            assert np.isclose(
                np.mean([r["draft_tokens"] for r in group]), float(ref["mean_actual"])
            )
            means = {
                key: sum(r[key] for r in group) / n
                for key in group[0]
                if key not in ("id", "depth", "budget", "correct")
            }
            summary.append(
                dict(
                    depth=d,
                    budget=b,
                    n=n,
                    right=right,
                    accuracy_pct=100 * right / n,
                    tflops_per_question=means["total_flops"] / 1e12,
                    two_call_tflops_per_question=means["two_call_flops"] / 1e12,
                    **means,
                )
            )
    save(out / "per_question.csv", items)
    save(out / "summary.csv", summary)
    return items, summary


def comparisons(out, items, summary):
    # Use the same draws across all comparisons; every condition is in frozen ID order.
    draws = np.random.default_rng(50419).integers(len(IDS), size=(10000, len(IDS)))
    data = {
        (d, b): [r for r in items if (r["depth"], r["budget"]) == (d, b)]
        for d in DEPTHS
        for b in CAPS
    }
    stats = []
    for mode, key in [("cached", "total_flops"), ("two_call", "two_call_flops")]:
        for target in summary:
            d, b = target["depth"], target["budget"]
            if d == 1:
                continue
            eligible = [r for r in summary if r["depth"] == 1 and r[key] <= target[key]]
            best = max(eligible, key=lambda r: (r["right"], -r[key]))
            tests = {"best_under_budget": best["budget"], "same_cap": b}
            if (d, b) == (3, 32):
                tests["paper_example"] = 192
            for test, cap in tests.items():
                a, z = data[1, cap], data[d, b]
                assert [r["id"] for r in a] == [r["id"] for r in z] == IDS
                scores = np.array(
                    [r["correct"] - s["correct"] for r, s in zip(a, z, strict=True)]
                )
                costs = (
                    np.array([r[key] - s[key] for r, s in zip(a, z, strict=True)])
                    / 1e12
                )
                record = dict(
                    cache=mode,
                    comparison=test,
                    depth=d,
                    budget=b,
                    one_loop_budget=cap,
                    one_loop_right=sum(r["correct"] for r in a),
                    multi_loop_right=target["right"],
                    one_loop_only=int((scores > 0).sum()),
                    multi_loop_only=int((scores < 0).sum()),
                )
                for name, delta in [
                    ("delta_pp", 100 * scores),
                    ("delta_tflops", costs),
                ]:
                    lo, hi = np.quantile(delta[draws].mean(1), [0.025, 0.975])
                    record.update(
                        {name: delta.mean(), name + "_lo": lo, name + "_hi": hi}
                    )
                stats.append(record)
    save(out / "comparisons.csv", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        help="Refresh the length audit from the original tokenizer and config",
    )
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    items, summary = collect(args.out, args.weights)
    comparisons(args.out, items, summary)
    for r in summary:
        print(
            "{depth} {budget:4} {right:3}/128  {accuracy_pct:5.2f}%   {tflops_per_question:.5f} T   {two_call_tflops_per_question:.5f} T".format(
                **r
            )
        )
