"""Paired cache and stopping controls for the two zero-score GSM8K conditions."""

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from bench_terminal_kv import OUT, finalize
from bench_convergence_infra import ROOT
from bench_draft_depth import read_rows
from convergence_infra_engine import NativeRunner
from kv_rounds import score, stop_reason

AUDIT = OUT / "zero_audit"


def records(model):
    cfg = json.loads((OUT / "gsm128/protocol.json").read_text())
    ids = cfg["inherited"] + cfg["additional"]
    data = [
        r
        for directory in (OUT, OUT / "gsm128")
        for file in directory.glob(f"gsm-{model}-*.jsonl")
        for r in read_rows(file)
    ]
    index = {r["id"]: r for r in data}
    assert len(index) == len(data) == len(ids) == 128 and set(index) == set(ids)
    return [index[i] for i in ids]


def copy_last(cache, start, end):
    # Independent allocations. Only finalized positions in this slice are replaced.
    for (layer, slot), bank in cache.storage.items():
        if layer in cache.runner.core and slot != cache.depth - 1:
            bank[:, start:end].copy_(
                cache.storage[layer, cache.depth - 1][:, start:end]
            )


def generate(runner, prefix, row, tk, eos, mode):
    p, depth = len(prefix), row["R"]
    relaxed = mode == "relax"
    limit = 512 if relaxed else 256
    archived_layout = "full" if runner.name == "parcae-770m" else "terminal"
    archived = row["arms"][archived_layout]["tokens"]
    mirror = mode == "mirror"
    shared_prompt = mode in ("prompt_only", "mirror") or (
        relaxed and archived_layout == "terminal"
    )
    shared_gen = (
        mode == "generated_only"
        or mirror
        or (relaxed and archived_layout == "terminal")
    )
    cap = p + limit
    runner.seed(row["id"], cap)
    cache = runner.stream(depth, p, cap)
    first = cache.step(prefix, last=True, return_logits=True)
    tokens = [int(first.argmax())]
    assert tokens[0] == row["arms"]["full"]["first"] == row["arms"]["terminal"]["first"]
    all_ptrs = {bank.data_ptr() for bank in cache.storage.values()}
    assert len(all_ptrs) == len(cache.storage)
    if shared_prompt:
        copy_last(cache, 0, p)
    if mirror:
        alias = runner.stream(depth, p, cap)
        assert torch.equal(alias.step(prefix, last=True, return_logits=True), first)
        finalize(alias, True, p, cap)
        for (layer, slot), bank in alias.storage.items():
            assert torch.equal(bank[:, :p], cache.storage[layer, slot][:, :p])
            if layer in runner.core:
                assert bank.data_ptr() == alias.storage[layer, depth - 1].data_ptr()
    equal_logits = int(mirror)
    first_strict_boundary = None
    while True:
        reason = stop_reason(tk, tokens, eos)
        if reason and first_strict_boundary is None:
            first_strict_boundary = len(tokens)
        if relaxed and reason == "boundary":
            tail = tk.decode(tokens[-8:], skip_special_tokens=False)
            if "\nQ:" not in tail and "\nQuestion:" not in tail:
                reason = None
        if reason or len(tokens) == limit:
            break
        pos = cache.end
        logits = cache.step(tokens[-1:], last=True, return_logits=True)
        if mirror:
            other = alias.step(tokens[-1:], last=True, return_logits=True)
            assert torch.equal(logits, other), (row["id"], len(tokens))
            equal_logits += 1
        if shared_gen:
            copy_last(cache, pos, pos + 1)
        tokens.append(int(logits.argmax()))
    if mirror or relaxed:
        assert tokens[: len(archived)] == archived
        if row["arms"][archived_layout]["reason"] != "limit":
            assert first_strict_boundary == len(archived)
    if mirror:
        assert len(tokens) == len(archived)
    text = tk.decode(tokens, skip_special_tokens=False)
    answer = score(text, reason or "limit")
    return dict(
        tokens=tokens,
        reason=reason or "limit",
        answer=answer,
        correct=answer is not None and Decimal(answer) == Decimal(row["gold"]),
        identical_logit_vectors=equal_logits,
        original_length=len(archived),
        first_strict_boundary=first_strict_boundary,
    )


def official_parcae(runner, ids, row, tk, eos, free):
    # Same initial state at every physical position as the archived baseline.
    outputs = row["arms"]["full"]["tokens"]
    runner.seed(row["id"], len(ids) + 256)
    path = ids + outputs[:-1]
    model = runner.model.m
    with patch.object(
        model,
        "initialize_state",
        lambda embeds: runner.init[: embeds.size(1)].unsqueeze(0),
    ):
        options = dict(num_steps_pair=torch.tensor([8, 0]), return_logits=True)
        if free:
            tokens = []
            reason = None
            while len(tokens) < 256 and reason is None:
                prefix = torch.tensor([ids + tokens], device="cuda")
                tokens.append(int(model(prefix, **options)["logits"][0, -1].argmax()))
                reason = stop_reason(tk, tokens, eos)
            answer = score(
                tk.decode(tokens, skip_special_tokens=False), reason or "limit"
            )
            return dict(
                tokens=tokens,
                reason=reason or "limit",
                answer=answer,
                correct=answer is not None and Decimal(answer) == Decimal(row["gold"]),
            )
        logits = model(torch.tensor([path], device="cuda"), **options)["logits"]
    picks = logits[0, len(ids) - 1 :].argmax(-1).tolist()
    assert len(picks) == len(outputs)
    return dict(
        positions=len(outputs),
        matches=sum(a == b for a, b in zip(picks, outputs)),
        first_matches=picks[0] == outputs[0],
        different_positions=[
            j + 1 for j, (a, b) in enumerate(zip(picks, outputs)) if a != b
        ],
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["ouro-1.4b", "parcae-770m"])
    parser.add_argument("weights", type=Path)
    parser.add_argument(
        "mode",
        choices=[
            "factorial",
            "mirror",
            "relax",
            "relax_cap_tail",
            "official",
            "official_free",
        ],
    )
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    a = parser.parse_args()
    torch.set_num_threads(1)
    rows = records(a.model)
    archive = "full" if a.model == "parcae-770m" else "terminal"
    if a.mode == "factorial":
        assert a.model == "ouro-1.4b"
    if a.mode in ("official", "official_free"):
        assert a.model == "parcae-770m"
    if a.mode == "official_free":
        rows = rows[:16]
    if a.mode == "mirror":
        assert a.model == "ouro-1.4b"
        rows = rows[:8]
    # The two Ouro shards of the stop audit jointly cover every original question.
    if a.mode == "relax_cap_tail":
        assert a.model == "ouro-1.4b"
        rows = [r for r in rows if r["arms"][archive]["reason"] == "limit"][16:]
    if a.mode == "relax":
        if a.model == "parcae-770m":
            rows = [r for r in rows if r["arms"][archive]["reason"] == "limit"]
        else:
            capped = [r["id"] for r in rows if r["arms"][archive]["reason"] == "limit"][
                :16
            ]
            rows = [
                r
                for r in rows
                if r["id"] in capped or r["arms"][archive]["reason"] == "boundary"
            ]
    runs = ("prompt_only", "generated_only") if a.mode == "factorial" else (a.mode,)
    if a.mode == "relax_cap_tail":
        runs = ("relax",)
    runner = NativeRunner(a.model, a.weights)
    tk = Tokenizer.from_file(str(a.weights / "tokenizer.json"))
    cfg = json.loads((a.weights / "config.json").read_text())
    eos = {1} if a.model == "parcae-770m" else {cfg["eos_token_id"]}
    questions = read_rows(ROOT / "data/gsm8k_test.jsonl")
    prompt = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    AUDIT.mkdir(exist_ok=True)
    out = AUDIT / f"{a.model}-{a.mode}-{a.shard}.jsonl"
    prior = AUDIT.glob(f"{a.model}-{a.mode}-*.jsonl") if a.shards == 1 else [out]
    done = {r["id"] for path in prior for r in read_rows(path)}
    for j, r in enumerate(rows):
        if j % a.shards != a.shard or r["id"] in done:
            continue
        text = prompt["examples"] + prompt["template"].format(
            question=questions[r["id"]]["question"]
        )
        ids = tk.encode(text, add_special_tokens=False).ids
        if runner.bos is not None:
            ids.insert(0, runner.bos)
        assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == r["prompt_sha"]
        record = dict(
            id=r["id"], model=a.model, gold=r["gold"], prompt_sha=r["prompt_sha"]
        )
        for condition in runs:
            record[condition] = (
                official_parcae(runner, ids, r, tk, eos, condition == "official_free")
                if condition in ("official", "official_free")
                else generate(runner, ids, r, tk, eos, condition)
            )
        with out.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(j, r["id"], flush=True)


if __name__ == "__main__":
    main()
