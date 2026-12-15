"""CPU checks of stored Dory prompts, answer boundaries and question-side sites."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from arithmetic_transfer import ARMS, encode_group
from data import ROOT
from early_late_inputs import prompt as retrieval_prompt
from latent_positions import prompt_for
from loop_steer2 import twohop_prompt
from token_positions import prompt_text

NAME = "dory1.0-4b-bf16"


def main(weights):
    tk = AutoTokenizer.from_pretrained(weights)
    backend = tk.backend_tokenizer
    def encode(s):
        return backend.encode(s, add_special_tokens=False).ids
    question = "What is two plus three?"
    off = tk.apply_chat_template([dict(role="user", content=question)], tokenize=False,
                                enable_thinking=False, add_generation_prompt=True)
    on = prompt_for(question, NAME, tk)
    assert off.endswith("<think></think>") and on.endswith("<think>\n")
    direct = prompt_text(question, "direct", NAME, tk)
    worked = prompt_text(question, "worked", NAME, tk)
    short = twohop_prompt(question, NAME, tk)
    assert direct.endswith("<think></think>\nThe answer is ")
    assert worked.endswith("<think></think>\n")
    assert short.endswith("<think></think>\nThe answer is")
    result = dict(template_sha256=hashlib.sha256((weights / "chat_template.jinja").read_bytes()).hexdigest(),
                  boundary_examples={k: dict(suffix=v[-65:], last_ids=encode(v)[-10:])
                     for k, v in (("native_no_thinking", off), ("native_thinking", on),
                                  ("legacy_direct", direct), ("legacy_worked", worked),
                                  ("legacy_short_answer", short))})
    pairs = [json.loads(s) for s in (ROOT / "results/arithmetic_transfer/pairs.jsonl").read_text().splitlines()]
    sites = 0
    for pair in pairs:
        groups = encode_group(pair, tk, NAME)
        for arm, group in zip(ARMS, groups, strict=True):
            text = backend.decode(group["ids"], skip_special_tokens=False)
            assert text.endswith("</think>\nThe answer is ")
            corrected = text.replace("</think>\n", "</think>", 1)
            ids = encode(corrected)
            assert [encode(corrected + str(d))[-1] for d in range(10)] == group["digits"]
            assert all(encode(corrected + str(d))[:-1] == ids for d in range(10))
            if group["site"] is not None:
                site = group["site"]
                assert ids[:site+1] == group["ids"][:site+1]
                sites += 1
    result["arithmetic_transfer"] = dict(pairs=len(pairs), arms_per_pair=len(ARMS),
        question_side_prefix_checks=sites, digit_extension_aligned=True)
    base = ROOT / "results/early_late_loop"
    counts = Counter()
    blanks = Counter()
    for line in (base / "inputs/eval.jsonl").open():
        item = json.loads(line)
        path = base / "eval" / NAME / "trace" / (item["id"] + ".json.gz")
        with gzip.open(path, "rt") as stream:
            archived = json.load(stream)
        text = retrieval_prompt(item)
        ids = encode(text)
        full = encode(text + " " + item["answer"])
        assert "</think>" not in text
        assert archived["prompt_ids"] == ids and full[:len(ids)] == ids
        assert archived["gold_ids"] == full[len(ids):]
        counts[item["dataset"]] += 1
        blanks[item["dataset"]] += not backend.decode([full[len(ids)]]).strip()
    result["early_late_archived_prompts_and_targets_exact"] = dict(counts)
    result["early_late_first_target_is_whitespace"] = dict(blanks)
    counts = Counter()
    path = ROOT / "results/section5_grid/corpus/texts.jsonl.gz"
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            assert "<|im_start|>assistant" not in row["text"]
            assert "</think>" not in row["text"]
            enc = backend.encode(row["text"], add_special_tokens=False)
            assert len(enc.ids) == len(enc.offsets) > 1
            # Text.__init__ uses inputs[:-1], targets[1:]; no chat boundary is added.
            counts[row["dataset"]] += 1
    result["section5_plain_text_corpus_rows"] = dict(counts)
    protocols = {}
    for label in ("kv_rounds/dory1.0-4b-bf16", "serving_budget/model_budgets", "serving_latency"):
        path = ROOT / "results" / label / "protocol.json"
        data = json.loads(path.read_text())
        data = data.get("workload", data)
        assert data["template"] == "Q: {question}\nA:"
        assert "</think>" not in data["examples"]
        protocols[label] = dict(template=data["template"], sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    result["frozen_plain_text_protocols"] = protocols
    result["limits"] = ["Original MQuAKE-CF-3k-v2 source is absent; two-hop steering has source-level checks only.",
        "Natural-profile responses.jsonl is absent; its template and label/replay indexing were inspected in source.",
        "This is a boundary/index audit, not an independent rerun of historical intervention effects."]
    files = [Path(__file__), ROOT / "arithmetic_transfer.py", ROOT / "loop_steer2.py",
             ROOT / "latent_positions.py", ROOT / "natural_roles.py", ROOT / "early_late_extended.py",
             ROOT / "early_late_inputs.py", ROOT / "section5_grid_measure.py",
             ROOT / "section5_corpus_training.py", ROOT / "serving_quality.py"]
    result["source_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    dest = ROOT / "results/dory_prompt_audit"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "templates_and_positions.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    main(parser.parse_args().weights)
