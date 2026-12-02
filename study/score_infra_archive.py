"""Rescore matched, timed autoregressive and LoopSpec mathematical completions."""

import argparse
import csv
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

from math_verify import LatexExtractionConfig, parse, verify
from functools import lru_cache

NUM = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
FINAL = re.compile(
    r"(?:the (?:final )?answer is|(?:final )?answer\s*:|####)\s*[:=]?\s*[$£€]?\s*("
    + NUM
    + r")",
    re.I,
)


def last_box(text):
    for m in reversed(list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))):
        depth = 1
        for i in range(m.end(), len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                return text[m.end() : i]


@lru_cache(maxsize=15000)
def parse_math(s):
    return parse(
        "$" + s + "$",
        extraction_config=[LatexExtractionConfig()],
        extraction_mode="first_match",
    )


def grade(ds, text, gold, capped):
    if "<think>" in text and "</think>" not in text:
        return "", False
    text = text.rsplit("</think>", 1)[-1]
    text = re.split(
        r"\n\s*(?:Q:|Question:|Problem:)|<\|im_end\|>|<\|endoftext\|>|<\|end_turn\|>",
        text,
        maxsplit=1,
    )[0]
    if ds == "gsm8k":
        boxed = last_box(text)
        if boxed:
            numeric_box = re.fullmatch(r"\s*\$?(" + NUM + r")\s*", boxed)
            if numeric_box:
                v = numeric_box[1].replace(",", "")
                return v, Decimal(v) == Decimal(
                    gold.rsplit("####", 1)[1].strip().replace(",", "")
                )
        text = text.replace("**", "")
        matches = list(FINAL.finditer(text))
        if not matches:
            return "", False
        match = matches[-1]
        v = match[1].replace(",", "")
        if capped and not text[match.end() :].strip():
            return "", False
        return v, Decimal(v) == Decimal(
            gold.rsplit("####", 1)[1].strip().replace(",", "")
        )
    v = last_box(text)
    if not v:
        return "", False
    target = last_box(gold) or gold.strip()
    if target.strip() == v.strip():
        return v, True
    g, p = parse_math(target), parse_math(v)
    return v, bool(g and p and verify(g, p))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    all_rows = []
    manifests = []
    for ds in ("gsm8k", "math500"):
        inp = a.archive / "inputs" / (ds + ".jsonl")
        digest = hashlib.sha256(inp.read_bytes()).hexdigest()
        questions = [json.loads(s) for s in inp.read_text().splitlines()]
        assert (
            len(questions)
            == len({q["source_id"] for q in questions})
            == {"gsm8k": 300, "math500": 500}[ds]
        )
        for model in ("ouro-1.4b", "ouro-2.6b", "huginn-3.5b"):
            for arm in ("ar", "loopspec-dual"):
                run = a.archive / "runs" / f"{model}-{ds}-{arm}"
                file = run / "requests.jsonl"
                sha = hashlib.sha256(file.read_bytes()).hexdigest()
                meta = json.loads((run / "metadata.json").read_text())
                assert (
                    meta["inputs_sha256"] == digest
                    and meta["max_new_tokens"] == 512
                    and meta["batch_size"] == 1
                )
                assert (
                    json.loads((run / "complete.json").read_text())["requests_sha256"]
                    == sha
                )
                manifests.append(
                    dict(
                        model=model,
                        dataset=ds,
                        mode=arm,
                        revision=meta["model"]["revision"],
                        gpu=meta["gpu"],
                        dtype=meta["dtype"],
                        requests_sha256=sha,
                        inputs_sha256=digest,
                    )
                )
                records = [json.loads(s) for s in file.read_text().splitlines()]
                for r, q in zip(records, questions, strict=True):
                    assert (
                        r["source_id"] == q["source_id"]
                        and r["prompt_sha256"] == q["prompt_sha256"]
                    )
                    stats = r["stats"]
                    capped = r["stop_reason"] == "length"
                    assert r["stop_reason"] in ("length", "eos"), r["stop_reason"]
                    pred, correct = grade(ds, r["text"], q["gold"], capped)
                    all_rows.append(
                        dict(
                            dataset=ds,
                            model=model,
                            item=r["source_id"],
                            mode=arm,
                            correct=int(correct),
                            answer=pred,
                            capped=int(capped),
                            prompt_sha256=r["prompt_sha256"],
                            output_sha256=hashlib.sha256(
                                json.dumps(r["tokens"]).encode()
                            ).hexdigest(),
                            output_tokens=len(r["tokens"]),
                            prefill_s=stats["prefill_s"],
                            decode_s=stats["decode_s"],
                            first_accepted=stats.get("accepted_first", 0),
                            second_accepted=stats.get("accepted_second", 0),
                            loop_steps=stats["calls"],
                            first_proposals=stats.get("first_proposals", 0),
                            second_proposals=stats.get("second_proposals", 0),
                        )
                    )
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    a.out.with_suffix(".json").write_text(json.dumps(manifests, indent=2) + "\n")


if __name__ == "__main__":
    main()
