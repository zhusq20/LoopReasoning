"""Develop budgets, then score complete free-form answers on MATH-500 and Qasper."""

import argparse
import asyncio
import collections
import gzip
import hashlib
import json
import re
import string
import tarfile
import time
from pathlib import Path

import aiohttp
import numpy as np
from transformers import AutoTokenizer

from inkling_moe_eval import problems
from score_infra_archive import grade

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/inkling_serving"
MATH_PROMPT = r"Solve this problem concisely. Show your reasoning and put the final answer in \boxed{}."
DOC_PROMPT = (
    "Answer the question using the research paper. Give a concise answer. "
    'If the paper does not answer the question, reply "unanswerable".'
)


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def f1(prediction, refs):
    pred = normalize(prediction)
    scores = []
    for ref in refs:
        gold = normalize(ref)
        matches = sum((collections.Counter(pred) & collections.Counter(gold)).values())
        scores.append(2 * matches / (len(pred) + len(gold)) if matches else 0.0)
    return max(scores)


def document(row, context, question, answers):
    return dict(
        id=row,
        prompt=f"{DOC_PROMPT}\n\nPaper:\n{context}\n\nQuestion: {question}\nAnswer:",
        answers=answers,
        doc_id=hashlib.sha256(context.encode()).hexdigest(),
    )


def samples(data, dev, task):
    if task == "math" and dev:
        questions = [
            json.loads(s)
            for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()[:20]
        ]
        return [
            dict(
                id=f"gsm8k-{i}",
                prompt=q["question"] + "\n" + MATH_PROMPT,
                answers=[q["answer"].split("####")[-1].strip()],
            )
            for i, q in enumerate(questions)
        ]
    if task == "math":
        return [
            dict(
                id=q["unique_id"],
                prompt=q["problem"] + "\n" + MATH_PROMPT,
                answers=[q["answer"]],
            )
            for q in problems(data / "math500.jsonl")
        ]
    test = [json.loads(s) for s in (data / "qasper.jsonl").read_text().splitlines()]
    if not dev:
        assert len(test) == len({q["_id"] for q in test}) == 200
        return [
            document(q["_id"], q["context"], q["input"], q["answers"]) for q in test
        ]
    with tarfile.open(data / "qasper-dev.tgz") as t:
        papers = json.load(t.extractfile("qasper-train-v0.3.json"))
    rows = []
    for key, p in papers.items():
        if any(p["title"].casefold() in q["context"][:500].casefold() for q in test):
            continue
        q = p["qas"][0]
        if q["question"] in {x["input"] for x in test}:
            continue
        context = "\n".join(
            [p["title"], p["abstract"]]
            + [s for sec in p["full_text"] for s in sec["paragraphs"]]
        )
        refs = []
        for entry in q["answers"]:
            a = entry["answer"]
            refs.append(
                "unanswerable"
                if a["unanswerable"]
                else ("yes" if a["yes_no"] else "no")
                if a["yes_no"] is not None
                else a["free_form_answer"] or ", ".join(a["extractive_spans"])
            )
        rows.append(document(key, context, q["question"], refs))
        if len(rows) == 20:
            break
    return rows


def prompt_ids(tokenizer, inkling, text):
    msgs = [dict(role="user", content=text)]
    if inkling:
        encoded = tokenizer.apply_chat_template(
            msgs, tokenize=False, reasoning_effort="none"
        )
        encoded += "<|message_model|><|content_text|>"
    else:
        encoded = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    return tokenizer.encode(encoded, add_special_tokens=False)


async def request(session, port, ids, cap, stops):
    body = dict(
        model="experiment",
        prompt=ids,
        max_tokens=cap,
        temperature=0,
        return_token_ids=True,
        stop_token_ids=stops,
    )
    start = time.perf_counter()
    async with session.post(
        f"http://127.0.0.1:{port}/v1/completions", json=body
    ) as response:
        if response.status != 200:
            raise RuntimeError((response.status, (await response.text())[:500]))
        out = await response.json()
    elapsed = time.perf_counter() - start
    choice = out["choices"][0]
    assert out["usage"]["prompt_tokens"] == len(ids)
    return dict(
        text=choice["text"],
        tokens=choice["token_ids"],
        stop=choice["finish_reason"],
        elapsed_s=elapsed,
    )


async def evaluate(session, a, tk, dev, task, cap):
    from inkling_moe_eval import save

    phase = "dev" if dev else "test"
    path = a.out / "quality" / a.name / f"{phase}-{task}-{cap}.json.gz"
    if path.exists():
        with gzip.open(path, "rt") as f:
            obj = json.load(f)
        return obj["mean"]
    rows = samples(a.data, dev, task)
    stops = (
        [
            tk.convert_tokens_to_ids(k)
            for k in ("<|end_message|>", "<|content_model_end_sampling|>")
        ]
        if a.inkling
        else []
    )
    for r in rows:
        r["ids"] = prompt_ids(tk, a.inkling, r["prompt"])
        # Keep the whole question and document. Fail if the serving context is too small.
        assert len(r["ids"]) + cap <= a.context, (r["id"], len(r["ids"]))
    rows.sort(key=lambda r: (len(r["ids"]), r["id"]))
    chunks = path.parent / (path.stem + ".parts")
    for i in range(0, len(rows), a.batch):
        file = chunks / f"{i}.json"
        if file.exists():
            continue
        batch = rows[i : i + a.batch]
        start = time.perf_counter()
        replies = await asyncio.gather(
            *(request(session, a.port, r["ids"], cap, stops) for r in batch)
        )
        elapsed = time.perf_counter() - start
        items = []
        for r, o in zip(batch, replies, strict=True):
            score = (
                float(
                    grade("math500", o["text"], r["answers"][0], o["stop"] == "length")[
                        1
                    ]
                )
                if task == "math"
                else f1(o["text"], r["answers"])
            )
            items.append(
                dict(
                    id=r["id"],
                    doc_id=r.get("doc_id", r["id"]),
                    prompt_tokens=len(r["ids"]),
                    score=score,
                    **o,
                )
            )
        save(file, dict(seconds=elapsed, items=items))
    parts = [
        json.loads((chunks / f"{i}.json").read_text())
        for i in range(0, len(rows), a.batch)
    ]
    items = [r for part in parts for r in part["items"]]
    assert [r["id"] for r in rows] == [r["id"] for r in items]
    avg = float(np.mean([r["score"] for r in items]))
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "wt") as f:
        json.dump(
            dict(
                mean=avg,
                seconds=sum(p["seconds"] for p in parts),
                batch=a.batch,
                items=items,
            ),
            f,
        )
    tmp.replace(path)
    for file in chunks.glob("*.json"):
        file.unlink()
    chunks.rmdir()
    print(a.name, phase, task, cap, avg, flush=True)
    return avg


async def main(a):
    from inkling_moe_eval import save

    tk = AutoTokenizer.from_pretrained(a.weights)
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(force_close=True),
        timeout=aiohttp.ClientTimeout(total=900),
    ) as s:
        if a.budgets_from:
            budgets = json.loads(a.budgets_from.read_text())
        else:
            budgets = {}
            for task, caps in [("math", (384, 768)), ("doc", (64, 128))]:
                means = [await evaluate(s, a, tk, True, task, cap) for cap in caps]
                budgets[task] = next(
                    c for c, m in zip(caps, means) if m >= max(means) - 0.010000001
                )
        save(a.out / "quality" / a.name / "budgets.json", budgets)
        for task, cap in budgets.items():
            await evaluate(s, a, tk, False, task, cap)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--inkling", action="store_true")
    p.add_argument(
        "--budgets-from",
        type=Path,
        help="Use the matched shared checkpoint’s selected budgets for the layout control.",
    )
    p.add_argument("--context", type=int, default=24576)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=OUT)
    asyncio.run(main(p.parse_args()))
