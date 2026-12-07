"""Paired direct and written-first-part evaluation on original multipart exam questions."""
import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from coda_trajectory import ink_steps
from data import ROOT
from inkling_batch import PackedPrompt
from latent_positions import stops_for

DEST = ROOT / "results" / "exam_loops"
DATA = ROOT / "data" / "exam_loops.json"
WEIGHTS = ROOT.parent.parent / "models" / "tml-d24-varloop-research"
LIMIT = 24


def prefix(tk, question, part=None, written=None):
    context = question
    if written is not None:
        context += "\nYour previous answer to part (A): " + written
    target = f" to part ({part})" if part else ""
    context += f"\nGive only the answer{target}, as a number or exact numerical expression. Omit units and explanation."
    rendered = tk.apply_chat_template([dict(role="user", content=context)], tokenize=False,
                                      reasoning_effort="none")
    rendered += "<|message_model|><|content_text|>The answer is "
    return tk.encode(rendered, add_special_tokens=False)


def ids_for_numbers(tk):
    before = "The answer is "
    enc = lambda s: tk.encode(s, add_special_tokens=False)
    ids = enc(before)
    tail = [enc(before + str(i)) for i in range(1000)]
    assert all(z[:-1] == ids for z in tail)
    return [z[-1] for z in tail]


def save_npz(path, **fields):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **fields)
    tmp.replace(path)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def trace(model, tk, prompts, nums, verify=False):
    out, hidden = [], []
    for logits, msg in ink_steps(model, [{"ids": p} for p in prompts], 5, tk.eos_token_id,
                                 verify, read_depths={1, 2, 3, 4, 5}):
        out.append(logits[:, nums].cpu().numpy())
        hidden.append(msg.half().cpu().numpy())
    return np.stack(out, axis=1), np.stack(hidden, axis=1)


@torch.inference_mode()
def complete(model, tk, prompts, depth, stops):
    outputs = [[] for _ in prompts]
    done = [False] * len(prompts)
    for _ in range(LIMIT):
        active = [j for j, flag in enumerate(done) if not flag]
        if not active:
            break
        rows = [{"ids": prompts[j] + outputs[j]} for j in active]
        logits, _ = next(ink_steps(model, rows, depth, tk.eos_token_id, False,
                                   read_depths={depth}))
        for j, t in zip(active, logits.argmax(-1).tolist(), strict=True):
            outputs[j].append(t)
            done[j] = t in stops or "\n" in tk.decode(outputs[j])
    return [dict(text=tk.decode(ids, skip_special_tokens=True).split("\n")[0].strip(),
                 generated_ids=ids, ended=flag) for ids, flag in zip(outputs, done, strict=True)]


def calibration(model, tk, nums, batch):
    raw = (ROOT / "data/gsm8k_test.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
    pool = []
    for i, row in enumerate(map(json.loads, raw.splitlines())):
        answer = row["answer"].split("#### ")[-1].strip()
        if re.fullmatch(r"(?:0|[1-9]\d{0,2})", answer):
            pool.append((i, row["question"], int(answer)))
    random.Random(20261128).shuffle(pool)
    # The first 384 questions train the reader; the next 128 are independent validation.
    pool = pool[:512]
    for start in range(0, len(pool), batch):
        path = DEST / f"cal_{start:03d}.npz"
        chunk = pool[start:start + batch]
        if path.exists():
            with np.load(path) as f:
                assert list(f["id"]) == [i for i, _, _ in chunk]
            continue
        prompts = [prefix(tk, q) for _, q, _ in chunk]
        scores, hidden = trace(model, tk, prompts, nums, verify=start == 0)
        save_npz(path, id=[i for i, _, _ in chunk], gold=[a for _, _, a in chunk],
                 hidden=hidden, numeric_logits=scores)
        print("calibration", start + len(chunk), flush=True)


def exam(model, tk, nums, batch):
    data = json.loads(DATA.read_text())
    protocol = json.loads((DEST / "protocol.json").read_text())
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == protocol["dataset_sha256"]
    stops = set(stops_for(tk, tk.backend_tokenizer, WEIGHTS))
    message_end = tk.backend_tokenizer.token_to_id("<|end_message|>")
    assert message_end is not None
    stops.add(message_end)
    for start in range(0, len(data), batch):
        chunk = data[start:start+batch]
        path = DEST / f"exam_msg_{start:03d}.json"
        state_path = path.with_suffix(".npz")
        if path.exists() and state_path.exists():
            assert [r["id"] for r in json.loads(path.read_text())] == [r["id"] for r in chunk]
            continue
        questions = [r["stem"]+"\n(A) "+r["a"]+"\n(B) "+r["b"] for r in chunk]
        prompts_a = [prefix(tk, q, "A") for q in questions]
        a = complete(model, tk, prompts_a, 1, stops)
        prompts_b = [prefix(tk, q, "B") for q in questions]
        prompts_written = [prefix(tk, q, "B", resp["text"]) for q,resp in zip(questions,a,strict=True)]
        records = [dict(id=r["id"], first=x) for r,x in zip(chunk,a,strict=True)]
        fields = {"ids": np.array([r["id"] for r in chunk])}
        for arm, prompts in [("first", prompts_a), ("direct", prompts_b), ("written", prompts_written)]:
            scores, hidden = trace(model, tk, prompts, nums, verify=start==0 and arm=="direct")
            fields[arm+"_hidden"], fields[arm+"_numeric_logits"] = hidden, scores
            for rec, p in zip(records, prompts, strict=True):
                rec[arm+"_prompt_ids"] = p
            if arm != "first":
                for d in (1, 5):
                    for rec, result in zip(records, complete(model, tk, prompts, d, stops), strict=True):
                        rec[f"{arm}_{d}"] = result
        save_npz(state_path, **fields)
        write_json(path,records)
        print("exams",start + len(chunk),flush=True)


def corrected_first(model, tk, batch):
    """Replace only incorrect A answers with a correct value from the exam key."""
    from score_exam_loops import score
    data = json.loads(DATA.read_text())
    config = json.loads((DEST / "corrected_first_protocol.json").read_text())
    assert config["dataset_sha256"] == hashlib.sha256(DATA.read_bytes()).hexdigest()
    stops = set(stops_for(tk, tk.backend_tokenizer, WEIGHTS))
    stops.add(tk.backend_tokenizer.token_to_id("<|end_message|>"))
    for start in range(0, len(data), batch):
        chunk = data[start:start+batch]
        main_path = DEST / f"exam_msg_{start:03d}.json"
        # Allows the checkpoint to load while the independent main run finishes.
        deadline = time.monotonic() + 600
        while not main_path.exists() and time.monotonic() < deadline:
            time.sleep(2)
        primary = json.loads(main_path.read_text())
        out, prompts, indices = [], [], []
        for i, (r, rec) in enumerate(zip(chunk, primary, strict=True)):
            assert rec["id"] == r["id"]
            correct = score(r, "first", rec["first"])[1]
            supplied = rec["first"]["text"] if correct else config["official_a"][r["id"]]
            assert score(r, "first", {"text":supplied,"ended":True})[1]
            out.append(dict(id=r["id"],supplied_a=supplied,original_a_correct=correct))
            if correct:
                for d in (1,5):
                    out[-1][f"corrected_{d}"] = rec[f"written_{d}"]
            else:
                q = r["stem"]+"\n(A) "+r["a"]+"\n(B) "+r["b"]
                prompts.append(prefix(tk,q,"B",supplied))
                out[-1]["prompt_ids"] = prompts[-1]
                indices.append(i)
        for d in (1,5):
            for i, result in zip(indices, complete(model,tk,prompts,d,stops), strict=True):
                out[i][f"corrected_{d}"] = result
        write_json(DEST / f"corrected_{start:03d}.json", out)
        print("corrected",start+len(chunk),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["calibration", "exam", "corrected_first"])
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    tk = AutoTokenizer.from_pretrained(WEIGHTS)
    model = PackedPrompt(WEIGHTS)
    nums = ids_for_numbers(tk)
    if args.phase == "corrected_first":
        corrected_first(model,tk,args.batch)
    else:
        (calibration if args.phase=="calibration" else exam)(model, tk, nums, args.batch)
