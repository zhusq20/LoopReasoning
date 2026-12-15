"""Continue greedy answers that started with formatting characters."""

import argparse
import hashlib
import re
from pathlib import Path

import torch
from review2_inkling import ARCH, CHECKPOINTS, OUT, load_engine, questions
from score_review2 import save
from score_review2_inkling import read


def formatting(text):
    return bool(re.fullmatch(r"[\s\u200b\ufeff$]+", text))


def continue_answer(engine, q, first, depth):
    ids = [first]
    digits = []
    status = "unfinished"
    for _ in range(9):
        seq = q["ids"] + ids
        for logits, _ in engine.run([seq], depth, [[len(seq) - 1]]):
            pass
        token = int(logits[0][0].argmax())
        ids.append(token)
        text = engine.texts[token] if token < len(engine.texts) else ""
        if not digits and formatting(text):
            if len(ids) > 3:
                status = "format_limit"
                break
            continue
        is_digit = (text if digits else text.lstrip())[:1].isdigit()
        if not is_digit:
            status = "done" if digits else "nonnumeric"
            break
        if len(digits) >= 6:
            status = "truncated"
            break
        digits.append(token)
    assert status != "unfinished"
    number = ""
    if status == "done":
        number = re.match(r"\d+", engine.backend.decode(digits).lstrip())[0]
    return dict(
        first=first,
        token_ids=" ".join(map(str, ids)),
        status=status,
        number=number,
        correct=number == q["values"][-1],
    )


@torch.inference_mode()
def check(variant, path):
    raw = read(variant, "math")
    lock = CHECKPOINTS[variant]
    assert raw["metadata"]["revision"] == lock["revision"]
    for filename, digest in lock["files_sha256"].items():
        with (path / filename).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    engine = load_engine(ARCH, path)
    result = []
    for q in questions(engine):
        k = q["key"]
        for j, ans in enumerate(raw["greedy"][k]):
            if ans["how"] != "nonnumeric" or not formatting(ans["text"]):
                continue
            first = raw["first"][k][j][0]
            assert engine.texts[first] == ans["text"]
            result.append(
                dict(
                    variant=variant,
                    key=k,
                    loop=j + 1,
                    gold=q["values"][-1],
                    **continue_answer(engine, q, first, j + 1),
                )
            )
    save(OUT / f"{variant}_format.csv", result)
    print("complete", variant, len(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=CHECKPOINTS)
    parser.add_argument("weights", type=Path)
    a = parser.parse_args()
    check(a.variant, a.weights)
