"""The 714 direct-answer math items shared by every model, and answer-token helpers."""
import ast
import hashlib
import random
import re
from fractions import Fraction

from coda_more_math import calc, load_items as longer_items
from coda_trajectory import ROOT, items as two_step_items

NUMBER = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})*(?:\.\d+)?(?![\d.])")


def value(expr):
    """Exact value of an annotation expression, or None when it is not plain arithmetic."""
    try:
        return calc(ast.parse(expr, mode="eval").body, [])
    except (SyntaxError, AttributeError, KeyError, ValueError, ZeroDivisionError, TypeError):
        return None


def problem_numbers(question):
    out = []
    for s in NUMBER.findall(question):
        s = s.replace(",", "")
        if re.fullmatch(r"\d{1,3}", s) and str(int(s)) not in out:
            out.append(str(int(s)))
    return out


def is_dev(key):
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) / 2**256 < 0.2


def load_items():
    rows = []
    for r in two_step_items(ROOT/"data/gsm8k_test.jsonl"):
        if r["task"] != "GSM8K":
            continue
        exprs = [e.rsplit("=", 1)[0] for e in r["equations"]]
        rows.append(dict(dataset="GSM8K", id=r["id"], question=r["question"],
                         values=[r["mid"], r["final"]], exprs=exprs))
    for r in longer_items():
        rows.append(dict(dataset=r["dataset"], id=r["id"], question=r["question"],
                         values=list(r["values"]), exprs=list(r["exprs"])))
    out = []
    for r in rows:
        key = f"{r['dataset']}:{r['id']}"
        out.append(dict(key=key, steps=len(r["values"]), numbers=problem_numbers(r["question"]),
                        dev=is_dev(key), **r))
    return out


def substitute(expr, a, new):
    """Replace the single whole-number occurrence of a in expr, else None."""
    pattern = re.compile(rf"(?<![\d.]){re.escape(a)}(?![\d.])")
    if len(pattern.findall(expr)) != 1:
        return None
    return pattern.sub(new, expr)


def replacement(item):
    """(a, a', f(a')) for the last intermediate a of the final expression, or None."""
    a, final = item["values"][-2], item["values"][-1]
    expr = item["exprs"][-1]
    if substitute(expr, a, a) is None or value(expr) != Fraction(final):
        return None
    blocked = {a, final, *item["numbers"], *item["values"]}
    choices = []
    lo = 1 if len(a) == 1 else 10**(len(a)-1)
    for v in range(lo, 10**len(a)):
        new = str(v)
        if new in blocked:
            continue
        f = value(substitute(expr, a, new))
        if f is None or f.denominator != 1 or not 0 <= f <= 999:
            continue
        f = str(int(f))
        if f in blocked or f == new:
            continue
        choices.append((new, f))
    if not choices:
        return None
    new, f = random.Random(item["key"]).choice(choices)
    return a, new, f


def answer_tokens(backend, prompt, answer):
    """Prompt-prefix ids and answer ids, split where the first answer character's token starts."""
    text = prompt + answer
    enc = backend.encode(text, add_special_tokens=False)
    start = len(prompt)
    j = next(i for i, (lo, hi) in enumerate(enc.offsets) if hi > start and hi > lo)
    return enc.ids[:j], enc.ids[j:]


def check_value(item):
    """The final value and every expression agree with the stored values."""
    return all(value(e) == Fraction(v) for e, v in zip(item["exprs"], item["values"]))
