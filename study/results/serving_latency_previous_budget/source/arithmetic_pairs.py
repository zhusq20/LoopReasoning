"""Matched two-step SVAMP variants for a five-checkpoint intervention pilot."""
import ast
import hashlib
import json
import operator
import random
import re
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "results" / "arithmetic_transfer"
NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")
OPS = {ast.Add: ("+", operator.add), ast.Sub: ("-", operator.sub),
       ast.Mult: ("*", operator.mul), ast.Div: ("/", operator.truediv)}
SEED = 28112026
# Source-specific quantity constraints beyond the equation's final total.
LIMITS = {"chal-998": lambda a,b,c: c <= b,  # sprouts per bed <= seeds planted
          "chal-25": lambda a,b,c: a+b-c <= a,  # only old figures removed
          "chal-891": lambda a,b,c: c <= a,  # picked tomatoes
          "chal-136": lambda a,b,c: c <= b}  # picked potatoes


def operation(symbol, left, right):
    return dict(OPS.values())[symbol](Fraction(left), Fraction(right))


def components(item):
    """Require three distinct explicit operands, with the outer operand occurring last."""
    question = item["Body"].strip() + " " + item["Question"].strip()
    mentions = NUMBER.findall(question)
    if len(mentions) != 3 or len(set(mentions)) != 3 or not all(n.isdigit() for n in mentions):
        return
    expr = ast.parse(item["Equation"].strip(), mode="eval").body
    if not isinstance(expr, ast.BinOp):
        return
    left_inner = isinstance(expr.left, ast.BinOp)
    inner, last = (expr.left, expr.right) if left_inner else (expr.right, expr.left)
    if not isinstance(last, ast.Constant) or not isinstance(inner, ast.BinOp):
        return
    if not all(isinstance(n, ast.Constant) for n in (inner.left, inner.right)):
        return
    a, b, c = map(int, mentions)
    if {a, b} != {inner.left.value, inner.right.value} or c != last.value:
        return
    op1, op2 = OPS[type(inner.op)][0], OPS[type(expr.op)][0]
    reverse_first = a != inner.left.value
    def mid(x, y):
        return operation(op1, y, x) if reverse_first else operation(op1, x, y)
    def final(m, z):
        return operation(op2, m, z) if left_inner else operation(op2, z, m)
    if mid(a, b) <= 0 or final(mid(a,b), c) != Fraction(str(item["Answer"])):
        return
    return question, op1, op2, left_inner, mid, final


def sample_pair(item, rng):
    parsed = components(item)
    if parsed is None:
        return
    question, op1, op2, left_inner, mid, final = parsed
    by_mid = defaultdict(list)
    for x, y in product(range(1,10), repeat=2):
        m = mid(x,y)
        if m.denominator == 1 and 1 <= m <= 9:
            by_mid[int(m)].append((x,y))
    values = list(by_mid)
    if len(values) < 2:
        return
    for _ in range(5000):
        m, d = rng.sample(values, 2)
        a, b = rng.choice(by_mid[m])
        u, v = rng.choice(by_mid[d])
        s, t = rng.choice(by_mid[m])
        c, w = rng.sample(range(1,10),2)
        if any(x == y for x,y in ((a,u),(b,v),(a,s),(b,t))):
            continue
        gold, cf, donor, sham = final(m,c), final(d,c), final(d,w), final(m,w)
        if any(z.denominator != 1 or not 1 <= z <= 9 for z in (gold,cf,donor,sham)):
            continue
        if len({gold,cf,donor}) != 3 or cf in (sham, m, d, c, w, a, b, u, v, s, t):
            continue
        def render(nums):
            each = iter(map(str, nums))
            return NUMBER.sub(lambda _: next(each), question)
        crossed = render((u,v,c))
        left, right = (d,c) if left_inner else (c,d)
        prompts = dict(clean=render((a,b,c)), donor=render((u,v,w)), sham=render((s,t,w)),
                       crossed=crossed, explicit=f"What is {left} {op2} {right}?")
        return dict(id=item["ID"], source_question=question, source_equation=item["Equation"],
                    template=NUMBER.sub("#",question).lower(), operations=op1+op2,
                    clean_mid=m, donor_mid=d, clean_final=int(gold), cf=int(cf),
                    donor_final=int(donor), sham_final=int(sham), prompts=prompts)


def make_data():
    path = ROOT / "data" / "svamp.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e"
    items = json.loads(path.read_text())
    rng = random.Random(SEED)
    rng.shuffle(items)
    rows = []
    templates = set()
    for item in items:
        row = sample_pair(item, rng)
        if row and row["template"] not in templates:
            # These stories constrain a particular subset in addition to the final total.
            # Keep the selected source IDs and all other draws fixed when resampling.
            if row["id"] in LIMITS:
                valid = LIMITS[row["id"]]
                retry = random.Random(str(SEED)+row["id"])
                for _ in range(1000):
                    if row and all(valid(*map(int,NUMBER.findall(row["prompts"][arm])))
                                   for arm in ("clean","donor","sham","crossed")):
                        break
                    row = sample_pair(item,retry)
                else:
                    raise ValueError(f"Could not satisfy story constraints for {item['ID']}")
            templates.add(row["template"])
            rows.append(row)
        if len(rows) == 50:
            break
    assert len(rows) == 50
    return rows


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST/"pairs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in make_data()))
