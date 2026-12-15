"""Score complete exam answers and read numbers from the saved recurrent states."""
import ast
import csv
import hashlib
import json
import math
import operator
import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/exam_loops"
DATA = ROOT / "data/exam_loops.json"
ARMS = ("first", "direct_1", "direct_5", "written_1", "written_5")


def numeric(s):
    """Evaluate a complete bounded arithmetic expression without executing input."""
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow}
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            val = float(node.value)
        elif isinstance(node, ast.Name) and node.id == "pi":
            val = math.pi
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" and len(node.args) == 1 and not node.keywords:
            val = math.sqrt(visit(node.args[0]))
        elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            val = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in ops:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 64:
                raise ValueError()
            val = ops[type(node.op)](left, right)
        else:
            raise ValueError()
        if not math.isfinite(val) or abs(val) > 1e20:
            raise ValueError()
        return val
    if len(s) > 200:
        raise ValueError()
    return visit(ast.parse(s, mode="eval").body)


def clean(text):
    s = text.strip().lower().strip("$ ").rstrip(".").strip()
    s = s.replace(r"\(", "").replace(r"\)", "").replace(r"\[", "").replace(r"\]", "")
    s = re.sub(r"^the answer is\s+", "", s).strip()
    if s.startswith(r"\boxed{") and s.endswith("}"):
        s = s[7:-1]
    s = re.sub(r"\s*(?:dollars?|cm(?:\^?[23]|[²³])?|m(?:\^?[23]|[²³])?|degrees?|seconds?)\s*$", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    s = s.replace(r"\pi", "pi").replace("π", "pi").replace("−","-").replace("×","*")
    s = s.replace(r"\times","*").replace(r"\cdot","*").replace(r"\,","").replace("^","**")
    for _ in range(3):
        s = re.sub(r"\\(?:tfrac|dfrac|frac)\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = re.sub(r"√\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", s).replace("√(", "sqrt(")
    s = s.replace("{","(").replace("}",")")
    return re.sub(r"(?<=[0-9)])\s*(?=pi|sqrt)", "*", s).strip()


def score(item, arm, reply):
    spec = item["gold_a" if arm == "first" else "gold_b"]
    s = clean(reply["text"])
    try:
        v = numeric(s)
    except (SyntaxError, ValueError, ArithmeticError, TypeError):
        return None, False
    ok = False
    for alt in spec.split(";"):
        if ":" in alt:
            lo, hi = map(float, alt.split(":"))
            ok |= lo-1e-8 <= v <= hi+1e-8
        else:
            ok |= math.isclose(v, numeric(alt), rel_tol=1e-7, abs_tol=1e-9)
    if item["id"] == "metal" and arm == "first":
        ok &= "pi" in s
    return v, bool(ok and reply["ended"])


def integer_target(spec):
    if spec.isdigit() and 0 <= int(spec) <= 999:
        return int(spec)


def save_csv(name, rows):
    with (OUT/name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_batches(pattern):
    acc = {}
    for path in sorted(OUT.glob(pattern)):
        with np.load(path) as batch:
            for k in batch:
                acc.setdefault(k, []).append(batch[k])
    return {k: np.concatenate(v) for k,v in acc.items()}


def ranks(scores, gold):
    ids = np.arange(scores.shape[-1])
    t = scores[gold]
    return int(1 + (scores > t).sum() + ((scores == t) & (ids < gold)).sum())


def linear_readout(cal, states):
    # The centering means and the ridge scale are estimated only on the fitting split.
    pred = {k: [] for k in states}
    for d in range(5):
        x = cal["hidden"][:384, d].astype("float64")
        mu = x.mean(0)
        x -= mu
        y = cal["numeric_logits"][:384, d].astype("float64")
        y -= y.mean(1, keepdims=True)
        bias = y.mean(0)
        gram = x @ x.T
        gram.flat[::385] += 0.01 * gram.diagonal().mean()
        coef = np.linalg.solve(gram, y-bias)
        for k, vals in states.items():
            pred[k].append((vals[:, d].astype("float64") - mu) @ x.T @ coef + bias)
    return {k:np.stack(z, axis=1) for k,z in pred.items()}


def correctness_stats(rows):
    out = {"n": len(rows)}
    for k in ARMS:
        out[k] = sum(r[k+"_correct"] for r in rows)
    for arm in ("direct","written"):
        a = np.array([r[arm+"_1_correct"] for r in rows],dtype=bool)
        b = np.array([r[arm+"_5_correct"] for r in rows],dtype=bool)
        out[arm+"_fixed"] = int((~a & b).sum())
        out[arm+"_broken"] = int((a & ~b).sum())
    out["gain_difference_count"] = out["direct_5"]-out["direct_1"]-out["written_5"]+out["written_1"]
    out["rescues_with_correct_a"] = sum(r["first_correct"] and not r["direct_1_correct"] and r["direct_5_correct"] and r["written_1_correct"] for r in rows)
    out["rescues_with_any_a"] = sum(not r["direct_1_correct"] and r["direct_5_correct"] and r["written_1_correct"] for r in rows)
    return out


def temporal(rank_a, rank_b, k):
    a = next((i for i, rank in enumerate(rank_a, 1) if rank <= k), 6)
    b = next((i for i, rank in enumerate(rank_b, 1) if rank <= k), 6)
    return a < b <= 5


def corrected_summary(tasks, rows):
    records = [r for p in sorted(OUT.glob("corrected_[0-9]*.json")) for r in json.loads(p.read_text())]
    assert [r["id"] for r in records] == [q["id"] for q in tasks]
    scores = []
    for q, row, rec in zip(tasks, rows, records, strict=True):
        assert rec["original_a_correct"] == bool(row["first_correct"])
        item = dict(id=q["id"], first_correct=row["first_correct"], supplied_a=rec["supplied_a"])
        for d in (1,5):
            reply = rec[f"corrected_{d}"]
            _, ok = score(q, "b", reply)
            assert 200010 not in reply["generated_ids"][:-1]
            item[f"answer_{d}"] = reply["text"]
            item[f"correct_{d}"] = int(ok)
            item[f"self_written_correct_{d}"] = row[f"written_{d}_correct"]
            if rec["original_a_correct"]:
                assert reply["text"] == row[f"written_{d}_text"] and ok == bool(row[f"written_{d}_correct"])
        scores.append(item)
    save_csv("corrected_first.csv", scores)
    info = {}
    for label, subset in [("all",scores),("original_first_wrong",[r for r in scores if not r["first_correct"]])]:
        info[label] = dict(n=len(subset), one=sum(r["correct_1"] for r in subset),
                           five=sum(r["correct_5"] for r in subset),
                           fixed=sum(r["correct_1"] < r["correct_5"] for r in subset),
                           broken=sum(r["correct_1"] > r["correct_5"] for r in subset))
    return info


def run():
    frozen = json.loads((OUT/"protocol.json").read_text())
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == frozen["dataset_sha256"]
    tasks = json.loads(DATA.read_text())
    assert frozen["item_ids"] == [r["id"] for r in tasks]
    saved = [r for p in sorted(OUT.glob("exam_msg_*.json")) for r in json.loads(p.read_text())]
    states = read_batches("exam_msg_*.npz")
    assert [r["id"] for r in saved] == list(states["ids"]) == frozen["item_ids"]
    cal = read_batches("cal_*.npz")
    assert len(set(cal["id"])) == 512
    for bundle in (cal, states):
        for key, arr in bundle.items():
            if arr.dtype.kind == "f":
                assert np.isfinite(arr).all() and arr.shape[1] == 5
    conditions = ["first","direct","written"]
    pred = linear_readout(cal, {"heldout":cal["hidden"][384:],
                                **{k:states[k+"_hidden"] for k in conditions}})
    rows, trajectory = [], []
    validation, ordered = [], []
    for i, (q, r) in enumerate(zip(tasks,saved,strict=True)):
        row = {k:q[k] for k in ("id","paper","parts","gold_a","gold_b")}
        for arm in ARMS:
            raw = r[arm]
            assert 200010 not in raw["generated_ids"][:-1]
            v, ok = score(q, arm, raw)
            row.update({arm+"_text":raw["text"], arm+"_value":v, arm+"_ended":raw["ended"], arm+"_correct":int(ok)})
        a, b = row["direct_1_correct"], row["direct_5_correct"]
        group = {(0,1):"gained",(1,1):"both_right",(0,0):"both_wrong",(1,0):"lost"}[a,b]
        row["direct_group"] = group
        rows.append(row)
        targets = {p:integer_target(q["gold_"+p]) for p in ("a","b")}
        for context in conditions:
            seq = {"a":[], "b":[]}
            for d in range(5):
                scores = pred[context][i,d]
                native = states[context+"_numeric_logits"][i,d]
                line = dict(id=q["id"], context=context, loop=d+1, direct_group=group,
                            reader_top=int(scores.argmax()), native_top=int(native.argmax()))
                for p,gold in targets.items():
                    rank = ranks(scores,gold) if gold is not None else None
                    seq[p].append(rank)
                    line[p+"_rank"] = rank
                    line[p+"_native_rank"] = ranks(native,gold) if gold is not None else None
                trajectory.append(line)
            if context == "direct" and None not in targets.values() and targets["a"] != targets["b"]:
                ordered.append(dict(id=q["id"],group=group,top1=temporal(seq["a"],seq["b"],1),
                                    top5=temporal(seq["a"],seq["b"],5)))
    for d in range(5):
        for subset in ("heldout","exam_first"):
            if subset == "heldout":
                scores = pred["heldout"][:,d]
                native = cal["numeric_logits"][384:,d]
                gold = cal["gold"][384:]
            else:
                eligible = [(i, integer_target(q["gold_a"])) for i,q in enumerate(tasks) if integer_target(q["gold_a"]) is not None]
                indices, gold = zip(*eligible)
                scores = pred["first"][list(indices),d]
                native = states["first_numeric_logits"][list(indices),d]
            mode = Counter(cal["gold"][:384]).most_common(1)[0][0]
            rank = np.array([ranks(s, g) for s,g in zip(scores,gold,strict=True)])
            validation.append(dict(subset=subset,loop=d+1,n=len(gold),mode_number=int(mode),
                                   mode_hits=int((np.array(gold)==mode).sum()),reader_top1=int((rank==1).sum()),
                                   reader_top5=int((rank<=5).sum()),native_top1=int((native.argmax(1)==gold).sum())))
    save_csv("items.csv",rows)
    save_csv("trajectory.csv",trajectory)
    save_csv("reader_validation.csv",validation)
    save_csv("temporal_order.csv",ordered)
    by_paper = {}
    for r in rows:
        by_paper.setdefault(r["paper"], []).append(r)
    blocks = [correctness_stats(s) for s in by_paper.values()]
    idx = np.random.default_rng(28).integers(len(blocks),size=(10000,len(blocks)))
    delta = np.array([s["gain_difference_count"] for s in blocks])[idx].sum(1)
    size = np.array([s["n"] for s in blocks])[idx].sum(1)
    info = dict(all=correctness_stats(rows), first_correct=correctness_stats([r for r in rows if r["first_correct"]]),
                first_wrong=correctness_stats([r for r in rows if not r["first_correct"]]),
                papers=len(blocks), ci95_gain_difference_pp=np.percentile(100*delta/size,[2.5,97.5]).tolist(),
                hidden_dimensions=list(states["direct_hidden"].shape), calibration_ids=cal["id"].tolist())
    corrected_files = list(OUT.glob("corrected_[0-9]*.json"))
    if sum(len(json.loads(p.read_text())) for p in corrected_files) == len(tasks):
        info["corrected_first"] = corrected_summary(tasks, rows)
    (OUT/"summary.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps({k:v for k,v in info.items() if k!="calibration_ids"},indent=2))


if __name__ == "__main__":
    run()
