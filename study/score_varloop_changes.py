"""Count adjacent changes on naturally completed VarLoop solutions. CPU only."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from varloop_change_sample import SOURCE, DEST, SEED, N, LIMIT

OPS = {"+": "add", "−": "sub", "×": "mul", "÷": "div", "^": "pow"}
TEX = {"times": "mul", "cdot": "mul", "div": "div", "frac": "div"}
REL = {"=", ">", "<", "<=", ">=", "≤", "≥", "≠", "%"}
CATEGORIES = [
    "digit_digit",
    "digit_other",
    "spacing",
    "operator",
    "relation",
    "marks_only",
    "word_word",
    "word_mark",
]
CUES = set(
    "total altogether each every per more less fewer left remaining remainder twice double triple half sum difference times plus minus divide divided multiply multiplied subtract subtracted add added equals equal".split()
)


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def vocab(path):
    if path is not None:
        from tokenizers import Tokenizer

        ref = json.loads(
            (SOURCE.parents[1] / "section5_grid/provenance.json").read_text()
        )["models"]["tml-d24-varloop-research"]
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == ref["files_sha256"]["tokenizer.json"]
        )
        tk = Tokenizer.from_file(str(path))
        v = {}
        with gzip.open(SOURCE / "readouts.jsonl.gz", "rt") as f:
            for r in map(json.loads, f):
                for pos in r["positions"]:
                    for x in pos:
                        i = int(x[0])
                        if i not in v:
                            v[i] = tk.decode([i], skip_special_tokens=False)
        with gzip.open(SOURCE / "generations.jsonl.gz", "rt") as f:
            for r in map(json.loads, f):
                for i in r["output_ids"]:
                    if i not in v:
                        v[i] = tk.decode([i], skip_special_tokens=False)
        (DEST / "tokens.json").write_text(
            json.dumps(v, ensure_ascii=False, sort_keys=True)
        )
    return {
        int(k): v for k, v in json.loads((DEST / "tokens.json").read_text()).items()
    }


def kind(a, b, before, context):
    if a.isdecimal() and b.isdecimal():
        return "digit_digit", False
    if a.isdecimal() or b.isdecimal():
        return "digit_other", False
    if a == b:
        return "spacing", False

    def op(t):
        if t == "-" and before.lower().endswith("step"):
            return None
        if t in ("-", "*", "/"):
            return context[t]
        if before.endswith("\\") and t in TEX:
            return TEX[t]
        return OPS.get(t)

    x, y = op(a), op(b)
    if x or y:
        return "operator", bool(x and y and x != y)
    if a in REL or b in REL:
        return "relation", False
    words = int(a.isalpha()) + int(b.isalpha())
    return ["marks_only", "word_mark", "word_word"][words], False


def check_review(events):
    """Compare local continuations. Draws are uniform within each transition."""
    with gzip.open(DEST / "branches.jsonl.gz", "rt") as f:
        branches = list(map(json.loads, f))
    review = list(csv.DictReader((DEST / "review.csv").open()))
    pools = {
        j: sorted(
            (r["key"], r["i"], j, r["old"], r["new"]) for r in events if r["start"] == j
        )
        for j in (1, 2)
    }
    rng = random.Random(SEED)
    picks = [p for pool in pools.values() for p in rng.sample(pool, N)]
    counts = defaultdict(Counter)
    for j, (r, b, pick) in enumerate(zip(review, branches, picks, strict=True)):
        k, i, s, a, c = pick
        assert j == int(r["index"]) == b["index"]
        assert (r["key"], int(r["i"]), int(r["start"])) == (k, i, s)
        assert (b["key"], b["i"], b["start"], b["a"], b["b"]) == pick
        for label, t in [("a", a), ("b", c)]:
            ids = b[label + "_ids"]
            assert ids[0] == t and 1 <= len(ids) <= 1 + LIMIT
        assert r["label"] in {"W", "F", "M", "D", "U"}
        counts[s][r["label"]] += 1
    out = []
    for labels in ("W", "F", "WF", "M", "D", "U"):
        nums = [sum(counts[s][t] for t in labels) for s in pools]
        mean = var = 0
        for pool, hits in zip(pools.values(), nums, strict=True):
            p = hits / N
            w = len(pool) / len(events)
            mean += w * p
            var += w * w * (1 - N / len(pool)) * p * (1 - p) / (N - 1)
        bound = 1.96 * math.sqrt(var)
        out.append(
            dict(
                labels=labels,
                n_per_transition=N,
                count12=nums[0],
                count23=nums[1],
                weighted_pct=round(100 * mean, 3),
                low_pct=round(100 * max(0, mean - bound), 3),
                high_pct=round(100 * min(1, mean + bound), 3),
            )
        )
    write(DEST / "review_summary.csv", out)


def main(path):
    v = vocab(path)
    special = json.loads((SOURCE / "run.json").read_text())["special"]
    manual = defaultdict(dict)
    for row in csv.DictReader((DEST / "symbols.csv").open()):
        manual[row["key"], int(row["i"]), int(row["start"])][row["symbol"]] = row[
            "operation"
        ]
    with gzip.open(SOURCE / "generations.jsonl.gz", "rt") as f:
        g = {r["key"]: r for r in map(json.loads, f) if r["stop"]}
    by_emission = defaultdict(Counter)
    counts = defaultdict(Counter)
    pairs = Counter()
    events = []
    unique = set()
    with gzip.open(SOURCE / "readouts.jsonl.gz", "rt") as f:
        for r in map(json.loads, f):
            key = r["key"]
            if key not in g:
                continue
            ids = g[key]["output_ids"]
            part = None
            for i, (tok, z) in enumerate(zip(ids, r["positions"], strict=True)):
                if tok in special.values():
                    part = {
                        special["content_thinking"]: "draft",
                        special["content_text"]: "answer",
                    }.get(tok)
                    continue
                assert part
                emitted_group = "digit" if v[tok].strip().isdecimal() else "other"
                positions = by_emission[emitted_group]
                positions["positions"] += 1
                positions["both_transitions"] += int(
                    z[0][0] != z[1][0] and z[1][0] != z[2][0]
                )
                positions["return_to_first"] += int(
                    z[0][0] != z[1][0] and z[0][0] == z[2][0]
                )
                for step in (1, 2):
                    a, b = int(z[step - 1][0]), int(z[step][0])
                    if a == b:
                        continue
                    positions[step] += 1
                    before = "".join(v[t] for t in ids[max(0, i - 12) : i])
                    left, right = v[a].strip(), v[b].strip()
                    context = manual.get((key, i, step), {})
                    cat, flip = kind(left, right, before, context)
                    matched = int(z[2][0]) == tok
                    tied = any(q[3] == 0 for q in z)
                    event = dict(
                        key=key,
                        i=i,
                        start=step,
                        part=part,
                        old=a,
                        new=b,
                        emitted=tok,
                        category=cat,
                        different_operation=int(flip),
                        matched=int(matched),
                        tied=int(tied),
                    )
                    events.append(event)
                    pairs[cat, v[a], v[b]] += 1
                    unique.add((key, i))
                    for name in ["all", part] + (
                        ["matched_untied"] if matched and not tied else []
                    ):
                        for j in (0, step):
                            c = counts[name, j]
                            c["changes"] += 1
                            c[cat] += 1
                            c["digit_or_operator"] += int(
                                cat in ("digit_digit", "digit_other", "operator")
                            )
                            c["math_notation"] += int(
                                cat
                                in (
                                    "digit_digit",
                                    "digit_other",
                                    "operator",
                                    "relation",
                                )
                            )
                            c["punct_pair"] += int(
                                left != right
                                and left in {".", ",", "?", ":", ";", "!"}
                                and right in {".", ",", "?", ":", ";", "!"}
                            )
                            c["different_operation"] += int(flip)
                            c["emitted_digit"] += int(v[tok].strip().isdecimal())
                            c["math_word"] += int(
                                bool({left.lower(), right.lower()} & CUES)
                            )
                            c["step_hyphen"] += int(
                                {left, right} == {"by", "-"}
                                and before.lower().endswith("step")
                            )
                            c["new_digit"] += int(right.isdecimal())
                            c["old_digit"] += int(left.isdecimal())
    assert [counts["all", j]["changes"] for j in (1, 2)] == [9092, 7136]
    assert len(g) == 663 and sum(c["positions"] for c in by_emission.values()) == 191210
    assert sum(
        c[1] + c[2] - c["both_transitions"] for c in by_emission.values()
    ) == len(unique)
    write(
        DEST / "emitted.csv",
        [
            dict(
                emitted=group,
                positions=c["positions"],
                changed12=c[1],
                changed23=c[2],
                rate12_pct=round(100 * c[1] / c["positions"], 4),
                rate23_pct=round(100 * c[2] / c["positions"], 4),
                changed_twice=c["both_transitions"],
                return_to_first=c["return_to_first"],
            )
            for group, c in sorted(by_emission.items())
        ],
    )
    for r in csv.DictReader((SOURCE / "summary.csv").open()):
        if r["cohort"] in ("draft", "answer"):
            assert int(r["changed"]) == counts[r["cohort"], int(r["start"])]["changes"]
    out = []
    for (name, j), c in sorted(counts.items()):
        n = c["changes"]
        assert sum(c[t] for t in CATEGORIES) == n
        for label in CATEGORIES + [
            "digit_or_operator",
            "math_notation",
            "punct_pair",
            "different_operation",
            "emitted_digit",
            "math_word",
            "step_hyphen",
            "old_digit",
            "new_digit",
        ]:
            out.append(
                dict(
                    scope=name,
                    start=j or "both",
                    changes=n,
                    metric=label,
                    count=c[label],
                    pct=round(100 * c[label] / n, 4),
                )
            )
    write(DEST / "categories.csv", out)
    write(
        DEST / "pairs.csv",
        [
            dict(
                category=k,
                old=json.dumps(a, ensure_ascii=False),
                new=json.dumps(b, ensure_ascii=False),
                n=n,
            )
            for (k, a, b), n in pairs.most_common()
        ],
    )
    with gzip.open(DEST / "events.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(events[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(events)
    check_review(events)
    print("positions", len(unique), "changes", len(events))
    for scope in ("all", "draft", "answer", "matched_untied"):
        print(scope, counts[scope, 0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path)
    main(p.parse_args().tokenizer)
