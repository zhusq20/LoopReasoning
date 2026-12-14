"""Validate and score Inkling-V lookup answers. Comparisons use matched questions only."""

import csv
import gzip
import hashlib
import json

import numpy as np

from build_lookup_replay import OUT, ROOT, verify

DEPTHS = [1, 2, 3, 5, 10]
EXTRA = [1, 2, 3, 4, 5, 6, 8, 10]
COUNTS = {
    "paired": 2000,
    "diagnosis": 600,
    "fresh": 5000,
    "twelve": 500,
    "sensitivity": 3000,
    "validation": 800,
    "sanity": 3,
}
METRICS = [
    "exact",
    "first",
    "constrained",
    "valid",
    "stopped",
    "p_gold",
    "p_gold_given_ABCDE",
]
LETTERS = list("ABCDE")
B = 20000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(filename, rows):
    with (OUT / filename).open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def inspect_suite(suite):
    src = OUT / (suite + ".jsonl.gz")
    dest = OUT / suite
    depths = EXTRA if suite in ("fresh", "sanity", "twelve") else DEPTHS
    with gzip.open(src, "rt") as f:
        questions = {q["id"]: q for q in map(json.loads, f)}
    assert len(questions) == COUNTS[suite]
    settings = json.loads((dest / "run_00.json").read_text())
    assert settings["input_sha256"] == digest(src)
    assert settings["source_sha256"] == digest(ROOT / "lookup_replay.py")
    assert settings["depths"] == depths and settings["limit"] == 6
    shards = settings["shards"]
    outputs = {}
    archive = dest / "predictions.jsonl.gz"
    if list(dest.glob("part_*.jsonl")):
        assert len(list(dest.glob("part_*.jsonl"))) == shards
        for i in range(shards):
            assert json.loads((dest / f"run_{i:02d}.json").read_text()) == settings
            with (dest / f"part_{i:02d}_of_{shards:02d}.jsonl").open() as f:
                for r in map(json.loads, f):
                    assert r["id"] not in outputs
                    outputs[r["id"]] = r
    else:
        with gzip.open(archive, "rt") as f:
            for r in map(json.loads, f):
                assert r["id"] not in outputs
                outputs[r["id"]] = r
    assert questions.keys() == outputs.keys(), (suite, len(questions), len(outputs))
    for key, q in questions.items():
        verify(q)
        r = outputs[key]
        assert all(q[field] == r[field] for field in ["arm", "hop", "gold"])
        assert list(map(int, r["scores"])) == depths and r["length"] > 0
        for s in r["scores"].values():
            assert len(s["option_logits"]) == 5
            assert np.isfinite(s["option_logits"] + [s["log_z"]]).all()
            ids = s["generated"]
            assert 1 <= len(ids) <= 6
            assert s["stopped"] == (ids[-1] in [200006, 200010])
            assert s["stopped"] or len(ids) == 6
            assert not set(ids[:-1]).intersection({200006, 200010})
    if not archive.exists():
        tmp = archive.with_suffix(".tmp")
        with gzip.GzipFile(filename=str(tmp), mode="wb", mtime=0) as out:
            for key in sorted(outputs):
                out.write(
                    (json.dumps(outputs[key], separators=(",", ":")) + "\n").encode()
                )
        tmp.replace(archive)
    else:
        with gzip.open(archive, "rt") as f:
            assert all(
                r == outputs[key]
                for r, key in zip(map(json.loads, f), sorted(outputs), strict=True)
            )
    print(
        suite,
        len(outputs),
        "questions,",
        len(outputs) * len(depths),
        "answers,",
        digest(archive),
    )
    return questions, {key: outputs[key] for key in sorted(outputs)}


def score(r, d):
    s = r["scores"][str(d)]
    gold = r["gold"]
    p = np.exp(np.array(s["option_logits"]) - s["log_z"])
    assert 0 < p.sum() <= 1.00001
    return [
        s["text"] == LETTERS[gold],
        s["first"] == LETTERS[gold],
        np.argmax(p) == gold,
        s["text"] in LETTERS,
        s["stopped"],
        p[gold],
        p[gold] / p.sum(),
    ]


def groups(hops):
    for h in sorted(hops):
        yield str(h), [h]
    # Keep the original "all" aggregate restricted to the 1–10 hop series.
    if set(hops) >= set(range(1, 11)):
        yield "1-4", [1, 2, 3, 4]
        yield "5-8", [5, 6, 7, 8]
        yield "all", list(range(1, 11))


def wilson(a, n):
    z = 1.959963984540054
    t = 1 + z * z / n
    mid = (a + z * z / (2 * n)) / t
    radius = z / t * np.sqrt((a * (1 - a) + z * z / (4 * n)) / n)
    return max(0.0, mid - radius), min(1.0, mid + radius)


def summary(data):
    acc = []
    for arm, hops in data.items():
        for label, ks in groups(hops):
            for d in hops[ks[0]]:
                records = [r for h in ks for r in hops[h][d].values()]
                values = np.array([score(r, d) for r in records])
                n = len(records)
                mean = values.mean(axis=0)
                lo, hi = wilson(mean[0], n)
                acc.append(
                    dict(
                        arm=arm,
                        hop=label,
                        passes=d,
                        n=n,
                        prompt_tokens=round(np.mean([r["length"] for r in records]), 2),
                        correct=int(values[:, 0].sum()),
                        lo=round(lo, 6),
                        hi=round(hi, 6),
                        **dict(zip(METRICS, np.round(mean, 6), strict=True)),
                    )
                )
    export("accuracy.csv", acc)
    return acc


def pair(
    data, a, b, start, end, ks, *, return_draws=False, seed=768113, metric="exact"
):
    # Stratified resampling of paired binary differences via their empirical distribution.
    # The multinomial draw is equivalent to drawing questions with replacement within hop.
    rng = np.random.default_rng(seed)
    boot = np.zeros(B, np.int64)
    n, x, y, plus, minus = 0, 0, 0, 0, 0
    for h in ks:
        left, right = data[a][h][start], data[b][h][end]
        assert left.keys() == right.keys()
        assert all(left[i]["gold"] == right[i]["gold"] for i in left)
        m = len(left)
        col = METRICS.index(metric)
        old = np.array([score(left[i], start)[col] for i in left], dtype=int)
        new = np.array([score(right[i], end)[col] for i in left], dtype=int)
        counts = np.bincount(new - old + 1, minlength=3)
        draws = rng.multinomial(m, counts / m, size=B)
        boot += draws[:, 2] - draws[:, 0]
        minus += counts[0]
        plus += counts[2]
        n += m
        x += old.sum()
        y += new.sum()
    assert y - x == plus - minus
    if return_draws:
        return (y - x) / n, boot / n
    bounds = np.quantile(boot / n, [0.025, 0.975])
    return dict(
        n=n,
        before=x / n,
        after=y / n,
        fixed=plus,
        lost=minus,
        delta=round((y - x) / n, 6),
        lo=round(bounds[0], 6),
        hi=round(bounds[1], 6),
    )


def contrasts(data):
    gains = []
    for arm, hops in data.items():
        for label, ks in groups(hops):
            for start, end in [(1, 3), (3, 5), (5, 10)]:
                gains.append(
                    dict(
                        arm=arm,
                        hop=label,
                        start=start,
                        end=end,
                        **pair(data, arm, arm, start, end, ks),
                    )
                )
    export("gains.csv", gains)
    # The hop groups are independent. Within each group keep the two exits paired by item.
    interactions = []
    for arm in ["new", "half", "lead", "legacy", "layout"]:
        for start, end in [(3, 5), (5, 10)]:
            short, x = pair(data, arm, arm, start, end, [1, 2, 3, 4], return_draws=True)
            long, y = pair(
                data, arm, arm, start, end, [5, 6, 7, 8], return_draws=True, seed=358701
            )
            lo, hi = np.quantile(y - x, [0.025, 0.975])
            interactions.append(
                dict(
                    arm=arm,
                    start=start,
                    end=end,
                    change_1_4=short,
                    change_5_8=long,
                    difference=round(long - short, 6),
                    lo=round(lo, 6),
                    hi=round(hi, 6),
                )
            )
    export("gain_differences.csv", interactions)
    changes = []
    for a, b in [
        ("legacy", "layout"),
        ("legacy", "inline"),
        ("inline", "layout"),
        ("layout", "names"),
        ("names", "expanded"),
        ("new100", "half"),
        ("half", "lead"),
        ("new", "half500"),
        ("half500", "lead500"),
    ]:
        for label, ks in groups(data[a].keys() & data[b].keys()):
            for d in DEPTHS:
                changes.append(
                    dict(
                        left=a,
                        right=b,
                        hop=label,
                        passes=d,
                        **pair(data, a, b, d, d, ks),
                    )
                )
    export("contrasts.csv", changes)
    first = []
    for arm in (
        "new",
        "new100",
        "half",
        "lead",
        "half400",
        "lead400",
        "half500",
        "lead500",
    ):
        for label, ks in groups(data[arm]):
            first.append(
                dict(
                    arm=arm,
                    hop=label,
                    **pair(data, arm, arm, 5, 10, ks, metric="first"),
                )
            )
    export("first_piece_gains.csv", first)


def width_effect(data):
    """Difference of gains, keeping both widths and both depths within item."""
    result = []
    for a, b, ks in [("new100", "half", [5, 6, 7, 8]), ("new", "half500", [6])]:
        rng = np.random.default_rng(55091)
        draws = np.zeros(B, dtype=int)
        total = n = 0
        for h in ks:
            left, right = data[a][h][5], data[b][h][5]
            assert left.keys() == right.keys()

            def gain(r):
                return int(score(r, 10)[0]) - int(score(r, 5)[0])

            diffs = np.array([gain(right[i]) - gain(left[i]) for i in left])
            counts = np.bincount(diffs + 2, minlength=5)
            draws += rng.multinomial(len(left), counts / len(left), size=B) @ np.arange(
                -2, 3
            )
            n += len(left)
            total += diffs.sum()
        lo, hi = np.quantile(draws / n, [0.025, 0.975])
        result.append(
            dict(
                full=a,
                reduced=b,
                n=n,
                additional_gain=total / n,
                lo=round(lo, 6),
                hi=round(hi, 6),
            )
        )
    export("width_effect.csv", result)


def compare(acc):
    vals = {}
    for v in acc:
        if v["hop"].isdigit():
            vals[v["arm"], int(v["hop"]), v["passes"]] = v["exact"]
    with (ROOT / "results/khop/official_varloop.csv").open() as f:
        for r in csv.DictReader(f):
            vals["tml", int(r["k"]), int(r["passes"])] = float(r["percent"]) / 100
    with (ROOT / "results/tml-d24-varloop-research/fictional_greedy.csv").open() as f:
        for r in csv.DictReader(f):
            if r["k"].isdigit():
                vals["archived", int(r["k"]), int(r["depth"])] = float(r["exact"])
    arms = [
        "tml",
        "archived",
        "legacy",
        "inline",
        "layout",
        "names",
        "expanded",
        "new",
        "new100",
        "half",
        "lead",
    ]
    table, horizon, first = [], [], []
    for d in EXTRA:
        for k in [*range(1, 11), 12]:
            table.append(
                dict(
                    hop=k, passes=d, **{arm: vals.get((arm, k, d), "") for arm in arms}
                )
            )
    for arm in arms:
        if arm in ["names", "expanded"]:
            continue
        ds = EXTRA if arm in ["new", "new100"] else DEPTHS
        for d in ds:
            prefix = next((k - 1 for k in range(1, 11) if vals[arm, k, d] < 0.5), 10)
            horizon.append(dict(arm=arm, passes=d, consecutive_hops_at_50=prefix))
        for k in sorted({k for a, k, d in vals if a == arm}):
            first.append(
                dict(
                    arm=arm,
                    hop=k,
                    first_tested_pass_at_50=next(
                        (d for d in ds if vals[arm, k, d] >= 0.5), ""
                    ),
                )
            )
    export("comparison.csv", table)
    export("horizon.csv", horizon)
    export("first50.csv", first)


def letter_bias(data):
    """Show dependence on option positions, including equal weight per gold letter."""
    frequencies = []
    sensitivity = []
    for arm, by_hop in data.items():
        for h, by_depth in sorted(by_hop.items()):
            for d, items in by_depth.items():
                for idx, letter in enumerate(LETTERS):
                    target = [r for r in items.values() if r["gold"] == idx]
                    correct = sum(r["scores"][str(d)]["text"] == letter for r in target)
                    selected = sum(
                        r["scores"][str(d)]["text"] == letter for r in items.values()
                    )
                    frequencies.append(
                        dict(
                            arm=arm,
                            hop=h,
                            passes=d,
                            letter=letter,
                            n=len(items),
                            gold_n=len(target),
                            selected=selected,
                            correct=correct,
                            recall=round(correct / len(target), 6) if target else "",
                        )
                    )
            rng = np.random.default_rng(97821)
            rates = []
            boot = np.zeros(B)
            for idx, letter in enumerate(LETTERS):
                points = [r for r in by_depth[5].values() if r["gold"] == idx]
                if not points:
                    continue
                acc = np.array(
                    [
                        [int(r["scores"][d]["text"] == letter) for d in ["5", "10"]]
                        for r in points
                    ]
                )
                rates.append(acc.mean(axis=0))
                freq = np.bincount(acc[:, 1] - acc[:, 0] + 1, minlength=3)
                draws = rng.multinomial(len(points), freq / len(points), size=B)
                boot += (draws[:, 2] - draws[:, 0]) / len(points)
            if len(rates) == 5:
                p5, p10 = np.mean(rates, axis=0)
                lo, hi = np.quantile(boot / 5, [0.025, 0.975])
                sensitivity.append(
                    dict(
                        arm=arm,
                        hop=h,
                        macro5=round(p5, 6),
                        macro10=round(p10, 6),
                        delta=round(p10 - p5, 6),
                        lo=round(lo, 6),
                        hi=round(hi, 6),
                    )
                )
    export("letters.csv", frequencies)
    export("balanced.csv", sensitivity)


def main():
    data = {}
    for suite in COUNTS:
        questions, outputs = inspect_suite(suite)
        if suite == "sanity":
            continue
        for key, r in outputs.items():
            q = questions[key]
            idx = q.get("pair", key)
            arms = [q["arm"]]
            if suite == "fresh" and int(key.split("-")[-1]) < 100:
                arms.append("new100")
            if suite == "validation":
                arms = [q["arm"] + "400"]
            if q["hop"] == 6 and q["arm"] in ["half", "lead"]:
                arms.append(q["arm"] + "500")
            for arm in arms:
                cells = data.setdefault(arm, {}).setdefault(q["hop"], {})
                for d in map(int, r["scores"]):
                    items = cells.setdefault(d, {})
                    assert idx not in items
                    items[idx] = r
    acc = summary(data)
    contrasts(data)
    compare(acc)
    width_effect(data)
    letter_bias(data)


if __name__ == "__main__":
    main()
