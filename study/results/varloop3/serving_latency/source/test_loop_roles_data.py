import json
from collections import Counter

from loop_roles_data import ROOT, load_items, replacement, substitute, value

ITEMS = load_items()


def test_counts():
    assert len(ITEMS) == 714
    steps = Counter(2 if r["steps"] == 2 else 3 if r["steps"] == 3 else 4 for r in ITEMS)
    assert steps == {2: 459, 3: 162, 4: 93}
    assert len({r["key"] for r in ITEMS}) == 714


def test_known_item():
    r = next(r for r in ITEMS if r["key"] == "GSM8K:0")
    assert r["values"] == ["9", "18"]
    assert "16" in r["numbers"]


def test_final_matches_dataset():
    gsm = [json.loads(l) for l in (ROOT/"data/gsm8k_test.jsonl").read_text().splitlines()]
    for r in ITEMS:
        if r["dataset"] == "GSM8K":
            assert r["values"][-1] == gsm[r["id"]]["answer"].split("#### ")[-1].strip()


def test_replacement_rules():
    made = 0
    for r in ITEMS:
        out = replacement(r)
        if out is None:
            continue
        made += 1
        a, new, f = out
        assert a == r["values"][-2] and len(new) == len(a) and new != a
        assert value(substitute(r["exprs"][-1], a, new)) == int(f)
        assert 0 <= int(f) <= 999
        blocked = {a, r["values"][-1], *r["numbers"], *r["values"]}
        assert new not in blocked and f not in blocked and f != new
        assert replacement(r) == out
    assert made > 400


def test_dev_share():
    share = sum(r["dev"] for r in ITEMS) / len(ITEMS)
    assert 0.15 < share < 0.25
