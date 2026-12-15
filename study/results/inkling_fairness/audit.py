"""CPU-only checks on archived three-pass Inkling windows, independent of the live sweep."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median

from tokenizers import Tokenizer

from kv_rounds import ANSWER, score
from serving_peak_protocol import digest

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
DIRECT = HERE.parent / "inkling_direct"
ORIGINAL = HERE.parent / "varloop3"
MODEL = "tml-d24-varloop-research"


def read(path):
    return json.loads(path.read_bytes())


def prompts(tk, protocol, data):
    ids = [
        tk.encode(
            protocol["examples"]
            + protocol["template"].format(question=data[i]["question"]),
            add_special_tokens=False,
        ).ids
        for i in protocol["held"]
    ]
    common = len(os.path.commonprefix(ids))
    return dict(
        requests=len(ids),
        common=common,
        mean=mean(map(len, ids)),
        maximum=max(map(len, ids)),
        common_mib_per_slot=common * 48 * 4 / 1024,
        saved_mib_at_64_if_shared_once=common * 48 * 4 * 63 / 1024,
    )


def first_line(tk, ids):
    """Inspect only the text so far when a token contains a newline."""
    for i, token in enumerate(ids, 1):
        if "\n" not in tk.decode([token], skip_special_tokens=False):
            continue
        text = tk.decode(ids[:i], skip_special_tokens=False).replace("€", "$")
        marker = ANSWER.search(text)
        if marker and "\n" in text[marker.end() :]:
            return i
    return len(ids)


def endings(tk, run, gold):
    answers = run["answers"]
    n = total = cut = old = new = capped = fixed = lost = repeated = unparsed_fixed = 0
    first_seconds = []
    kept_repeats = 0
    for a in answers:
        ids = a["tokens"]
        text = tk.decode(ids, skip_special_tokens=False)
        assert score(text, a["reason"]) == a["answer"]
        assert (a["answer"] == gold[a["item"]]) == a["correct"]
        end = first_line(tk, ids)
        candidate = (
            score(tk.decode(ids[:end], skip_special_tokens=False), "boundary")
            if end < len(ids)
            else a["answer"]
        )
        correct = candidate == gold[a["item"]]
        old += a["correct"]
        new += correct
        fixed += correct and not a["correct"]
        unparsed_fixed += correct and a["answer"] is None
        lost += a["correct"] and not correct
        if "token_times" in a:
            first_seconds.append(a["token_times"][end - 1] - a["arrival"])
        capped += a["reason"] == "limit"
        n += end < len(ids)
        total += len(ids)
        cut += len(ids) - end
        seen = set()
        for j in range(8, len(ids) + 1):
            gram = tuple(ids[j - 8 : j])
            kept_repeats += j <= end and gram in seen
            repeated += j > end and gram in seen
            seen.add(gram)
    assert old + fixed - lost == new
    return dict(
        questions=len(answers),
        capped=capped,
        shortened=n,
        output_tokens=total,
        removed=cut,
        removed_pct=100 * cut / total,
        removed_ending_in_repeated_8gram=repeated,
        kept_ending_in_repeated_8gram=kept_repeats,
        correct=old,
        early_correct=new,
        corrected=fixed,
        corrected_from_unparsed=unparsed_fixed,
        damaged=lost,
        **(
            dict(
                median_s_until_line_or_end=median(first_seconds),
                median_s_until_end=median(a["latency_seconds"] for a in answers),
            )
            if first_seconds
            else {}
        ),
    )


def agreement(a, b):
    left, right = a["answers"], b["answers"]
    assert [i["item"] for i in left] == [i["item"] for i in right]
    pairs = list(zip(left, right, strict=True))
    return dict(
        questions=len(left),
        same_tokens=sum(x["tokens"] == y["tokens"] for x, y in pairs),
        same_number=sum(
            x["answer"] is not None and x["answer"] == y["answer"] for x, y in pairs
        ),
        both_unparsed=sum(
            x["answer"] is None and y["answer"] is None for x, y in pairs
        ),
        left_correct=sum(x["correct"] for x, y in pairs),
        right_correct=sum(y["correct"] for x, y in pairs),
        corrected=sum(y["correct"] and not x["correct"] for x, y in pairs),
        damaged=sum(x["correct"] and not y["correct"] for x, y in pairs),
    )


def windows(budget, shared, joint, rep=0):
    root = DIRECT / "raw" / MODEL / f"{budget}GiB"
    a = read(root / f"direct-shared-{shared}-{rep}.json")
    b = read(root / f"direct-joint-{joint}-{rep}.json")
    assert a["gpu"] == b["gpu"] and a["order"] == b["order"]
    protocol = read(ORIGINAL / "serving_budget/protocol.json")
    assert protocol["cap"] == 256
    assert all(
        r["protocol"] == digest(protocol) and not r["gpu_activity"]["foreign_samples"]
        for r in (a, b)
    )
    for r in (a, b):
        assert (
            r["tokens"]
            == r["ticks"] * r["batch"] - r["repair_row_ticks"] + r["requests"]
        )

    def completed(r):
        return {x["item"] for x in r["completions"]}

    assert all(len(completed(r)) == r["requests"] for r in (a, b))

    def change(key):
        return 100 * ((b[key] / b["seconds"]) / (a[key] / a["seconds"]) - 1)

    return dict(
        budget=budget,
        shared=shared,
        joint=joint,
        repeat=rep,
        shared_tokens_s=a["tokens_s"],
        joint_tokens_s=b["tokens_s"],
        tokens_gain_pct=change("tokens"),
        requests_gain_pct=change("requests"),
        shared_completed=a["requests"],
        joint_completed=b["requests"],
        common_completed=len(completed(a) & completed(b)),
        accepted=b["accepted"],
        proposed=b["proposed"],
        blank_row_steps=b["repair_row_ticks"],
        total_row_steps=b["ticks"] * joint,
        blank_pct=100 * b["repair_row_ticks"] / (joint * b["ticks"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    path = p.parse_args().tokenizer
    sha = read(HERE.parent / "inkling_serving/deployment.json")["checkpoints"][
        "inkling"
    ]["files_sha256"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha["tokenizer.json"]
    tk = Tokenizer.from_file(str(path))
    protocol = read(ORIGINAL / "serving_budget/protocol.json")
    raw = (STUDY / "data/gsm8k_test.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == protocol["dataset_sha256"]
    data = [json.loads(x) for x in raw.splitlines()]
    gold = [x["answer"].rsplit("####", 1)[1].strip().replace(",", "") for x in data]
    checks = {
        arm: read(DIRECT / "checks" / f"direct-{arm}-{b}-0.json")
        for arm, b in [("shared", 69), ("joint", 55)]
    }
    for r in checks.values():
        assert r["protocol"] == digest(protocol) and r["backend"] == "direct"
        assert len(r["answers"]) == 512 and {a["item"] for a in r["answers"]} == set(
            protocol["held"]
        )
    prior = {
        arm: read(
            ORIGINAL / "serving_latency/measurements" / MODEL / f"point-{arm}-64.json"
        )
        for arm in ("full", "spec", "shared", "joint")
    }
    assert len({r["gpu"] for r in prior.values()}) == 1
    assert all(
        r["batch"] == 64 and r["loops"] == 3 and len(r["answers"]) == 128
        for r in prior.values()
    )
    result = dict(
        prompt=prompts(tk, protocol, data),
        direct_59_answers={k: endings(tk, v, gold) for k, v in checks.items()},
        direct_59_shared69_to_joint55=agreement(checks["shared"], checks["joint"]),
        earlier_64_answers={k: endings(tk, v, gold) for k, v in prior.items()},
        earlier_latency_64={
            f"{a}_to_{b}": agreement(prior[a], prior[b])
            for a, b in [("full", "spec"), ("shared", "joint"), ("full", "shared")]
        },
        direct_windows=[
            windows(*case)
            for case in [
                (56, 37, 37),
                (56, 44, 42),
                (59, 55, 55),
                (59, 69, 67),
                (67, 119, 119),
                (120, 64, 64),
                (120, 64, 64, 1),
            ]
        ],
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
