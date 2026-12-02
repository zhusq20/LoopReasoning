"""Audit saved greedy GSM8K generations, stopping events and numeric grades."""

import argparse
import csv
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from bench_draft_depth import read_rows
from bench_convergence_infra import ROOT
from check_terminal_kv_zeros import AUDIT, records
from kv_rounds import ANSWER, NUMBER, STOPS, score, stop_reason


def write_csv(name, rows):
    with (AUDIT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def analyze(model, tk, eos, data):
    summary = []
    samples = []
    rows = records(model)
    for layout in ("full", "terminal"):
        observations = []
        for row in rows:
            i = row["id"]
            gold = Decimal(
                data[i]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            )
            assert gold == Decimal(row["gold"])
            a = row["arms"][layout]
            tokens = a["tokens"]
            text = tk.decode(tokens, skip_special_tokens=False)
            first_stop = next(
                (
                    (j, cause)
                    for j in range(1, len(tokens) + 1)
                    if (cause := stop_reason(tk, tokens[:j], eos))
                ),
                None,
            )
            if first_stop:
                assert first_stop == (len(tokens), a["reason"])
            else:
                assert a["reason"] == "limit" and len(tokens) == 256
            marker = next((s for s in STOPS if s in text), a["reason"])
            value = score(text, a["reason"])
            assert value == a["answer"] and a["correct"] == (
                value is not None and Decimal(value) == gold
            )
            clean = text[
                : min((text.find(s) for s in STOPS if s in text), default=len(text))
            ]
            assert score(clean, a["reason"]) == value
            numbers = [Decimal(s.replace(",", "")) for s in re.findall(NUMBER, clean)]
            answers = ANSWER.findall(clean.replace("€", "$"))
            grams = [tuple(tokens[j : j + 4]) for j in range(len(tokens) - 3)]
            other = row["arms"]["terminal" if layout == "full" else "full"]["tokens"]
            common = next(
                (j for j, (u, v) in enumerate(zip(tokens, other)) if u != v),
                min(len(tokens), len(other)),
            )
            observations.append(
                dict(
                    id=i,
                    model=model,
                    layout=layout,
                    question=data[i]["question"],
                    gold=str(gold),
                    text=text,
                    output_tokens=len(tokens),
                    stop=a["reason"],
                    trigger=marker,
                    answer=value,
                    correct=a["correct"],
                    explicit_matches=answers,
                    strict_cap_suppressed=bool(answers and value is None),
                    last_number=str(numbers[-1]) if numbers else None,
                    last_number_matches=bool(numbers and numbers[-1] == gold),
                    gold_number_anywhere=gold in numbers,
                    repeated_fourgram_fraction=(1 - len(set(grams)) / len(grams))
                    if grams
                    else None,
                    common_prefix=common,
                )
            )
        samples.extend(observations)
        c = Counter(r["trigger"] for r in observations)
        summary.append(
            dict(
                model=model,
                layout=layout,
                n=len(rows),
                correct=sum(r["correct"] for r in observations),
                explicit_wrong=sum(
                    r["answer"] is not None and not r["correct"] for r in observations
                ),
                missing=sum(r["answer"] is None for r in observations),
                stop_blank=c["\n\n"],
                stop_question=c["\nQ:"] + c["\nQuestion:"],
                eos=c["eos"],
                at_cap=c["limit"],
                suppressed_numeric_at_cap=sum(
                    r["strict_cap_suppressed"] for r in observations
                ),
                last_number_matches=sum(r["last_number_matches"] for r in observations),
                gold_number_anywhere=sum(
                    r["gold_number_anywhere"] for r in observations
                ),
                any_number=sum(r["last_number"] is not None for r in observations),
                repeat_4gram_half=sum(
                    (r["repeated_fourgram_fraction"] or 0) >= 0.5 for r in observations
                ),
                median_common_prefix=median(r["common_prefix"] for r in observations),
                diverge_by_token_8=sum(r["common_prefix"] < 8 for r in observations),
            )
        )
    return summary, samples


def load_controls(model, mode, expected):
    rows = [
        r
        for path in sorted(AUDIT.glob(f"{model}-{mode}-*.jsonl"))
        for r in read_rows(path)
    ]
    assert len(rows) == len(expected) == len({r["id"] for r in rows})
    assert {r["id"] for r in rows} == set(expected)
    return {r["id"]: r for r in rows}


def controls():
    stats = []
    for model, archive in (("ouro-1.4b", "terminal"), ("parcae-770m", "full")):
        rows = records(model)
        by_id = {r["id"]: r for r in rows}
        ids = list(by_id)

        def describe(label, arms):
            assert set(arms).issubset(ids)
            for i, arm in arms.items():
                v = arm["answer"]
                assert arm["correct"] == (
                    v is not None and Decimal(v) == Decimal(by_id[i]["gold"])
                )
            return dict(
                model=model,
                condition=label,
                n=len(arms),
                correct=sum(a["correct"] for a in arms.values()),
                parsed=sum(a["answer"] is not None for a in arms.values()),
                caps=sum(a["reason"] == "limit" for a in arms.values()),
                fix_vs_full=sum(
                    a["correct"] and not by_id[i]["arms"]["full"]["correct"]
                    for i, a in arms.items()
                ),
                harm_vs_full=sum(
                    not a["correct"] and by_id[i]["arms"]["full"]["correct"]
                    for i, a in arms.items()
                ),
            )

        for layout in ("full", "terminal"):
            stats.append(
                describe(layout, {i: r["arms"][layout] for i, r in by_id.items()})
            )
        caps = [i for i in ids if by_id[i]["arms"][archive]["reason"] == "limit"]
        if model == "ouro-1.4b":
            fac = load_controls(model, "factorial", ids)
            for condition in ("prompt_only", "generated_only"):
                stats.append(
                    describe(condition, {i: r[condition] for i, r in fac.items()})
                )
            mirror = load_controls(model, "mirror", ids[:8])
            for i, r in mirror.items():
                assert r["mirror"]["tokens"] == by_id[i]["arms"][archive]["tokens"]
                assert r["mirror"]["identical_logit_vectors"] == len(
                    r["mirror"]["tokens"]
                )
            follow = load_controls(
                model, "relax", [i for i in ids if i not in caps[16:]]
            )
            follow.update(load_controls(model, "relax_cap_tail", caps[16:]))
        else:
            free = load_controls(model, "official_free", ids[:16])
            stats.append(
                describe(
                    "official_free", {i: r["official_free"] for i, r in free.items()}
                )
            )
            ref = load_controls(model, "official", ids)
            for i, r in ref.items():
                v = r["official"]
                assert v["positions"] == len(by_id[i]["arms"]["full"]["tokens"])
                assert v["matches"] + len(v["different_positions"]) == v["positions"]
            follow = load_controls(model, "relax", caps)
        extended = {}
        for i in ids:
            original = by_id[i]["arms"][archive]
            if i in follow:
                arm = follow[i]["relax"]
                assert arm["tokens"][: len(original["tokens"])] == original["tokens"]
                assert len(arm["tokens"]) <= 512
                extended[i] = arm
            else:
                # The stricter run already reached a next-question delimiter.
                assert model == "parcae-770m" and original["reason"] == "boundary"
                extended[i] = original
        stats.append(describe("allow_blank_cap512", extended))
    write_csv("controls.csv", stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ouro_weights", type=Path)
    p.add_argument("parcae_weights", type=Path)
    p.add_argument(
        "--controls",
        action="store_true",
        help="Also check complete GPU control outputs",
    )
    a = p.parse_args()
    AUDIT.mkdir(exist_ok=True)
    data = read_rows(ROOT / "data/gsm8k_test.jsonl")
    stats = []
    with (AUDIT / "decoded.jsonl").open("w") as f:
        for m, path in (
            ("ouro-1.4b", a.ouro_weights),
            ("parcae-770m", a.parcae_weights),
        ):
            tk = Tokenizer.from_file(str(path / "tokenizer.json"))
            eos = (
                {1}
                if m.startswith("parcae")
                else {json.loads((path / "config.json").read_text())["eos_token_id"]}
            )
            table, rows = analyze(m, tk, eos, data)
            stats.extend(table)
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    write_csv("outputs.csv", stats)
    if a.controls:
        controls()


if __name__ == "__main__":
    main()
