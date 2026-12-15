"""Check frozen short-answer and readout records, then pair their final-loop changes by question."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from early_late_coverage import MODELS
from early_late_loop_data import norm
from early_late_report import TARGETS, inputs, round_end_layers
from early_late_result_plots import plot_final_step
from score_early_late import ROOT, getrow, interval, load, table

CONDITIONS = (
    "trained_normal",
    "trained_reverse",
    "trained_no_question",
    "shuffled_normal",
)


def answer_depths(model, boundaries):
    if model in ("d112", "d28"):
        return boundaries[-1:]
    if model == "ouro":
        return boundaries
    if model == "huginn-0125":
        return [1, 2, 4, 8, 16, 24, 31, 32]
    return list(range(1, len(boundaries) + 1))


def score_answers(model, rows, boundaries):
    depths = answer_depths(model, boundaries)
    depth_keys = [f"depth_{d}" for d in depths]
    arms = (
        {"half_E"}
        if len(boundaries) == 2
        else {"half_E", "half_L", "equal_E", "equal_L", "swap_E", "swap_L"}
    )
    records = load(ROOT / "eval" / model / "answers", rows)
    for row, record in zip(rows, records, strict=True):
        assert (record["id"], record["dataset"], record["group"]) == (
            row["id"],
            row["dataset"],
            row["group"],
        )
        a = record["answers"]
        assert set(a) == set(depth_keys) | (arms if row["micro"] else set())
        for v in a.values():
            assert isinstance(v["em"], bool) and isinstance(v["text"], str)
            assert 1 <= len(v["tokens"]) <= 32 and v["stop"] in (
                "eos",
                "newline",
                "limit",
            )
            assert v["stop"] != "limit" or len(v["tokens"]) == 32
    stability = []
    events = {}
    aliases = {
        r["id"]: {" " + t + " " for a in (r["answer"], *r["aliases"]) if (t := norm(a))}
        for r in rows
        if r["dataset"] != "GSM8K"
    }
    bridges = {
        r["id"]: {
            " " + t + " "
            for a in (r["intermediate"], *r["intermediate_aliases"])
            if (t := norm(a))
        }
        for r in rows
        if r["dataset"] != "GSM8K"
    }
    for ds in ("2Wiki", "MuSiQue", "GSM8K"):
        dd = [r for r in records if r["dataset"] == ds]
        groups = [r["group"] for r in dd]
        for old, new in zip(depth_keys, depth_keys[1:]):
            ch = Counter()
            delta = []
            for r in dd:
                a, b = r["answers"][old], r["answers"][new]
                same = a["text"] == b["text"]
                assert not same or a["em"] == b["em"]
                event = (
                    ("kept_correct" if b["em"] else "lost")
                    if a["em"]
                    else ("gained" if b["em"] else "kept_wrong")
                )
                ch[event] += 1
                if ds != "GSM8K" and event in ("gained", "lost"):
                    wrong = a if event == "gained" else b
                    text = " " + norm(wrong["text"]) + " "
                    ch[event + "_alias_in_wrong_text"] += any(
                        s in text for s in aliases[r["id"]]
                    )
                    if event == "gained" and bridges[r["id"]].isdisjoint(
                        aliases[r["id"]]
                    ):
                        ch["distinct_bridge_gained"] += 1
                        ch["gained_from_exact_bridge"] += text in bridges[r["id"]]
                if same:
                    ch["same_text"] += 1
                    ch["same_empty"] += int(not b["text"])
                    ch["same_wrong_nonempty"] += int(bool(b["text"]) and not b["em"])
                delta.append(int(b["em"]) - int(a["em"]))
                if new == depth_keys[-1]:
                    events[r["id"]] = event
            iv = interval(delta, groups)
            stability.append(
                dict(
                    model=model,
                    dataset=ds,
                    from_depth=int(old[6:]),
                    to_depth=int(new[6:]),
                    depth_unit="executed_layers" if model == "ouro" else "rounds",
                    n=len(dd),
                    groups=iv["groups"],
                    gained=ch["gained"],
                    lost=ch["lost"],
                    kept_correct=ch["kept_correct"],
                    kept_wrong=ch["kept_wrong"],
                    same_text=ch["same_text"],
                    same_empty=ch["same_empty"],
                    same_wrong_nonempty=ch["same_wrong_nonempty"],
                    gained_alias_in_previous_text=ch["gained_alias_in_wrong_text"]
                    if ds != "GSM8K"
                    else None,
                    lost_alias_in_new_text=ch["lost_alias_in_wrong_text"]
                    if ds != "GSM8K"
                    else None,
                    gained_with_distinct_bridge=ch["distinct_bridge_gained"]
                    if ds != "GSM8K"
                    else None,
                    gained_from_exact_bridge=ch["gained_from_exact_bridge"]
                    if ds != "GSM8K"
                    else None,
                    net_pp=100 * iv["estimate"],
                    ci_low_pp=100 * iv["lo"],
                    ci_high_pp=100 * iv["hi"],
                )
            )
    return stability, events


def labels(rows, candidates, target):
    if target.startswith("evidence"):
        return {r["id"]: r["evidence"][int(target[-1]) - 1] for r in rows}
    return {
        r["id"]: candidates[r["id"]][target]["gold"]
        for r in rows
        if candidates[r["id"]][target] is not None
    }


def check_readouts(model, splits, candidates, boundaries, executed_layers, events):
    overlap, audit = [], []
    folder = ROOT / "probes" / model
    expected = {f"{t}_{c}" for t in TARGETS for c in CONDITIONS}
    for suffix in (".csv", ".npz"):
        assert {p.stem for p in folder.glob("*" + suffix)} == expected, model
    datasets = {r["id"]: r["dataset"] for r in splits["eval"]}
    for target in TARGETS:
        gold = {s: labels(rows, candidates[s], target) for s, rows in splits.items()}
        for condition in CONDITIONS:
            name = target + "_" + condition
            with np.load(folder / (name + ".npz")) as fit:
                ids, y, z = fit["ids"].tolist(), fit["labels"], fit["scores"]
                assert len(ids) == len(gold["eval"]) and set(ids) == gold["eval"].keys()
                expected_y = np.array([gold["eval"][i] for i in ids])
                if condition == "trained_reverse" and target.startswith("evidence"):
                    expected_y = 3 - expected_y
                assert np.array_equal(y, expected_y)
                assert z.shape == (executed_layers, len(y), 4) and np.isfinite(z).all()
                assert np.isin(
                    fit["penalty"],
                    np.array([0.001, 0.01, 0.1, 1], dtype=np.float32),
                ).all()
                correct = z.argmax(-1) == y
            with (folder / (name + ".csv")).open() as f:
                scores = list(csv.DictReader(f))
            for ds in ("2Wiki", "MuSiQue"):
                ix = np.array([datasets[i] == ds for i in ids])
                rows = [r for r in scores if r["dataset"] == ds]
                assert [int(r["depth"]) for r in rows] == list(
                    range(1, executed_layers + 1)
                )
                assert np.array_equal(
                    correct[:, ix].sum(1), [int(r["correct"]) for r in rows]
                )
                assert all(
                    int(r["train_n"]) == len(gold["train"])
                    and int(r["validation_n"]) == len(gold["validation"])
                    and int(r["test_n"]) == ix.sum()
                    for r in rows
                )
                old, new = correct[boundaries[-2] - 1], correct[boundaries[-1] - 1]
                audit.append(
                    dict(
                        model=model,
                        dataset=ds,
                        target=target,
                        condition=condition,
                        train_n=len(gold["train"]),
                        validation_n=len(gold["validation"]),
                        n=int(ix.sum()),
                        before_layer=boundaries[-2],
                        after_layer=boundaries[-1],
                        before_correct=int(old[ix].sum()),
                        after_correct=int(new[ix].sum()),
                    )
                )
                if events and condition == "trained_normal":
                    for event in ("gained", "lost", "kept_correct", "kept_wrong"):
                        keep = np.array([events[i] == event for i in ids]) & ix
                        overlap.append(
                            dict(
                                model=model,
                                dataset=ds,
                                target=target,
                                answer_event=event,
                                n=int(keep.sum()),
                                already_readable=int((keep & old & new).sum()),
                                became_readable=int((keep & ~old & new).sum()),
                                ceased_readable=int((keep & old & ~new).sum()),
                                neither_readable=int((keep & ~old & ~new).sum()),
                            )
                        )
    return audit, overlap


def main(models, dest):
    splits = {
        s: [r for r in inputs(s) if r["dataset"] != "GSM8K"]
        for s in ("eval", "train", "validation")
    }
    candidates = {
        s: json.loads((ROOT / "inputs" / f"{s}_candidates.json").read_text())
        for s in splits
    }
    questions = inputs("eval")
    paths = {r["id"] + ".json.gz" for r in questions}
    assert len(questions) == len(paths) == 4616
    stability, audit, overlap = [], [], []
    for model in models:
        raw = ROOT / "eval" / model
        assert {p.name for p in (raw / "answers").glob("*.json.gz")} == paths, model
        trace = getrow(raw / "trace" / (splits["eval"][0]["id"] + ".json.gz"))
        boundaries = round_end_layers(model, trace)
        changes, events = score_answers(model, questions, boundaries)
        checked, pairs = check_readouts(
            model, splits, candidates, boundaries, len(trace["entropy"]), events
        )
        stability.extend(changes)
        audit.extend(checked)
        overlap.extend(pairs)
        print(model, "verified", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("answer_stability", stability),
        ("readout_controls", audit),
        ("readout_answer_overlap", overlap),
    ):
        if data:
            table(dest / (name + ".csv"), data)
    plot_final_step(stability, audit, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args()
    if args.models and args.dest is None:
        parser.error("A subset requires its own output directory")
    main(args.models or MODELS, args.dest or ROOT / "summary")
