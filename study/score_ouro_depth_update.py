"""Summarize paired update experiments. Resample whole text blocks or whole MATH questions."""

import csv
import json

import numpy as np

from ouro_depth_update import OUT, REPEATS, SEED


def read(path):
    return json.loads(path.read_text())


def interval(values, draws):
    values = np.asarray(values)
    lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    return dict(mean=values.mean(), ci_low=lo, ci_high=hi)


def save(name, rows):
    with (OUT / name).open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def text_results():
    values, rows, alignments = {}, [], []
    draws = np.random.default_rng(SEED).integers(REPEATS, size=(30000, REPEATS))
    data_hashes = set()
    for arm in ("fixed", "mixed"):
        for tag in ("", "small-"):
            report = read(OUT / f"text-{tag}{arm}.json")
            data_hashes.add(report["inputs_sha256"])
            batches = report["rows"]
            assert [b["repeat"] for b in batches] == list(range(REPEATS))
            if tag == "":
                base = np.mean([np.mean(b["baseline"], axis=1) for b in batches], axis=0)
                for key in ("cosine_same_questions", "cosine_3_to_held4", "cosine_4_to_held4"):
                    vals = [b[key] for b in batches]
                    alignments.append(dict(arm=arm, measure=key, positive_batches=sum(v > 0 for v in vals),
                                           **interval(vals, draws), base_loss_depth3=base[0], base_loss_depth4=base[1]))
            for index, update in enumerate(batches[0]["updates"]):
                length, depth = update["step_norm"], update["depth"]
                for test in (3, 4):
                    delta = np.array([np.mean(b["updates"][index]["delta"][test-3]) for b in batches])
                    values[arm, length, depth, test] = delta
                    rows.append(dict(arm=arm, step_norm=length, update_depth=depth, test_depth=test,
                                     improved_batches=int((delta < 0).sum()), **interval(delta, draws)))
    assert len(data_hashes) == 1
    contrasts = []
    for arm, length, depth, test in values:
        if arm == "fixed":
            diff = values["mixed", length, depth, test] - values[arm, length, depth, test]
            contrasts.append(dict(comparison="mixed_minus_fixed", step_norm=length, update_depth=depth,
                                  test_depth=test, **interval(diff, draws)))
        if depth == 3:
            diff = values[arm, length, 3, test] - values[arm, length, 4, test]
            contrasts.append(dict(comparison=f"{arm}_update3_minus_update4", step_norm=length,
                                  update_depth="3-4", test_depth=test, **interval(diff, draws)))
    save("text_summary.csv", rows)
    save("text_contrasts.csv", contrasts)
    save("gradient_alignment.csv", alignments)


def math_results():
    scores, inputs, rows, contrasts = {}, {}, [], []
    prompts = {r["id"] for r in map(json.loads, (OUT / "rl_update_prompts.jsonl").open())}
    draws = np.random.default_rng(SEED+1).integers(192, size=(30000, 192))
    keys = None
    repeats = []
    for arm in ("fixed", "mixed"):
        for variant in ("base", "after3", "after4"):
            folder = OUT / f"eval-{arm}-{variant}"
            assert read(folder / "status.json")["completed"] == 384
            data = list(map(json.loads, (folder / "samples.jsonl").open()))
            data.sort(key=lambda r: (r["id"], r["repeat"]))
            current = [(r["id"], r["repeat"]) for r in data]
            if keys is None:
                keys = current
                inputs = [r["input_ids"] for r in data]
            assert current == keys and len(set(keys)) == len(keys) == 384
            assert {k for k, _ in current}.isdisjoint(prompts)
            assert all(r["input_ids"] == ids and r["depth"] == 4 for r, ids in zip(data, inputs, strict=True))
            assert [r["repeat"] for r in data] == [0, 1] * 192
            score = scores[arm, variant] = np.array([r["score"]["reward"] for r in data], dtype=int).reshape(192, 2)
            base = scores[arm, "base"]
            delta = score - base
            rows.append(dict(arm=arm, variant=variant, correct=score.sum(), responses=score.size,
                             accuracy_percent=100*score.mean(), wrong_to_correct=(delta==1).sum(),
                             correct_to_wrong=(delta==-1).sum(), capped=sum(r["truncated"] for r in data),
                             **interval(100*delta.mean(axis=1), draws)))
            if variant == "base":
                repeat_folder = OUT / f"repeat-{arm}-base"
                assert read(repeat_folder / "status.json")["completed"] == 128
                same = {(r["id"], r["repeat"]): r for r in data}
                control = list(map(json.loads, (repeat_folder / "samples.jsonl").open()))
                original = [same[r["id"], r["repeat"]] for r in control]
                assert len({(r["id"], r["repeat"]) for r in control}) == 128
                assert all(a["input_ids"] == b["input_ids"] for a, b in zip(original, control, strict=True))
                repeats.append(dict(arm=arm, responses=len(control),
                                    identical_output=sum(a["output_ids"]==b["output_ids"] for a,b in zip(original,control)),
                                    identical_score=sum(a["score"]["reward"]==b["score"]["reward"] for a,b in zip(original,control)),
                                    before_correct=sum(a["score"]["reward"] for a in original),
                                    repeat_correct=sum(b["score"]["reward"] for b in control)))
    for variant in ("after3", "after4"):
        delta = ((scores["mixed",variant]-scores["mixed","base"])
                 - (scores["fixed",variant]-scores["fixed","base"]))
        contrasts.append(dict(comparison=f"mixed_minus_fixed_change_{variant}", **interval(100*delta.mean(1), draws)))
    for arm in ("fixed", "mixed"):
        delta = scores[arm,"after3"] - scores[arm,"after4"]
        contrasts.append(dict(comparison=f"{arm}_after3_minus_after4", **interval(100*delta.mean(1),draws)))
    save("math_summary.csv", rows)
    save("math_contrasts.csv", contrasts)
    save("unchanged_policy_repeats.csv", repeats)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["text","math"])
    if parser.parse_args().task == "text":
        text_results()
    else:
        math_results()
