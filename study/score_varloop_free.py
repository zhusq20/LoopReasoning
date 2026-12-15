"""Question-clustered token statistics. Requires only NumPy and the two archives."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from varloop_free import OUT

EVENTS = (
    "refined",
    "changed",
    "other",
    "prob_up_same",
    "prob_down_same",
    "prob_equal_same",
    "refined_1pp",
    "refined_5pp",
    "tied",
    "replay_mismatch",
    "refined_emitted",
)


def classify(a, b, emitted, match):
    same = a[:, 0] == b[:, 0]
    gain = b[:, 1] - a[:, 1]
    up = same & (gain > 0)
    refined = up & (b[:, 2] < a[:, 2])
    tied = (a[:, 3] == 0) | (b[:, 3] == 0)
    flags = np.stack(
        [
            refined,
            ~same,
            same & ~refined,
            up,
            same & (gain < 0),
            same & (gain == 0),
            refined & (gain >= 0.01),
            refined & (gain >= 0.05),
            tied,
            ~match,
            refined & (a[:, 0] == emitted),
        ],
        axis=1,
    )
    assert np.all(flags[:, :3].sum(1) == 1)
    assert np.all(flags[:, [1, 3, 4, 5]].sum(1) == 1)
    return flags


def load(path):
    with gzip.open(path, "rt") as f:
        rows = list(map(json.loads, f))
    data = {r["key"]: r for r in rows}
    assert len(rows) == len(data)
    return data


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def segments(ids, meta):
    # Keep all protocol tokens in the causal context but out of the denominators.
    if not meta.get("native"):
        return np.full(len(ids), "answer")
    markers = {v: k for k, v in meta["special"].items()}
    state = "control"
    labels = []
    for token in ids:
        if token in markers:
            state = {"content_thinking": "draft", "content_text": "answer"}.get(
                markers[token], "control"
            )
            labels.append("control")
        else:
            assert state in ("draft", "answer"), (token, ids[:12])
            labels.append(state)
    return np.array(labels)


def run(out):
    meta = json.loads((out / "run.json").read_text())
    outputs = load(out / "generations.jsonl.gz")
    readouts = load(out / "readouts.jsonl.gz")
    assert outputs.keys() == readouts.keys() and len(outputs) == 714
    assert sum(r["paired"] for r in outputs.values()) == 264
    cohorts = {}
    per_question = []
    for key, r in sorted(outputs.items()):
        stopped = r["stop"] is not None
        ids = np.asarray(r["output_ids"])
        assert (
            (ids[-1] == r["stop"] and ids[-1] in meta["stops"])
            if stopped
            else len(ids) == meta["cap"]
        )
        n = len(ids) - int(stopped)
        assert n > 0 and not set(ids[:n]).intersection(meta["stops"])
        z = np.asarray(readouts[key]["positions"])
        assert z.shape == (len(ids), 3, 5) and np.isfinite(z).all()
        assert np.all(
            (z[:, :, 1] >= z[:, :, 4]) & (z[:, :, 1] <= 1) & (z[:, :, 4] >= 0)
        )
        roles = segments(ids[:n], meta)
        valid = roles != "control"
        z, ids, roles = z[:n][valid], ids[:n][valid], roles[valid]
        n = len(ids)
        assert n > 0
        if stopped:
            assert (roles == "answer").any(), key
        match = z[:, 2, 0] == ids
        both = np.stack(
            [classify(z[:, k], z[:, k + 1], ids, match) for k in (0, 1)], axis=1
        )
        all_pos = np.ones(n, bool)
        masks = {"all": all_pos}
        if stopped:
            masks.update(
                complete=all_pos,
                matched=match,
                untied=~both[:, :, EVENTS.index("tied")].any(1),
            )
            if meta.get("native"):
                for part in ("draft", "answer"):
                    masks[part] = roles == part
                    masks[part + "_matched"] = (roles == part) & match
            masks[key.split(":")[0]] = all_pos
            if r["paired"]:
                masks["paired_264"] = all_pos
        else:
            masks["truncated"] = all_pos
        for name, mask in masks.items():
            if mask.any() or name == "draft":
                counts = both[mask].sum(0)
                cohorts.setdefault(name, []).append(
                    np.column_stack(([mask.sum()] * 2, counts))
                )
        for part in ["all", "draft", "answer"] if meta.get("native") else ["all"]:
            include = all_pos if part == "all" else roles == part
            for k, nums in enumerate(both[include].sum(0)):
                per_question.append(
                    dict(
                        key=key,
                        paired=r["paired"],
                        stopped=stopped,
                        start=k + 1,
                        end=k + 2,
                        part=part,
                        tokens=include.sum(),
                        **dict(zip(EVENTS, nums, strict=True)),
                    )
                )
    write(out / "questions.csv", per_question)
    summary = []
    intervals = []
    rng = np.random.default_rng(20261216)
    count = len(cohorts["complete"])
    weights = rng.multinomial(count, np.full(count, 1 / count), size=5000)
    estimates = {}
    for name, arr in sorted(cohorts.items()):
        arr = np.stack(arr)
        total = arr.sum(0)
        for k in (0, 1):
            n = total[k, 0]
            row = dict(
                cohort=name,
                start=k + 1,
                end=k + 2,
                questions=int((arr[:, k, 0] > 0).sum()),
                tokens=n,
            )
            for j, ev in enumerate(EVENTS, 1):
                row[ev] = total[k, j]
                row[ev + "_pct"] = round(100 * total[k, j] / n, 5)
                if j <= 3:
                    row[ev + "_macro_pct"] = round(
                        100
                        * np.mean(
                            arr[arr[:, k, 0] > 0, k, j] / arr[arr[:, k, 0] > 0, k, 0]
                        ),
                        5,
                    )
            summary.append(row)
            print(
                name,
                k + 1,
                k + 2,
                len(arr),
                n,
                [(ev, row[ev], row[ev + "_pct"]) for ev in EVENTS[:4]],
            )
        if name not in ("complete", "draft", "answer"):
            continue
        # Each draw resamples whole questions, paired between adjacent transitions.
        assert np.array_equal(arr[:, 0, 0], arr[:, 1, 0])
        assert len(arr) == count
        boot = (weights @ arr[:, :, :4].reshape(len(arr), -1)).reshape(-1, 2, 4)
        rates = 100 * boot[:, :, 1:] / boot[:, :, :1]
        point = 100 * total[:, 1:4] / total[:, :1]
        estimates[name] = (rates, point)
    if "draft" in estimates:
        assert np.array_equal(
            np.array(cohorts["draft"]) + np.array(cohorts["answer"]),
            np.array(cohorts["complete"]),
        )
        estimates["draft minus answer"] = tuple(
            d - a for d, a in zip(estimates["draft"], estimates["answer"], strict=True)
        )
    for name, (rates, point) in estimates.items():
        for j, ev in enumerate(EVENTS[:3]):
            for title, values, estimate in [
                ("1-2", rates[:, 0, j], point[0, j]),
                ("2-3", rates[:, 1, j], point[1, j]),
                (
                    "2-3 minus 1-2",
                    rates[:, 1, j] - rates[:, 0, j],
                    point[1, j] - point[0, j],
                ),
            ]:
                low, high = np.quantile(values, [0.025, 0.975])
                intervals.append(
                    dict(
                        cohort=name,
                        metric=ev,
                        transition=title,
                        estimate=round(estimate, 5),
                        low=round(low, 5),
                        high=round(high, 5),
                    )
                )
    write(out / "summary.csv", summary)
    write(out / "intervals.csv", intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
