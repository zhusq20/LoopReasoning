"""Evaluate positional/lexical controls, candidate coverage and the per-question readout/answer association."""

import json

import numpy as np

from early_late_report import TARGETS, MODELS, inputs
from score_early_late import ROOT, load, table


def main(ds):
    rows = [r for r in inputs("eval") if r["dataset"] == ds]
    rmap = {r["id"]: r for r in rows}
    train = inputs("train")
    tc = json.loads((ROOT / "inputs/train_candidates.json").read_text())
    dest = ROOT / "summary" / ds
    data = []
    association = []
    for m in MODELS:
        folder = ROOT / "probes" / m
        answer_path = ROOT / "eval" / m / "answers"
        complete = all((answer_path / (r["id"] + ".json.gz")).exists() for r in rows)
        ans = (
            {r["id"]: r["answers"] for r in load(answer_path, rows)} if complete else {}
        )
        for target in TARGETS:
            v = np.load(folder / (target + "_trained_normal.npz"))
            ids = v["ids"]
            ix = [i for i, id in enumerate(ids) if id in rmap]
            used = ids[ix]
            y = v["labels"][ix]
            if target.startswith("evidence"):
                t = [r["evidence"][int(target[-1]) - 1] for r in train]
            else:
                t = [
                    row[target]["gold"]
                    for row in tc.values()
                    if row[target] is not None
                ]
            position = int(np.bincount(t, minlength=4).argmax())
            for method, preds in (
                ("training_position_prior", np.full(len(y), position)),
                ("question_overlap", v["lexical"][ix]),
                (
                    "longest_paragraph"
                    if target.startswith("evidence")
                    else "most_mentions",
                    v["frequency_or_length"][ix],
                ),
            ):
                data.append(
                    dict(
                        model=m,
                        target=target,
                        method=method,
                        n=len(y),
                        correct=int((preds == y).sum()),
                        accuracy=(preds == y).mean(),
                    )
                )
            z = v["scores"][:, ix, :]
            p = z.argmax(-1)
            for j, id in enumerate(used):
                old = False
                had = False
                for d in (28, 56, 84, 112):
                    scores = z[d - 1, j].copy()
                    gold = scores[y[j]]
                    scores[y[j]] = -np.inf
                    ok = int(p[d - 1, j]) == y[j]
                    a = ans.get(id, {}).get(f"depth_{d}")
                    event = ""
                    if a:
                        now = a["em"]
                        event = (
                            ("full_correct" if now else "full_wrong")
                            if m == "d112"
                            else (
                                "stayed_correct"
                                if old and now
                                else "first_correct"
                                if now and not had
                                else "recovered"
                                if now
                                else "became_wrong"
                                if old
                                else "wrong"
                            )
                        )
                        had |= now
                        old = now
                    association.append(
                        dict(
                            model=m,
                            id=id,
                            group=rmap[id]["group"],
                            depth=d,
                            target=target,
                            label=int(y[j]),
                            correct=int(ok),
                            margin=float(gold - scores.max()),
                            answer_event=event,
                        )
                    )
    table(dest / "readout_baselines.csv", data)
    table(dest / "readout_answer_events.csv", association)


if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("dataset", choices=("2Wiki", "MuSiQue"))
    main(a.parse_args().dataset)
