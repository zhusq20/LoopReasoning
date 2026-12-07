"""Merge per-model scores into results/loop_roles/summary and score the steering runs."""
import gzip
import json

import numpy as np
import pandas as pd

import score_loop_roles as S
from loop_roles import build

P = S.SRC/"summary_parts"
OUT = S.SRC/"summary"


def share(values):
    lo_hi = S.boot(values)
    return round(100*lo_hi[0], 1), round(100*lo_hi[1], 1), round(100*lo_hi[2], 1)


def steer2(name):
    """Follow-up pushes: two-hop questions and the math operand position."""
    rows = []
    for task in ("twohop", "math"):
        path = S.SRC/name/f"steer2_{task}.jsonl.gz"
        if not path.exists():
            continue
        alpha = json.loads((S.SRC/name/f"steer2_{task}_alpha.json").read_text())
        df = pd.DataFrame([json.loads(l) for l in gzip.open(path, "rt")])
        if "pos" not in df:
            df["pos"] = "pos_operand"
            chosen_alpha = {"pos_operand": alpha["alpha"]}
            manip = {"pos_operand": alpha["shares"][str(alpha["alpha"])]}
        else:
            chosen_alpha = {p: v["alpha"] for p, v in alpha.items()}
            manip = {p: v["shares"][str(v["alpha"])] for p, v in alpha.items()}
        base = df[df.direction == "none"]
        rows.append(dict(model=name, task=task, pos="none", k=None, direction="none", alpha=0.0, n=len(base),
                         **{c: share((base.category == c).values) for c in ("used", "unaffected")}))
        for (pos, k, direction), g in df[df.direction != "none"].groupby(["pos", "k", "direction"]):
            for al, gg in g.groupby(g.alpha.fillna(-1)):
                row = dict(model=name, task=task, pos=pos, k=int(k), direction=direction,
                           alpha=None if al == -1 else al, chosen=al == chosen_alpha.get(pos) or direction == "patch",
                           chosen_alpha=chosen_alpha.get(pos), manipulation=manip.get(pos), n=len(gg))
                for c in ("used", "copied", "bridge", "unaffected", "other"):
                    row[c] = share((gg.category == c).values)
                rows.append(row)
    return rows


def span(name):
    """Stronger two-hop replacement: last token or whole subject name, once or every loop from k."""
    path = S.SRC/name/"steer2_span.jsonl.gz"
    if not path.exists():
        return []
    df = pd.DataFrame([json.loads(l) for l in gzip.open(path, "rt")])
    tw = pd.DataFrame([json.loads(l) for l in gzip.open(S.SRC/name/"steer2_twohop.jsonl.gz", "rt")])
    once = tw[(tw.direction == "patch") & (tw.pos == "pos_subject")].assign(scope="last", when="once")
    df = pd.concat([df, once[df.columns.intersection(once.columns)]], ignore_index=True)
    rows = []
    for (k, scope, when), g in df.groupby(["k", "scope", "when"]):
        noans = g.category.isin(["other", "empty"]).values
        rows.append(dict(model=name, k=int(k), scope=scope, when=when, n=len(g),
                         used=share((g.category == "used").values),
                         unaffected=share((g.category == "unaffected").values),
                         no_answer_or_other=share(noans)))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    s1, q1, n2, t1, qt, p2, s4, s3, s3b, s3c = {}, {}, {}, [], [], [], [], [], [], []
    for name in S.MODELS:
        d = P/name
        if not (d/"exp1_answer.json").exists():
            print("missing", name)
            continue
        s1.update(json.loads((d/"exp1_answer.json").read_text()))
        q1.update(json.loads((d/"exp1_question.json").read_text()))
        n2.update(json.loads((d/"exp2_native.json").read_text()))
        t1.append(pd.read_csv(d/"exp1_transitions.csv"))
        qt.append(pd.read_csv(d/"exp1_question_transitions.csv"))
        p2.append(pd.read_csv(d/"exp2_probe.csv"))
        s4.append(pd.read_csv(d/"exp4_steps.csv"))
        if (S.SRC/name/"steer.jsonl.gz").exists():
            rows = build(S.tokenizer(name))
            s3 += S.exp3(name, dict(dir=S.SRC/name), rows)
        s3b += steer2(name)
        s3c += span(name)
        print("merged", name, flush=True)
    (OUT/"exp1_answer.json").write_text(json.dumps(s1, indent=1))
    (OUT/"exp1_question.json").write_text(json.dumps(q1, indent=1))
    (OUT/"exp2_native.json").write_text(json.dumps(n2, indent=1))
    pd.concat(t1).to_csv(OUT/"exp1_transitions.csv", index=False)
    pd.concat(qt).to_csv(OUT/"exp1_question_transitions.csv", index=False)
    pd.concat(p2).to_csv(OUT/"exp2_probe.csv", index=False)
    pd.concat(s4).to_csv(OUT/"exp4_steps.csv", index=False)
    pd.DataFrame(s3).to_csv(OUT/"exp3_steer.csv", index=False)
    pd.DataFrame(s3b).to_csv(OUT/"exp3b_steer_followup.csv", index=False)
    pd.DataFrame(s3c).to_csv(OUT/"exp3c_twohop_span.csv", index=False)
    alphas = {}
    for name in S.MODELS:
        f = S.SRC/name/"alpha.json"
        if f.exists():
            a = json.loads(f.read_text())
            alphas[name] = dict(alpha=a["alpha"], manipulation=a["shares"][str(a["alpha"])], dev_items=a["dev_items"])
    (OUT/"exp3_alpha.json").write_text(json.dumps(alphas, indent=1))


if __name__ == "__main__":
    main()
