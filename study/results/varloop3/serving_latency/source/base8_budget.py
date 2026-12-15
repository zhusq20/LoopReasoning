"""Plain completion analogue of the draft and matched filler experiments."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer
from coda_trajectory import GSM_SHA
from convergence_infra_engine import InklingRunner
from kv_rounds import EXAMPLES, DATA
from loop_cot_budget import complete
from review2_flops import Inkling, validate_shapes, IDS, CAPS, DEPTHS, correct
from score_base8 import BASE, OUT

DEST = OUT / "budget"
SHOTS = EXAMPLES.replace(" The answer is ", "\nThe answer is ")
SWITCH = "\nThe answer is "


def protocol(weights):
    DEST.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((weights / "config.json").read_text())["text_config"]
    cost = Inkling(cfg, is_varloop=False)
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == GSM_SHA
    shape = validate_shapes(weights, cost)
    rec = dict(
        shots=SHOTS,
        question="Q: {question}\nA:",
        switch=SWITCH,
        model=BASE,
        depths=DEPTHS,
        budgets=CAPS,
        ids=IDS,
        shape_check=shape,
        sha256=GSM_SHA,
        selection="greedy",
        draft_stop="newline or EOS",
        answer_stop="newline or EOS",
        answer_max=16,
        filler="one encoded period per draft token",
        score="complete numeric line, allowing one final full stop",
        default=3,
    )
    path = DEST / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(rec))
    else:
        path.write_text(json.dumps(rec, indent=2) + "\n")
    return cost


@torch.inference_mode()
def run(args):
    cost = protocol(args.weights)
    data = [json.loads(s) for s in DATA.read_text().splitlines()]
    tk = AutoTokenizer.from_pretrained(args.weights)
    encode = lambda s: tk.encode(s, add_special_tokens=False)
    model = InklingRunner(BASE, args.weights).model
    eos = {tk.eos_token_id}
    # A generated newline closes the current line. The retained draft excludes that symbol.
    stops = eos | {
        v for s, v in tk.get_vocab().items() if tk.decode([v]).startswith("\n")
    }
    (dot,) = encode(".")
    switch = encode(SWITCH)
    for d in args.depths:
        model.model.language_model.config.loop_num_passes = d
        for start in range(0, len(IDS), args.batch):
            ids = IDS[start : start + args.batch]
            out = DEST / f"depth_{d}_{start:03d}.json"
            if out.exists():
                assert json.loads(out.read_text())["ids"] == ids
                continue
            prompts = [
                encode(SHOTS + "Q: " + data[i]["question"] + "\nA:") for i in ids
            ]
            drafts, ended = complete(model, tk, prompts, max(CAPS), stops)
            rows = []
            for b in CAPS:
                for arm in ("generated", "filler"):
                    partial = [
                        x[:b] if arm == "generated" else [dot] * min(len(x), b)
                        for x in drafts
                    ]
                    seqs = [
                        p + x + switch for p, x in zip(prompts, partial, strict=True)
                    ]
                    if arm == "generated" or b:
                        answers, done = complete(model, tk, seqs, 16, stops)
                    for j, i in enumerate(ids):
                        value = tk.decode(answers[j], skip_special_tokens=False)
                        cleaned = value.strip().removesuffix(".")
                        gold = data[i]["answer"].rsplit("#### ", 1)[-1].strip()
                        n, m = len(partial[j]), len(answers[j])
                        counts = cost.question(
                            d, b, len(prompts[j]), n, len(switch), m, n < b, done[j]
                        )
                        if arm == "filler":
                            # No draft proposal is computed at filler positions.
                            counts["total_flops"] -= (n + int(n < b)) * cost.readout
                            counts["two_call_flops"] = counts["total_flops"]
                            counts["head_calls"] = m + int(done[j])
                        rows.append(
                            dict(
                                id=i,
                                depth=d,
                                budget=b,
                                condition=arm,
                                draft_tokens=n,
                                draft_ended=(n < b) if arm == "generated" else None,
                                prompt_tokens=len(prompts[j]),
                                switch_tokens=len(switch),
                                answer_tokens=m,
                                answer_ended=done[j],
                                answer=value,
                                gold=gold,
                                correct=bool(done[j] and correct(cleaned, gold)),
                                total_flops=counts["total_flops"],
                                two_call_flops=counts["two_call_flops"],
                                layers=counts["input_positions"] * (12 + 12 * d),
                            )
                        )
            tmp = out.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(ids=ids, drafts=drafts, ended=ended, rows=rows),
                    allow_nan=False,
                )
                + "\n"
            )
            tmp.replace(out)
            print(
                d,
                start + len(ids),
                [len(x) for x in drafts],
                sum(r["answer_ended"] for r in rows),
                flush=True,
            )


def score():
    table = pd.DataFrame(
        [
            r
            for p in sorted(DEST.glob("depth_*.json"))
            for r in json.loads(p.read_text())["rows"]
        ]
    )
    keys = ["id", "depth", "budget"]
    assert (
        len(table) == 128 * 3 * 5 * 2
        and not table.duplicated(keys + ["condition"]).any()
    )
    assert (table.groupby(keys).draft_tokens.nunique() == 1).all()
    assert (table.query("budget == 0").groupby(keys).answer.nunique() == 1).all()
    table.to_csv(DEST / "cases.csv.gz", index=False)
    summary = table.groupby(["condition", "depth", "budget"]).agg(
        n=("id", "size"),
        right=("correct", "sum"),
        accuracy=("correct", "mean"),
        complete=("answer_ended", "sum"),
        draft=("draft_tokens", "mean"),
        layers=("layers", "mean"),
        reuse=("total_flops", "mean"),
        restart=("two_call_flops", "mean"),
    )
    summary.to_csv(DEST / "summary.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--depths", type=int, nargs="+", default=DEPTHS)
    a = p.parse_args()
    run(a)
    if set(a.depths) == set(DEPTHS):
        score()
