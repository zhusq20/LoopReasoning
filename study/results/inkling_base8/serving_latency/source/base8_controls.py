"""Run Figure 3 on the Base checkpoint with the original groups and edit locations."""

import argparse
from pathlib import Path

import pandas as pd
import varloop3_controls as controls
from review2_inkling_interventions import bridge_spec
from review2_pass_c import load_engine
from paper_depths import BASE, DEFAULTS

OUT = controls.ROOT / "results/inkling_base8"


def spec(tk, stem, tail):
    return bridge_spec(tk, dict(stem=stem, tail=tail), False)


def score_transfer():
    rows = pd.read_csv(OUT / "restore.csv")
    text = pd.read_csv(OUT / "text_switch.csv").assign(arm="text", restore="none")
    base = rows.loc[rows.arm.eq("clean"), ["task", "id", "orig", "cf", "pred"]]
    base = base.rename(columns={"pred": "before", "orig": "original"})
    both = pd.concat([rows, text], ignore_index=True)
    assert not both.duplicated(["task", "id", "arm", "restore"]).any()
    both = both.merge(base, on=["task", "id", "cf"], how="left", validate="m:1")
    assert both.before.notna().all() and (both.cf != both.original).all()
    both["matched"] = both.pred == both.cf
    both["changed_to_target"] = both.matched & (both.before != both.cf)
    both["original_to_target"] = both.matched & (both.before == both.original)
    scores = both.groupby(["task", "arm", "restore"]).agg(
        size=("id", "size"),
        sum=("matched", "sum"),
        changed_to_target=("changed_to_target", "sum"),
        original_to_target=("original_to_target", "sum"),
    )
    assert (scores["size"] == 176).all()
    scores.to_csv(OUT / "transfer.csv")


def main(args):
    controls.OUT = OUT
    e = load_engine(BASE, args.weights)
    assert e.R == DEFAULTS[BASE] == controls.R
    e.K = 12
    if not args.only or args.only == "bridge":
        old = controls.restore.old
        saved = old.specs
        try:
            # The original inference code and its checksum stay unchanged.
            old.specs = spec
            controls.bridge(e, args.weights)
        finally:
            old.specs = saved
        score_transfer()
    if not args.only or args.only == "subject":
        controls.subject(e, args.source)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--only", choices=("subject", "bridge"))
    main(p.parse_args())
