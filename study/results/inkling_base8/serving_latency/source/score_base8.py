"""Write only Base-specific outputs and separate eight-checkpoint summaries."""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from paper_depths import BASE, DEFAULTS

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "inkling_base8"
R = DEFAULTS[BASE]


def facts():
    import analyze_paired_multihop as analysis
    import score_varloop3 as paired

    paired.VAR, paired.R, paired.OUT = BASE, R, OUT
    paired.multihop()
    analysis.main(OUT / "paired_multihop")


def natural():
    from tokenizers import Tokenizer
    from loop_roles_engine import path_of
    from score_natural_profile import early_late, extended, metrics, score_one, write

    tk = Tokenizer.from_file(str(path_of(BASE) / "tokenizer.json"))
    folder = RESULTS / "natural_profile"
    live, replay, rows, audit, layers = score_one(folder, BASE, tk)
    write(OUT / "profile_check.csv", [audit])
    write(OUT / "profile_layers.csv", layers)
    write(OUT / "profile_early_late.csv", list(early_late(BASE, live)))
    write(OUT / "profile_extended.csv", [extended(BASE, replay)])
    write(
        OUT / "profile_steps.csv",
        [*metrics(BASE, "live", live), *metrics(BASE, "replay32", replay)],
    )
    top, step, qid = live["top"], live["step"], live["qid"]
    assert len(set(qid)) == 48 and top.shape == (len(qid), R)
    write(
        OUT / "online.csv",
        [
            dict(
                start=i,
                end=i + 1,
                positions=len(qid),
                flips=(top[:, i] != top[:, i - 1]).sum(),
                flip_fraction=(top[:, i] != top[:, i - 1]).mean(),
                median_step=np.median(step[:, i - 1]),
            )
            for i in range(1, R)
        ],
    )
    records = [
        json.loads(s)
        for f in sorted((folder / BASE).glob("batch_*/responses.jsonl"))
        for s in f.read_text().splitlines()
    ]
    write(
        OUT / "generations.csv",
        [
            dict(
                id=r["id"],
                stopped=r["stopped"],
                generated_including_stop=len(r["pieces"]),
                prompt=r["prompt_len"],
            )
            for r in records
        ],
    )
    traces = pd.concat(
        [
            pd.read_csv(p)
            for p in sorted(
                (RESULTS / "loop128_distance/prompts").glob(f"{BASE}_*.csv")
            )
        ]
    )
    assert len(traces) == 16 * 128 and not traces.duplicated(["prompt", "pass"]).any()
    assert (traces.loc[traces["pass"] == 128, "distance_to_128"] == 0).all()
    traces["step"] = traces.distance_from_previous / traces.state_norm
    traces.groupby("pass")[["distance_relative_to_pass_1", "step"]].median().to_csv(
        OUT / "distance128.csv"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["natural", "facts"])
    globals()[p.parse_args().mode]()
