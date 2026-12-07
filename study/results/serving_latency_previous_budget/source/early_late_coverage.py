"""Count finished atomic question records and distinguish full from partial result sets."""

import csv
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent / "results/early_late_loop"
MODELS = (
    "ouro",
    "d112",
    "d28",
    "ouro-raw-injection",
    "middle",
    "middle-prelude-injection",
    "huginn",
    "ouro-1.4b",
    "ouro-2.6b",
    "huginn-0125",
    "parcae-770m",
    "inkling-2-mini",
    "tml-d24-varloop-research",
    "dory1.0-4b-bf16",
)


def count(model):
    p = ROOT / "eval" / model

    def n(folder):
        return sum(1 for f in folder.glob("*.json.gz"))

    return dict(
        model=model,
        trajectory_done=n(p / "trace"),
        trajectory_planned=4616,
        answers_done=n(p / "answers"),
        answers_planned=4616,
        intervention_done=n(p / "intervention"),
        intervention_planned=1536,
        train_done=n(ROOT / "train" / model / "trace"),
        validation_done=n(ROOT / "validation" / model / "trace"),
        reverse_done=n(p / "trace_reverse"),
        no_question_done=n(p / "trace_no_question"),
        extended_done=n(p / "extended"),
        alternate_seed_done=n(p / "alternate"),
        reference_done=n(p / "reference"),
        text_positions_done=n(p / "text_positions"),
        fp32_trajectory_done=n(p / "trace_fp32"),
        fp32_intervention_done=n(p / "intervention_fp32"),
        probe_conditions_done=sum(1 for f in (ROOT / "probes" / model).glob("*.csv")),
    )


def refresh():
    with ThreadPoolExecutor(14) as pool:
        rows = list(pool.map(count, MODELS))
    tmp = ROOT / f"coverage.{os.getpid()}.tmp"
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(ROOT / "coverage.csv")
    return rows


if __name__ == "__main__":
    refresh()
