"""Run the original exit-depth schedules on the base release."""

from types import SimpleNamespace

import inkling_exit_round_training as train
from paper_depths import BASE

OUT = train.ROOT / "results/inkling_base8/training"
CACHE = train.ROOT.parents[1] / "experiment-runs/inkling_base8"
TRAIN = train.ROOT.parent / "varloop-fixed-training/study/data/gsm8k_train.jsonl"


def run():
    train.NAME = BASE
    train.DEST = OUT
    for schedules, steps in [(["two", "three", "four"], [96, 192]), (["mixed"], [96])]:
        train.run(
            SimpleNamespace(
                schedules=schedules,
                seeds=[117, 519],
                save_at=steps,
                train=TRAIN,
                cache=CACHE,
            )
        )


if __name__ == "__main__":
    run()
