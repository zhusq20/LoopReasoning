"""Paired training-schedule comparisons on identical texts and layers."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from section5_grid_summary import decompose, interval, records, resamples


def load(db):
    keys, values = [], []
    for meta, key, d in records(db):
        core = [g[0] == "loop" for g in meta["grid"]]
        x = d["values"][core, :, 0][
            :, [meta["measures"].index(k) for k in ("entropy", "update", "write_cos")]
        ]
        x[:, 1] = np.log(x[:, 1].clip(min=1e-30))
        keys.append(key)
        values.append(x)
    return keys, np.stack(values), meta


def run(args):
    table = []
    for model in ("inkling-2-mini", "tml-d24-varloop-research"):
        root = args.raw / model / args.stage
        for seed in [117, 519]:
            k1, a, meta = load(root / f"three_{seed}.db")
            k2, b, meta2 = load(root / f"mixed_{seed}.db")
            assert k1 == k2 and len(k1) == (32 if args.stage == "pilot" else 20965)
            assert (
                meta["delta_sha256"] != meta2["delta_sha256"]
                and meta["corpus"] == meta2["corpus"]
            )
            width = 12
            for j, metric in enumerate(("entropy", "log_update", "write_cos")):
                n = a.shape[1]
                paired = np.stack(
                    list(resamples(np.c_[a[:, :, j], b[:, :, j]], args.draws))
                )
                xs = [
                    x.reshape(len(paired), n // width, width)
                    for x in (paired[:, :n], paired[:, n:])
                ]
                for start in (0, 1):
                    fixed, mixed = [decompose(x[:, start:]) for x in xs]
                    for i, component in enumerate(("layer", "loop", "interaction")):
                        result = interval(mixed[:, i] - fixed[:, i])
                        table.append(
                            dict(
                                model=model,
                                seed=seed,
                                texts=len(k1),
                                measure=metric,
                                component=component,
                                first_round=start + 1,
                                fixed_three=fixed[0, i],
                                mixed_one_to_five=mixed[0, i],
                                mixed_minus_fixed=result["value"],
                                low=result["low"],
                                high=result["high"],
                            )
                        )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(table).to_csv(args.out, index=False, float_format="%.8g")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("--stage", default="pilot", choices=("pilot", "forward"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--draws", type=int, default=2000)
    run(p.parse_args())
