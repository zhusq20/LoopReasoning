"""Paired analysis of the fixed-readout-mask localization and new-subject controls."""

import json
import pandas as pd
from score_bridge_fork import ARMS, IDX, OUT, summary


def main():
    folder = OUT / "sites"
    files = list(folder.glob("raw_*_of_*.csv"))
    n = {int(x.stem.split("_")[-1]) for x in files}
    assert len(n) == 1
    total = n.pop()
    assert len(files) == total
    raw = pd.concat(
        [pd.read_csv(folder / f"raw_{i}_of_{total}.csv") for i in range(total)]
    )
    assert not raw.duplicated(IDX + ["source", "site", "arm"]).any()
    base = pd.read_csv(OUT / "baselines.csv")
    alt = json.loads((folder / "alternate_questions.json").read_text())
    effects = []
    for (source, site), group in raw.groupby(["source", "site"]):
        data = (
            group.pivot(index=IDX, columns="arm", values="pred")
            .reset_index()
            .merge(base, on=IDX, validate="one_to_one")
        )
        assert len(data) == (
            base.pair.isin(alt).sum() if source == "new_subject" else len(base)
        )
        for task, part in [
            ("bridge", data[data.task.eq("bridge")]),
            ("final", data[data.task.ne("bridge")]),
        ]:
            z = part.copy()
            for arm in ARMS:
                z[arm] = part[arm].eq(part.cf)
            effects.append(
                dict(source=source, site=site, task=task, subset="all", **summary(z))
            )
            if source == "original":
                effects.append(
                    dict(
                        source=source,
                        site=site,
                        task=task,
                        subset="alt_available",
                        **summary(z[z.pair.isin(alt)]),
                    )
                )
    out = pd.DataFrame(effects)
    out.to_csv(folder / "effects.csv", index=False)
    print(
        out[out.subset.eq("all")][
            [
                "source",
                "site",
                "task",
                "n",
                "donor",
                "orthogonal",
                "self",
                "over_orthogonal",
                "over_orthogonal_low",
                "over_orthogonal_high",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
