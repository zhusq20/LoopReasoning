"""Apply Table 5's closest-lag criterion to each complete set of trajectories."""

import json
import hashlib

import numpy as np
import pandas as pd

from base8_phase import LABELS, DEST, BASE, OUT, CACHE
from score_phase_probe import states


def summarize():
    archive = []
    for label in LABELS[2:]:
        train = json.loads((OUT / (label + ".json")).read_text())
        key = label.split("_")
        assert len(train["depth_loss_gradnorm"]) == int(key[2])
        assert np.isfinite(train["depth_loss_gradnorm"]).all()
        ref = json.loads((OUT / f"two_{key[1]}_{key[2]}.json").read_text())
        assert train["token_sha256"] == ref["token_sha256"]
        with (CACHE / BASE / (label + ".pt")).open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        archive.append(
            dict(
                condition=label,
                sha256=sha,
                token_sha256=train["token_sha256"],
                rounds=train["rounds_computed"],
            )
        )
    pd.DataFrame(archive).to_csv(DEST / "checkpoints.csv", index=False)
    summary, questions, curves, loss_rows = [], [], [], []
    for label in LABELS:
        outfile = DEST / f"outputs_{label}.npz"
        row = dict(condition=label)
        if outfile.is_file():
            x = np.load(outfile)["heldout_loss"]
            assert x.shape == (12, 32) and np.isfinite(x).all()
            row.update({f"loss_{k}": v for k, v in enumerate(x.mean(1), 1)})
            loss_rows.extend(
                dict(condition=label, loop=k, mean_loss=v)
                for k, v in enumerate(x.mean(1), 1)
            )
        path = DEST / f"states_{label}.npz"
        if path.is_file():
            stats, items, _, _ = states(label, path)
            assert len(items) == 32
            row.update(
                n=32,
                step_over_norm=stats["step_over_state"],
                closest3=stats["closest3"],
            )
            questions.extend(items)
            msg = np.load(path)["gates"][:, 1:, :, :, 1, 0].mean((0, 2, 3))
            curves.extend(
                dict(condition=label, loop=k, mean_message=v)
                for k, v in enumerate(msg, 2)
            )
        row["complete"] = path.is_file() and outfile.is_file()
        summary.append(row)
    for rows, filename in [
        (summary, "summary"),
        (questions, "by_question"),
        (curves, "gates"),
        (loss_rows, "losses"),
    ]:
        if rows:
            pd.DataFrame(rows).to_csv(DEST / (filename + ".csv"), index=False)
    print(sum(x["complete"] for x in summary), "/", len(summary), flush=True)


if __name__ == "__main__":
    summarize()
