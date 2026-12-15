"""Figure 6c,d. Use one pass over the same 714 questions to recover both readouts."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch

from loop_roles import build, batches
from loop_roles_engine import Engine
from loop_coda_evidence import inkling_steps
from score_base8 import OUT, R, BASE


def change(new, old):
    return (new - old).norm(dim=-1) / old.norm(dim=-1)


@torch.inference_mode()
def run():
    e = Engine(BASE)
    rows = build(e)
    assert len(rows) == 714
    for r in rows:
        r["target"] = r["cands"][r["values"][-1]][0]
        assert all(len(r["cands"][v]) == 1 for v in r["values"])
    obs = []
    for start, batch in enumerate(batches(rows, 8)):
        gold = torch.tensor([r["target"] for r in batch], device="cuda")
        n = max(len(r["ids"]) for r in batch)
        prefix = []
        prev = None
        model = e.model
        # Capture the exact recurrent boundary consumed by the output layers.
        original = model.coda_hidden_prepared

        def read(state, *args):
            first = model.prelude_blocks * model.config.width
            prefix[:] = [state[:, first:-1].view(len(batch), n, -1).float()]
            return original(state, *args)

        model.coda_hidden_prepared = read
        try:
            for d, (z, x, y) in enumerate(
                inkling_steps(model, batch, 10, e.pad, start == 0), 1
            ):
                p = z.softmax(-1)
                full = [
                    h[: len(r["ids"])].flatten()
                    for h, r in zip(prefix[0], batch, strict=True)
                ]
                top = z.argmax(-1).tolist()
                lp = (z.gather(1, gold[:, None])[:, 0] - z.logsumexp(-1)).tolist()
                moves = [dict() for _ in batch]
                if d > 1:
                    a, b, c, q = prev
                    step = torch.stack(
                        [change(v, w) for v, w in zip(full, c, strict=True)]
                    )
                    values = torch.stack(
                        (
                            change(x.double(), a.double()),
                            change(y.double(), b.double()),
                            step,
                            0.5 * (p - q).abs().sum(1),
                        ),
                        1,
                    ).tolist()
                    moves = [
                        dict(
                            core_relative_step=u,
                            coda_relative_step=v,
                            prefix_step=w,
                            tv=t,
                        )
                        for u, v, w, t in values
                    ]
                for j, r in enumerate(batch):
                    obs.append(
                        dict(
                            key=r["key"],
                            dataset=r["dataset"],
                            steps=r["steps"],
                            words=len(r["question"].split()),
                            loop=d,
                            top_id=top[j],
                            target=r["target"],
                            correct=top[j] == r["target"],
                            gold_logp=lp[j],
                            **moves[j],
                        )
                    )
                prev = x, y, full, p
        finally:
            model.coda_hidden_prepared = original
        if start % 10 == 0:
            print(start, len(rows), flush=True)
    table = pd.DataFrame(obs)
    assert len(table) == 7140 and not table.duplicated(["key", "loop"]).any()
    table.to_csv(OUT / "coda_observations.csv.gz", index=False)
    table[table.loop == R].groupby("dataset")[
        ["core_relative_step", "coda_relative_step"]
    ].median().to_csv(OUT / "coda.csv")
    data = table[(table.steps != 2) | (table.dataset != "GSM8K")]
    estimates = []
    for d, frame in data[data.loop >= 2].groupby("loop"):
        assert len(frame) == 450
        design = np.column_stack(
            (
                np.ones(len(frame)),
                rankdata(frame.words),
                rankdata(frame.steps),
                frame.dataset == "SVAMP",
            )
        )

        def residual(vec):
            v = rankdata(vec)
            return v - design @ np.linalg.lstsq(design, v, rcond=None)[0]

        for field in ("tv", "prefix_step"):
            rho = np.corrcoef(residual(frame.correct), residual(frame[field]))[0, 1]
            estimates.append(dict(loop=d, n=len(frame), field=field, rho=rho))
    pd.DataFrame(estimates).to_csv(OUT / "coda_correlations.csv", index=False)


if __name__ == "__main__":
    run()
