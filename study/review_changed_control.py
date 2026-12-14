"""W1.1: final-choice coverage conditional on a change, with a matched five-way answer set."""

import json

import numpy as np
import pandas as pd
import torch

from audit_stepwise_candidates import predict, true_option_ranks
from stepwise_control import DEVICE, IDS, OUT, ROOT, LoopAttention, tables


@torch.inference_mode()
def main():
    model = LoopAttention().to(DEVICE).eval()
    model.query.copy_(
        torch.as_tensor(
            np.loadtxt(OUT / "control_query_weights.csv", delimiter=","), device=DEVICE
        )
    )
    rows, keys, values, chain = tables(3)
    pairs = json.loads(
        (ROOT / "results/tml-d24-varloop-research/probe_bank/patch200.json").read_text()
    )["pairs"]
    ix = [p["ix"] for p in pairs]
    assert len(ix) == len({i // 2 for i in ix}) == 200 and min(ix) >= 5000
    assert [rows[i]["gold"] for i in ix] == [p["gold"] for p in pairs]
    options = torch.tensor(
        [[IDS[v] for v in rows[i]["options"]] for i in ix], device=DEVICE
    )
    state = predict(model, keys[ix], values[ix], chain[ix, 0], 5)
    assert torch.equal(state[:, :3].argmax(2), chain[ix, 1:4])
    depths = [1, 3, 5]
    scores = state[:, [t - 1 for t in depths]].gather(
        2, options[:, None].expand(-1, 3, -1)
    )
    published = np.array(
        [
            [p["arms"]["identity"][str(t)]["option_logits"] for t in depths]
            for p in pairs
        ]
    )
    result = []
    for name, z in [("stepwise", scores.cpu().numpy()), ("Inkling-V", published)]:
        for j, d in enumerate(depths[1:], 1):
            final = z[:, j].argmax(1)
            ranks = true_option_ranks(z[:, :1], final)[:, 0]
            changed = ranks > 1
            assert np.array_equal(changed, final != z[:, 0].argmax(1))
            for k in (1, 2, 3, 5):
                hits = ranks <= k
                result.append(
                    dict(
                        model=name,
                        passes=d,
                        k=k,
                        questions=len(ix),
                        all_hits=hits.sum(),
                        changes=changed.sum(),
                        hits_on_changes=hits[changed].sum(),
                        conditional=hits[changed].mean(),
                        uniform_other_four=(k - 1) / 4,
                    )
                )
    pd.DataFrame(result).to_csv(
        ROOT / "results/review_evidence/changed_control.csv", index=False
    )


if __name__ == "__main__":
    main()
