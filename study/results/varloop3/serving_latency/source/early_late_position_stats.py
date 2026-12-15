"""Summarize within-prompt movements, with equal weight for each question."""

import argparse
import numpy as np
from early_late_coverage import MODELS, ROOT
from early_late_report import inputs
from score_early_late import interval, load, table


def main(ds):
    rows = [r for r in inputs("eval") if r["dataset"] == ds]
    ids = {r["id"] for r in rows}
    out = []
    for m in MODELS:
        path = ROOT / "eval" / m / "text_positions"
        if not ids <= {p.name[:-8] for p in path.glob("*.json.gz")}:
            continue
        data = load(path, rows)
        g = [r["group"] for r in rows]
        dory = m.startswith("dory")
        for i in range(len(data[0]["step_quantiles"])):
            med = [r["step_quantiles"][i][3] for r in data]
            out.append(
                dict(
                    model=m,
                    metric="median_real_position_step",
                    ends_at_round=i + 2,
                    **interval(med, g, "median"),
                )
            )
        if not dory:
            rates = [
                r["positions_late_shorter"] / r["real_text_positions"] for r in data
            ]
            out.append(
                dict(
                    model=m,
                    metric="mean_within_question_fraction_late_shorter",
                    ends_at_round=None,
                    **interval(rates, g),
                )
            )
            out.append(
                dict(
                    model=m,
                    metric="fraction_questions_majority_positions_late_shorter",
                    ends_at_round=None,
                    **interval(np.asarray(rates) > 0.5, g),
                )
            )
    if out:
        table(ROOT / "summary" / ds / "model_text_positions.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("2Wiki", "MuSiQue", "GSM8K"))
    main(p.parse_args().dataset)
