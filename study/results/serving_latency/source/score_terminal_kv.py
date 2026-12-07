"""Compare decode work, quality, and resident attention KV for both cache layouts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from score_convergence_infra import FAMILY, band, rank_test

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "terminal_kv"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def rows_for(prefix):
    return [r for f in sorted(OUT.glob(prefix + "-*.jsonl")) for r in read(f)]


def main():
    proto = json.loads((ROOT / "draft_depth/protocol.json").read_text())
    legacy = (
        pd.read_csv(ROOT / "convergence_infra/summary.csv")
        .query("setting=='native'")
        .sort_values("residual64")
    )
    outputs = []
    old = []
    for m in legacy.model:
        original = read(ROOT / f"convergence_infra/compact_{m}.jsonl")
        for layout in ["full", "compact"]:
            a = [r[layout] for r in original]
            old.append(
                dict(
                    model=m,
                    layout=layout,
                    n=len(a),
                    prefill_s=np.mean([z["prefill_s"] for z in a]),
                    decode_s=np.mean([z["decode_s"] for z in a]),
                    request_s=np.mean([z["time"] for z in a]),
                    tokens_per_s=23 * len(a) / sum(z["decode_s"] for z in a),
                )
            )
        for mode in ["gsm", "wiki"]:
            rows = rows_for(f"{mode}-{m}")
            ids = proto["solution_test"] if mode == "gsm" else list(range(4))
            assert len(rows) == len(ids) and {r["id"] for r in rows} == set(ids)
            rows.sort(key=lambda r: ids.index(r["id"]))
            for r in rows:
                assert (
                    r["R"] == proto["target"][m]
                    and r["arms"]["full"]["first"] == r["arms"]["terminal"]["first"]
                )
                assert r["arms"]["full"]["kv_bytes"] > r["arms"]["terminal"]["kv_bytes"]
                if mode == "wiki":
                    assert (
                        r["prompt_tokens"] == 1024
                        and len(r["ref"]) == 512
                        and all(len(z["nll"]) == 511 for z in r["arms"].values())
                    )
            for layout in ["full", "terminal"]:
                a = [r["arms"]["full"] for r in rows]
                b = [r["arms"][layout] for r in rows]
                n = len(a)
                rng = np.random.default_rng(3404)
                ix = rng.integers(n, size=(5000, n))
                ts = np.array([z["decode_s"] for z in a])
                us = np.array([z["decode_s"] for z in b])
                lo, hi = band(ts, us, ix)
                record = dict(
                    model=m,
                    layout=layout,
                    test=mode,
                    windows=n,
                    R=rows[0]["R"],
                    prefill_s=np.mean([z["prefill_s"] for z in b]),
                    layout_s=np.mean([z["layout_s"] for z in b]),
                    decode_s=us.mean(),
                    decode_speed=ts.sum() / us.sum(),
                    lo=lo,
                    hi=hi,
                    kv_mib=np.mean([z["kv_bytes"] for z in b]) / 2**20,
                    kv_ratio=sum(z["kv_bytes"] for z in a)
                    / sum(z["kv_bytes"] for z in b),
                )
                if mode == "wiki":
                    record.update(
                        decode_tokens=511 * n,
                        ppl=np.exp(np.mean([z["nll"] for z in b])),
                        agreement=np.mean(
                            [np.array(x["picks"]) == y["picks"] for x, y in zip(a, b)]
                        ),
                    )
                    ca = np.mean([z["nll"] for z in a], axis=1)
                    cb = np.mean([z["nll"] for z in b], axis=1)
                    q = np.quantile(np.exp((cb - ca)[ix].mean(1)), [0.025, 0.975])
                    record.update(
                        ppl_ratio=np.exp((cb - ca).mean()),
                        ppl_ratio_lo=q[0],
                        ppl_ratio_hi=q[1],
                    )
                else:
                    delta = np.array(
                        [int(y["correct"]) - int(x["correct"]) for x, y in zip(a, b)]
                    )
                    na = np.array([len(z["tokens"]) - 1 for z in a])
                    nb = np.array([len(z["tokens"]) - 1 for z in b])
                    boot = (nb[ix].sum(1) / na[ix].sum(1)) * (
                        ts[ix].sum(1) / us[ix].sum(1)
                    )
                    lo_rate, hi_rate = np.quantile(boot, [0.025, 0.975])
                    record.update(
                        rate_ratio=(nb.sum() / us.sum()) / (na.sum() / ts.sum()),
                        rate_lo=lo_rate,
                        rate_hi=hi_rate,
                    )
                    record.update(
                        decode_tokens=sum(len(z["tokens"]) - 1 for z in b),
                        correct=sum(z["correct"] for z in b),
                        fix=sum(delta == 1),
                        harm=sum(delta == -1),
                        caps=sum(z["reason"] == "limit" for z in b),
                        identical=sum(x["tokens"] == y["tokens"] for x, y in zip(a, b)),
                    )
                record["tokens_per_s"] = record["decode_tokens"] / us.sum()
                outputs.append(record)
    pd.DataFrame(old).to_csv(
        OUT / "previous_timing.csv", index=False, float_format="%.8g"
    )
    s = pd.DataFrame(outputs)
    s.to_csv(OUT / "summary.csv", index=False, float_format="%.8g")
    base = s.query("test=='gsm' and layout=='full'").set_index("model")
    term = s.query("test=='gsm' and layout=='terminal'").set_index("model").copy()
    term["delta_correct"] = term.correct - base.correct
    term["residual64"] = legacy.set_index("model").residual64
    term["family"] = [FAMILY[m] for m in term.index]
    ranks = []
    for key in ("delta_correct", "rate_ratio", "kv_ratio"):
        r, p = rank_test(-term.residual64, term[key])
        fam = term.groupby("family")[["residual64", key]].mean()
        fr, fp = rank_test(-fam.residual64, fam[key])
        ranks.append(
            dict(measure=key, rho=r, exact_p=p, family_rho=fr, family_exact_p=fp)
        )
    pd.DataFrame(ranks).to_csv(
        OUT / "correlations.csv", index=False, float_format="%.8g"
    )


if __name__ == "__main__":
    main()
