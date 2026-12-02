"""Paired held-out measurements after choosing model-specific draft depths."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from score_convergence_infra import FAMILY, band, rank_test

OUT = Path(__file__).resolve().parent / "results/draft_depth"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired_estimate(a, b, ix):
    a, b = np.array(a), np.array(b)
    lo, hi = band(a, b, ix)
    return a.sum() / b.sum(), lo, hi


def summarize(engine, model, phase, rows, baseline, selection):
    output = []
    n = len(rows)
    ix = np.random.default_rng(15602).integers(n, size=(5000, n))
    assert len({r["id"] for r in rows}) == n
    for k in rows[0]["arms"]:
        a = [r["arms"][baseline] for r in rows]
        b = [r["arms"][k] for r in rows]
        request_speed, req_lo, req_hi = paired_estimate(
            [v["seconds"] for v in a], [v["seconds"] for v in b], ix
        )
        speed, lo, hi = paired_estimate(
            [z["decode_s"] for z in a], [z["decode_s"] for z in b], ix
        )
        R = rows[0]["target"]
        ns = np.array([len(z["tokens"]) - 1 for z in b])
        if engine == "pipeline":
            steps = np.array([z["calls"] for z in b])
        elif k == baseline:
            steps = ns * R
        else:
            proposed = np.array([z["proposed"] for z in b])
            hits = np.array([z["accepted"] for z in b])
            tail = ns - proposed - hits
            assert np.isin(tail, [-1, 0, 1]).all()
            steps = (proposed + np.maximum(0, tail)) * R + proposed * int(k)
        for z, count in zip(b, steps):
            if "decode_loop_steps" in z:
                assert z["decode_loop_steps"] == count
        if k == baseline:
            assert np.array_equal(steps, ns * R)
        gamma, gamma_lo, gamma_hi = paired_estimate(ns * R, steps, ix)
        v = dict(
            request_speed=request_speed,
            request_lo=req_lo,
            request_hi=req_hi,
            gamma=gamma,
            gamma_lo=gamma_lo,
            gamma_hi=gamma_hi,
            steps=int(steps.sum()),
            generated_after_prefill=int(ns.sum()),
            gamma_mean=np.mean(ns[steps > 0] * R / steps[steps > 0]),
            engine=engine,
            model=model,
            phase=phase,
            config=k,
            selected=(k == selection),
            R=rows[0]["target"],
            n=n,
            speed=speed,
            lo=lo,
            hi=hi,
            seconds=np.mean([z["seconds"] for z in b]),
            decode_s=np.mean([z["decode_s"] for z in b]),
            prefill_s=np.mean([z["prefill_s"] for z in b]),
            identical=sum(x["tokens"] == y["tokens"] for x, y in zip(a, b)),
            token_count=sum(len(z["tokens"]) for z in b),
        )
        if phase != "solutions":
            assert all(len(z["tokens"]) == 24 for z in b)
        else:
            assert all(0 < len(z["tokens"]) <= 256 for z in b)
            delta = np.array(
                [int(y["correct"]) - int(x["correct"]) for x, y in zip(a, b)]
            )
            v.update(
                correct=sum(z["correct"] for z in b),
                fix=int(sum(delta == 1)),
                harm=int(sum(delta == -1)),
                caps=sum(z["reason"] == "limit" for z in b),
            )
        if engine == "single" and k != baseline:
            hits = sum(z["accepted"] for z in b)
            proposals = sum(z["proposed"] for z in b)
            assert 0 <= hits <= proposals and proposals > 0
            v.update(hits=hits, proposed=proposals, accept=100 * hits / proposals)
        if engine == "pipeline":
            v.update(
                first_committed=sum(z["committed_first"] for z in b),
                second_committed=sum(z["committed_second"] for z in b),
            )
        if (
            engine == "pipeline"
            and phase == "test"
            and k == selection
            and b[0].get("first_proposals") is not None
        ):
            first = sum(z["first_proposals"] for z in b)
            second = sum(z["second_proposals"] for z in b)
            v.update(
                first_proposals=first,
                second_proposals=second,
                branch_commit_pct=100
                * (v["first_committed"] + v["second_committed"])
                / (first + second),
            )
        if phase == "test":
            half = str(v["R"] // 2) if engine == "single" else f"{v['R'] // 2}:0"
            v["vs_half"], v["vs_half_lo"], v["vs_half_hi"] = paired_estimate(
                [r["arms"][half]["decode_s"] for r in rows],
                [z["decode_s"] for z in b],
                ix,
            )
        if phase == "calibration" and k != baseline:
            draft_keys = [key for key in rows[0]["arms"] if key != baseline]
            times = np.array(
                [[row["arms"][key]["decode_s"] for row in rows] for key in draft_keys]
            )
            winners = times[:, ix].sum(axis=2).argmin(axis=0)
            v["calibration_win_pct"] = 100 * np.mean(winners == draft_keys.index(k))
        if phase == "test" and engine == "pipeline":
            anchor = "4:8" if model == "huginn-0125" else "1:2"
            v["vs_dual_anchor"], v["vs_dual_lo"], v["vs_dual_hi"] = paired_estimate(
                [r["arms"][anchor]["decode_s"] for r in rows],
                [z["decode_s"] for z in b],
                ix,
            )
        output.append(v)
    return output


def main():
    cfg = json.loads((OUT / "protocol.json").read_text())
    assert not set(cfg["calibration"]) & set(cfg["test"])
    old = (
        pd.read_csv(OUT.parent / "convergence_infra/summary.csv")
        .query("setting=='native'")
        .set_index("model")
    )
    models = list(old.sort_values("residual64").index)
    all_rows = []
    prompt_hashes = {}
    for e in ["single", "pipeline"]:
        for m in models if e == "single" else cfg["pipeline_candidates"]:
            key = f"{e}-{m}"
            selection = json.loads((OUT / f"{key}-decode-selection.json").read_text())
            selected = str(selection["selected"])
            base = "0" if e == "single" else "0:0"
            calpath = OUT / f"{key}-calibration.jsonl"
            assert (
                selection["cal_sha256"]
                == hashlib.sha256(calpath.read_bytes()).hexdigest()
            )
            for phase in ["calibration", "test"] + (
                ["solutions"] if e == "single" else []
            ):
                paths = (
                    sorted(OUT.glob(f"{key}-solutions-*.jsonl"))
                    if phase == "solutions"
                    else [OUT / f"{key}-{phase}.jsonl"]
                )
                rows = [r for f in paths for r in read(f)]
                ids = cfg["solution_test" if phase == "solutions" else phase]
                assert len(rows) == len(ids) and {r["id"] for r in rows} == set(ids)
                rows.sort(key=lambda r: ids.index(r["id"]))
                for r in rows:
                    assert (
                        r["model"] == m
                        and r["phase"] == phase
                        and r["target"] == cfg["target"][m]
                    )
                    assert set(r["arms"]) == set(rows[0]["arms"])
                    assert (
                        prompt_hashes.setdefault((m, r["id"]), r["prompt_sha256"])
                        == r["prompt_sha256"]
                    )
                    assert all(a["seconds"] > 0 for a in r["arms"].values())
                if phase == "calibration":
                    arms = cfg[
                        "candidates" if e == "single" else "pipeline_candidates"
                    ][m]
                    assert set(rows[0]["arms"]) == {base, *map(str, arms)}
                    best = min(
                        arms,
                        key=lambda d: (
                            sum(r["arms"][str(d)]["decode_s"] for r in rows),
                            d,
                        ),
                    )
                    assert str(best) == selected
                if e == "pipeline" and phase == "test":
                    count_rows = read(OUT / f"{key}-counts.jsonl")
                    assert {r["id"] for r in count_rows} == set(ids) and len(
                        count_rows
                    ) == len(ids)
                    look = {r["id"]: r["arms"][selected] for r in count_rows}
                    for r in rows:
                        counts = look[r["id"]]
                        data = r["arms"][selected]
                        for k in (
                            "calls",
                            "tokens",
                            "committed_first",
                            "committed_second",
                        ):
                            assert counts[k] == data[k]
                        for k in ("first_proposals", "second_proposals"):
                            data[k] = counts[k]
                all_rows.extend(summarize(e, m, phase, rows, base, selected))
    s = pd.DataFrame(all_rows)
    s.to_csv(OUT / "summary.csv", index=False, float_format="%.8g")
    ranks = []
    for phase in ["test", "solutions"]:
        g = s.query("engine=='single' and phase==@phase and selected").set_index(
            "model"
        )
        g["residual"] = old.residual64
        g["family"] = [FAMILY[m] for m in g.index]
        h = s.query("engine=='single' and phase==@phase and config!='0'").copy()
        h = h[h.config == h.R.floordiv(2).astype(str)].set_index("model")
        if len(h) == 7:
            g["half_speed"] = h.speed
            g["half_accept"] = h.accept
        for measure in ["speed", "accept", "gamma"] + (
            ["half_speed", "half_accept"] if len(h) == 7 else []
        ):
            r, p = rank_test(-g.residual, g[measure])
            fam = g.groupby("family")[["residual", measure]].mean()
            f, fp = rank_test(-fam.residual, fam[measure])
            ranks.append(
                dict(
                    phase=phase, measure=measure, rho=r, p=p, family_rho=f, family_p=fp
                )
            )
    pd.DataFrame(ranks).to_csv(
        OUT / "correlations.csv", index=False, float_format="%.8g"
    )


if __name__ == "__main__":
    main()
