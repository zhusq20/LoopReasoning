"""Summarize matched decode seconds and the stage-instrumented replay separately."""

from pathlib import Path
import csv
import json

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "dory_decode"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired(a, b, ix):
    ratio = a[ix].sum(axis=1) / b[ix].sum(axis=1)
    return a.sum() / b.sum(), *np.quantile(ratio, [0.025, 0.975])


def write(name, rows):
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    timings, stages, mlp_control = [], [], []
    for ds in ("gsm", "math"):
        if ds == "gsm":
            ids = json.loads((RESULTS / "draft_depth/protocol.json").read_text())[
                "test"
            ]
            archive = read(RESULTS / "draft_depth/single-dory1.0-4b-bf16-test.jsonl")
        else:
            ids = [
                v["id"]
                for v in json.loads(
                    (RESULTS / "math_draft_transfer/protocol.json").read_text()
                )["items"][:-1]
            ]
            archive = read(
                RESULTS / "math_draft_transfer/single-dory1.0-4b-bf16-math-0.jsonl"
            )
        rows = [r for p in sorted(OUT.glob(ds + "-*.jsonl")) for r in read(p)]
        assert len(rows) == len(set(ids)) == 32 and {r["id"] for r in rows} == set(ids)
        rows.sort(key=lambda r: ids.index(r["id"]))
        past = {r["id"]: r for r in archive}
        for r in rows:
            assert past[r["id"]]["prompt_sha256"] == r["prompt_sha256"]
            for mode, arm in (("ar", "0"), ("spec", "1")):
                assert (
                    r["arms"]["native_" + mode]["tokens"]
                    == past[r["id"]]["arms"][arm]["tokens"]
                )
                assert (
                    r["arms"]["static_" + mode]["tokens"]
                    == r["arms"]["graph_" + mode]["tokens"]
                )
        ix = np.random.default_rng(21948).integers(len(ids), size=(5000, len(ids)))

        def seconds(arm):
            return np.array([r["arms"][arm]["decode_s"] for r in rows])

        for engine in ("native", "static", "graph"):
            ar, spec = (seconds(engine + "_" + arm) for arm in ("ar", "spec"))
            speed, lo, hi = paired(ar, spec, ix)
            rlo, rhi = np.quantile(
                (ar[ix].sum(1) / spec[ix].sum(1))
                / (seconds("native_ar")[ix].sum(1) / seconds("native_spec")[ix].sum(1)),
                [0.025, 0.975],
            )
            proposals = sum(r["arms"][engine + "_spec"]["proposed"] for r in rows)
            hits = sum(r["arms"][engine + "_spec"]["accepted"] for r in rows)
            timings.append(
                dict(
                    dataset=ds,
                    engine=engine,
                    questions=len(rows),
                    ar_s=ar.mean(),
                    spec_s=spec.mean(),
                    speed=speed,
                    speed_lo=lo,
                    speed_hi=hi,
                    accepted=hits,
                    proposed=proposals,
                    native_ar_time_over_ar=seconds("native_ar").sum() / ar.sum(),
                    native_spec_time_over_spec=seconds("native_spec").sum()
                    / spec.sum(),
                    relative_speedup_lo=rlo,
                    relative_speedup_hi=rhi,
                    native_matching_ar=sum(
                        r["arms"][engine + "_ar"]["tokens"]
                        == r["arms"]["native_ar"]["tokens"]
                        for r in rows
                    ),
                    native_matching_spec=sum(
                        r["arms"][engine + "_spec"]["tokens"]
                        == r["arms"]["native_spec"]["tokens"]
                        for r in rows
                    ),
                )
            )
        mlp_rows = [
            r for p in sorted(OUT.glob("mlp-" + ds + "-*.jsonl")) for r in read(p)
        ]
        assert len(mlp_rows) == len(ids) and {r["id"] for r in mlp_rows} == set(ids)
        mlp_rows.sort(key=lambda r: ids.index(r["id"]))
        for r in mlp_rows:
            assert r["prompt_sha256"] == past[r["id"]]["prompt_sha256"]
            for arm, key in (("ar", "0"), ("spec", "1")):
                native, mlp = (
                    r["arms"][method + "_" + arm] for method in ("native", "mlp")
                )
                assert native["tokens"] == past[r["id"]]["arms"][key]["tokens"]
                assert all(
                    native[k] == mlp[k]
                    for k in ("tokens", "accepted", "proposed", "decode_loop_steps")
                )
        for mode in ("native", "mlp"):
            a, b = (
                np.array([r["arms"][mode + "_" + arm]["decode_s"] for r in mlp_rows])
                for arm in ("ar", "spec")
            )
            speed, lo, hi = paired(a, b, ix)
            mlp_control.append(
                dict(
                    dataset=ds,
                    engine=mode,
                    ar_s=a.mean(),
                    spec_s=b.mean(),
                    speed=speed,
                    speed_lo=lo,
                    speed_hi=hi,
                    same_ar=32,
                    same_spec=32,
                )
            )
        for arm in ("ar", "spec"):
            prof = [r["profile"][arm] for r in rows if r["profile"]]
            assert len(prof) == 8 and {r["id"] for r in rows if r["profile"]} == set(
                ids[:8]
            )
            for role in ("single", "draft", "verify", "rollback_or_commit"):
                n = sum(r["counts"].get(role, 0) for r in prof)
                if n:
                    wall = sum(r["wall_ms"].get(role, 0) for r in prof)
                    stages.append(
                        dict(
                            dataset=ds,
                            arm=arm,
                            role=role,
                            questions=len(prof),
                            calls=n,
                            wall_ms_per_call=wall / n,
                            wall_ms_per_request=wall / len(prof),
                            **{
                                name + "_ms_per_call": sum(
                                    r["stage_ms"].get(role + "_" + name, 0)
                                    for r in prof
                                )
                                / n
                                for name in ("input", "loop", "output")
                            },
                        )
                    )
    write("timing.csv", timings)
    write("stages.csv", stages)
    write("mlp_control.csv", mlp_control)


if __name__ == "__main__":
    main()
