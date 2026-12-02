"""Score the two matched schedules separately for each seed and question set."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from score_inkling_schedule import load, metrics, write

SCHEDULE = Path(__file__).resolve().parent / "results/inkling_schedule"
OLD = SCHEDULE / "tml-d24-varloop-research"
OUT = SCHEDULE / "variable_longer"
SEEDS = (117,)


def question_metrics(trajectories, order):
    assert len(order) == 32 and set(trajectories) == set(order)
    values = [metrics(trajectories[q]) for q in order]
    curve = np.median([np.asarray(trajectories[q], float)[:, 1] for q in order], axis=0)
    return values, 100 * curve


def stats(values):
    return {
        "questions_closest_3": sum(v["closest3"] for v in values),
        "single_step_pct": 100 * np.median([v["step_over_state"] for v in values]),
        "three_step_return_pct_of_path": 100 * np.median([v["net_over_path"] for v in values]),
    }


def panel_scores(panel, end, summary, effects, curve_rows):
    def get(label):
        if panel == "original" and (label == "baseline" or label.endswith("_96")):
            stem = label.removesuffix("_96")
            return load(OLD / f"trajectory_{stem}.json")["questions"]
        return {p.stem: load(p) for p in (OUT/panel/label).glob("*.json")}

    base = get("baseline")
    if panel == "original":
        order = [f"{task}-{i}" for task in ("arc", "gsm") for i in range(16)]
    else:
        import json
        order = [json.loads(l)["key"] for l in (OUT/"fresh_test_questions.jsonl").read_text().splitlines()]
    assert len({q for q in order if q.startswith("arc-")}) == 16
    values, original_curve = question_metrics(base, order)
    summary.append(dict(panel=panel, updates=0, schedule="released", seed="", **stats(values)))
    rng = np.random.default_rng(3771)
    draw = np.column_stack([rng.integers(16, size=(5000,16)), 16+rng.integers(16,size=(5000,16))])
    curves = {"released": original_curve}
    steps = sorted({96,192,384,end}) if panel == "original" else [end]
    for step in steps:
        by_arm = {"three": [], "mixed": []}
        for seed in SEEDS:
            scores = {}
            for arm in by_arm:
                m, curve = question_metrics(get(f"{arm}_{seed}_{step}"), order)
                scores[arm] = np.array([d["closest3"] for d in m])
                by_arm[arm].append(curve)
                summary.append(dict(panel=panel, updates=step, schedule=arm, seed=seed, **stats(m)))
            gap = scores["three"] - scores["mixed"]
            lo, hi = np.quantile(100 * gap[draw].mean(axis=1), [.025, .975])
            effects.append(dict(panel=panel, updates=step, seed=seed, fixed_minus_mixed_questions=int(gap.sum()),
                                difference_percentage_points=100*gap.mean(), paired_low=lo, paired_high=hi))
        for arm, c in by_arm.items():
            avg = np.mean(c, axis=0)
            for i,v in enumerate(avg,1):
                curve_rows.append(dict(panel=panel, updates=step, schedule=arm, loop_pass=i, relative_distance_pct=v))
            if step == end:
                curves[arm] = avg
    for i,v in enumerate(original_curve,1):
        curve_rows.append(dict(panel=panel, updates=0, schedule="released", loop_pass=i, relative_distance_pct=v))
    fig, ax = plt.subplots(figsize=(8.7,3.5), layout="constrained")
    for (label,v),color,ls,mark,offset,title in zip(curves.items(), ("#555555","#006993","#ba521b"),
            ("--","-","-."),("o","^","s"),(0,2,4),("Released model","3-pass training","1–5-pass training"),strict=True):
        ax.plot(range(1,65),v,color=color,linestyle=ls,marker=mark,markevery=(offset,5),markersize=4,label=title)
    ax.set(xlim=(.7,64.3),xlabel="Loop pass",ylabel="Distance to pass 64 (%)",xticks=[1,8,16,24,32,40,48,56,64])
    ax.xaxis.label.set_size(14); ax.yaxis.label.set_size(14); ax.tick_params(labelsize=12)
    ax.legend(frameon=False,ncol=3,fontsize=11)
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"{panel}_{end}.{ext}",dpi=200)
    plt.close(fig)


def score(end):
    prediction = []
    for seed in SEEDS:
        for step in sorted({192,384,end}):
            a,b = [load(OUT/f"{arm}_{seed}_{step}.json") for arm in ("three","mixed")]
            for key in ("token_sha256","train_windows","test_windows","trainable_parameters","revision","step_size"):
                assert a[key] == b[key], key
            for row in (a,b):
                trace = row["previous_trace"] + row["extension_trace"]
                assert len(trace) == step and sum(r[0] for r in trace) == 3*step
                assert len(row["train_windows"]) == 2*step
                assert len(set(i for i,_ in row["train_windows"])) == 2*step
                assert np.isfinite(trace).all()
                if row["schedule"] == "three":
                    assert all(r[0] == 3 for r in trace)
                loss = {k: float(np.mean(v)) for k,v in row["heldout_loss"].items()}
                prediction.append(dict(updates=step,seed=seed,schedule=row["schedule"],
                                       **{f"loss_pass_{k}":v for k,v in loss.items()}))
    for arm in ("three","mixed"):
        for seed in SEEDS:
            calibration=OUT/f"starting_predictions_{arm}_{seed}_96.json"
            l=load(calibration if calibration.exists() else OLD/f"{arm}_{seed}.json")["heldout_loss"]
            prediction.append(dict(updates=96,seed=seed,schedule=arm,**{f"loss_pass_{k}":float(np.mean(v)) for k,v in l.items()}))
    calibration=OUT/"starting_predictions_released_0.json"
    l=load(calibration)["heldout_loss"] if calibration.exists() else load(OLD/"baseline_three.json")["pretrained_heldout_loss"]
    prediction.append(dict(updates=0,seed="",schedule="released",**{f"loss_pass_{k}":float(np.mean(v)) for k,v in l.items()}))
    summary,effects,curves = [],[],[]
    for panel in ("original","fresh"):
        panel_scores(panel,end,summary,effects,curves)
    fresh = [r for r in summary if r["panel"] == "fresh"]
    baseline = next(r["questions_closest_3"] for r in fresh if r["schedule"] == "released")
    primary = []
    for seed in SEEDS:
        counts = {r["schedule"]:r["questions_closest_3"] for r in fresh if r["seed"] == seed}
        fixed, mixed = counts["three"], counts["mixed"]
        primary.append(dict(seed=seed, n_questions=32, released=baseline, fixed_3=fixed, mixed_1_to_5=mixed,
                            meets_count_threshold=int(fixed >= 16 and fixed - max(baseline, mixed) >= 8)))
    for name,rows in (("primary",primary),("returns",summary),("paired",effects),("curves",curves),("predictions",prediction)):
        write(OUT/f"{name}_{end}.csv", rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--end",type=int,choices=(384,1536),default=384)
    score(p.parse_args().end)
