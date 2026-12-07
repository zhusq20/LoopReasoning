"""Compare each generated-KV donor against full cache on matched free answers."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_infra_cost import paired_bounds

ROOT = Path(__file__).resolve().parent / "results/kv_rounds"
SETTINGS = {
    ("Ouro-1.4B", 4): "ouro-1.4b",
    ("Ouro-2.6B", 4): ".",
    ("Parcae-770M", 8): "parcae-770m",
    ("Dory-4B", 2): "dory1.0-4b-bf16",
    ("Inkling fixed", 3): "inkling-2-mini",
    ("Inkling variable", 3): "tml-d24-varloop-research-r3",
    ("Inkling variable", 5): "tml-d24-varloop-research",
    ("Huginn", 32): "huginn-0125",
}


def write(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def plot(rows):
    panels = (
        ("Ouro-1.4B", 4),
        ("Ouro-2.6B", 4),
        ("Dory-4B", 2),
        ("Huginn", 32),
        ("Inkling fixed", 3),
        ("Inkling variable", 3),
        ("Inkling variable", 5),
        ("Parcae-770M", 8),
    )
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8.2, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 4, sharey=True, figsize=(6.8, 3.8))
        for ax, (model, depth) in zip(axes.flat, panels, strict=True):
            series = [r for r in rows if r["model"] == model and r["depth"] == depth]
            ax.axhline(
                series[0]["accuracy_pct"], color="#a85516", linestyle="--", lw=1.4
            )
            x = range(1, depth + 1)
            ax.plot(
                x,
                [r["accuracy_pct"] for r in series[1:]],
                color="#225a80",
                marker="o",
                ms=2.2 if depth > 8 else 3.5,
                lw=1.4,
            )
            ticks = (
                (1, 8, 16, 24, 32)
                if depth == 32
                else (1, 3, 5, 8)
                if depth == 8
                else list(x)
            )
            ax.set(
                xticks=ticks,
                xlabel=f"Donor pass\n{model} ({depth})",
                ylim=(-4, 104),
                yticks=(0, 25, 50, 75, 100),
            )
            ax.tick_params(axis="both", pad=2.5, length=3)
            ax.grid(axis="y", alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)
        fig.supylabel("GSM8K accuracy (%)", x=0.008, fontsize=9)
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    color="#225a80",
                    marker="o",
                    ms=3.5,
                    label="Share generated KV from the indicated pass",
                ),
                Line2D([], [], color="#a85516", ls="--", label="Keep per-pass KV"),
            ],
            loc="upper center",
            ncols=2,
            frameon=False,
            fontsize=8.2,
        )
        fig.subplots_adjust(
            left=0.09, right=0.985, top=0.90, bottom=0.14, wspace=0.15, hspace=0.65
        )
        for ext in ("pdf", "png"):
            fig.savefig(ROOT / f"donor_accuracy.{ext}", dpi=220)
        plt.close(fig)


def main():
    ids = json.loads((ROOT / "protocol.json").read_text())["ids"]
    select, confirm = set(ids[:64]), set(ids[64:])
    assert len(select) == len(confirm) == 64 and select.isdisjoint(confirm)
    per_source = []
    holdout = []
    for (model, depth), folder in SETTINGS.items():
        path = ROOT / folder
        if model == "Huginn":
            answers = {}
            first_tokens = None
            for s in range(depth + 1):
                raw = json.loads((path / f"source-{s:02}.json").read_text())
                assert (raw["source"], raw["depth"], raw["cap"]) == (s, 32, 256)
                assert [x["item"] for x in raw["finished"]] == ids
                first = [x["tokens"][0] for x in raw["finished"]]
                if first_tokens is None:
                    first_tokens = first
                assert first == first_tokens and len(raw["check"]) == 8
                assert sum(r["match"] for r in raw["check"]) >= 6
                answers[s] = {x["item"]: x["correct"] for x in raw["finished"]}
        else:
            with (path / "item_scores.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == (depth + 1) * len(ids)
            answers = {
                s: {
                    int(x["id"]): bool(int(x["correct"]))
                    for x in rows
                    if int(x["source"]) == s
                }
                for s in range(depth + 1)
            }
        assert all(set(row) == select | confirm for row in answers.values())
        correct = {s: {i for i in ids if answers[s][i]} for s in answers}
        full = correct[0]
        for source in range(depth + 1):
            shared = correct[source]
            fix, harm = len(shared - full), len(full - shared)
            lo, hi = paired_bounds(fix, harm, len(ids)) if source else (0.0, 0.0)
            per_source.append(
                dict(
                    model=model,
                    depth=depth,
                    donor=source or "full",
                    questions=len(ids),
                    correct=len(shared),
                    accuracy_pct=100 * len(shared) / len(ids),
                    delta_vs_full_pp=100 * (fix - harm) / len(ids),
                    wrong_to_right=fix,
                    right_to_wrong=harm,
                    lo95_pp=lo,
                    hi95_pp=hi,
                )
            )
        # Break selection-half ties by taking the earliest pass. All three
        # held-out counts below score exactly the same 64 questions.
        chosen = max(range(1, depth + 1), key=lambda s: len(select & correct[s]))
        winners = [
            s
            for s in range(1, depth + 1)
            if len(correct[s]) == max(len(correct[j]) for j in range(1, depth + 1))
        ]
        holdout.append(
            dict(
                model=model,
                depth=depth,
                full_correct_128=len(full),
                highest_observed_donors=",".join(map(str, winners)),
                highest_correct_128=len(correct[winners[0]]),
                last_correct_128=len(correct[depth]),
                first64_selected_donor=chosen,
                selected_correct_first64=len(select & correct[chosen]),
                selected_correct_last64=len(confirm & correct[chosen]),
                last_donor_correct_last64=len(confirm & correct[depth]),
                full_correct_last64=len(confirm & full),
            )
        )
    write("donor_accuracy.csv", per_source)
    write("donor_selection.csv", holdout)
    plot(per_source)


if __name__ == "__main__":
    main()
