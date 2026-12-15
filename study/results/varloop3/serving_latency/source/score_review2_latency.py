"""Summarize all three complete single-GPU timing replicates."""

from pathlib import Path
import csv
import random
from collections import defaultdict
from statistics import median, mean

OUT = Path(__file__).resolve().parent / "results/review2/latency"
CAPS = ("0", "32", "96", "192", "natural")


def write(path, rows, fields=None):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(dest=OUT):
    groups = defaultdict(dict)
    with (dest / "timings.csv").open() as f:
        records = list(csv.DictReader(f))
    assert len(records) == 5760 and len({r["uuid"] for r in records}) == 1
    for r in records:
        k = int(r["id"]), int(r["depth"]), r["cap"]
        rep = int(r["rep"])
        assert rep not in groups[k] and float(r["seconds"]) > 0
        groups[k][rep] = r
    questions = random.Random(50419).sample(range(1319), 128)
    mismatches, items, summary = [], [], []
    for depth in (1, 3, 5):
        for cap in CAPS:
            sample = []
            for i in questions:
                runs = groups[i, depth, cap]
                assert set(runs) == {1, 2, 3}
                disagree = (
                    len({(r["answer"], r["answer_ended"]) for r in runs.values()}) > 1
                )
                clipped = cap == "natural" and any(
                    r["draft_ended"] != "True" for r in runs.values()
                )
                different = any(r["match"] != "True" for r in runs.values())
                if disagree or different or clipped:
                    mismatches.extend(runs.values())
                sample.append(
                    dict(
                        id=i,
                        depth=depth,
                        cap=cap,
                        seconds=median(float(r["seconds"]) for r in runs.values()),
                        correct=int(runs[1]["correct"] == "True"),
                        archived=int(runs[1]["archived_correct"] == "True"),
                        different=int(different),
                        disagreement=int(disagree),
                        clipped=int(clipped),
                    )
                )
            items.extend(sample)
            summary.append(
                dict(
                    depth=depth,
                    cap=cap,
                    n=len(sample),
                    seconds=mean(r["seconds"] for r in sample),
                    **{
                        field: sum(r[field] for r in sample)
                        for field in (
                            "correct",
                            "archived",
                            "different",
                            "disagreement",
                            "clipped",
                        )
                    },
                )
            )
    write(dest / "items.csv", items)
    write(dest / "exceptions.csv", mismatches, list(records[0]))
    write(dest / "summary.csv", summary)
    rows = []
    for x in summary[5:]:
        choices = [
            r["cap"]
            for r in summary[:5]
            if r["seconds"] <= x["seconds"] and r["correct"] >= x["correct"]
        ]
        rows.append(dict(**x, dominated=bool(choices), one_pass_caps=" ".join(choices)))
    write(dest / "dominance.csv", rows)
    plot(dest, summary)
    return summary


def plot(dest, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
        }
    ):
        fig, ax = plt.subplots(figsize=(3.34, 2.58))
        for d, color, mark, style in [
            (1, "#12669A", "o", "-"),
            (3, "#B44D18", "s", "--"),
            (5, "#24805E", "^", "-."),
        ]:
            group = [r for r in summary if r["depth"] == d]
            ax.plot(
                [r["seconds"] for r in group],
                [100 * r["correct"] / 128 for r in group],
                color=color,
                marker=mark,
                ls=style,
                ms=4,
                lw=1.3,
                mec="white",
                mew=0.4,
                label=f"{d} pass" if d == 1 else f"{d} passes",
            )
        ax.set_xscale("log")
        ax.set_xlabel("Mean end-to-end time (s/question)")
        ax.set_ylabel("Correct answers (%)")
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=3,
            frameon=False,
            borderaxespad=0,
            columnspacing=1.1,
            handlelength=1.7,
            handletextpad=0.4,
        )
        ax.grid(axis="y", color=".9", lw=0.5)
        fig.tight_layout(pad=0.35)
        fig.savefig(dest / "latency.pdf")
        plt.close(fig)
    (dest / "latency.tex").write_text(r"""\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{study/results/review2/latency/latency.pdf}
\caption{GSM8K accuracy against elapsed time per question for variable-depth Inkling. Each line connects draft limits of 0, 32, 96 and 192 tokens and natural termination, in that order. Times include prefill and decoding on one NVIDIA L20X, with a batch size of one. We average the median of three runs for each of 128 questions.}
\label{fig:review2-latency}
\end{figure}
""")
    with (dest / "dominance.csv").open() as f:
        counts = list(csv.DictReader(f))
    dominated = sum(r["dominated"] == "True" for r in counts)
    (dest / "latency.md").write_text(f"""# GSM8K accuracy and single-request latency

Each line connects 0, 32, 96 and 192 draft tokens, followed by natural termination. Draft lengths exclude the question, control tokens, answer and stop token. All 128 questions use greedy BF16 decoding on the same NVIDIA L20X. Elapsed time includes prompt prefill, draft generation, re-prefill for the final answer when a draft is used, and final decoding. The horizontal axis is logarithmic. Each point averages per-question medians over three runs. Accuracy uses the first run.

For {dominated} of the ten multi-pass settings, at least one single-pass setting was as accurate and at least as fast. See dominance.csv for the comparisons and exceptions.csv for discrepancies with archived or repeated outputs. These measurements depend on the implementation and hardware.
""")


if __name__ == "__main__":
    summarize()
