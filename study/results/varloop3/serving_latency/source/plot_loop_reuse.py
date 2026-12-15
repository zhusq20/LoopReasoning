"""Plot two uses of Ouro's recurrent passes from archived GSM8K measurements."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


RESULTS = Path(__file__).resolve().parent / "results"


def main():
    with (RESULTS / "token_positions/by_position.csv").open() as source:
        positions = {r["role"]: r for r in csv.DictReader(source) if r["model"] == "ouro-2.6b"}
    with (RESULTS / "kv_rounds/cross_model.csv").open() as source:
        cache = {r["history_source"]: r for r in csv.DictReader(source) if r["model"] == "Ouro-2.6B"}

    # The overlap of the two next-token distributions equals 1 - total variation.
    roles = ["direct_answer", "final_result_first"]
    acceptance = [100 * (1 - float(positions[k]["mean_tv"])) for k in roles]
    sources = ["1", "2", "3", "4", "full"]
    correct = [int(cache[k]["correct"]) for k in sources]
    questions = int(cache["full"]["questions"])

    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 2.55), layout="constrained")
        left.set_title("A   Predicting the first answer digit", loc="left", fontsize=10)
        bars = left.bar([0, 1], acceptance, width=0.48, color="#38799a")
        left.bar_label(bars, labels=[f"{p:.1f}%" for p in acceptance], padding=3)
        left.set_xticks([0, 1], ["Question only", "With worked solution prefix"])
        left.set_ylabel("Expected one-token acceptance")
        left.set_ylim(0, 110)
        left.set_yticks([0, 50, 100])
        left.yaxis.set_major_formatter(PercentFormatter(100))
        left.set_xlabel(f"Pass 1 draft, pass 4 check (n = {positions[roles[0]]['positions']} each)")

        right.set_title("B   Answering with shared KV", loc="left", fontsize=10)
        bars = right.bar(sources, correct, width=0.65, color=["#46786e"] * 4 + ["#64676f"])
        right.bar_label(bars, padding=3)
        right.set_ylabel(f"Correct answers out of {questions}")
        right.set_ylim(0, questions)
        right.set_yticks([0, questions // 2, questions])
        right.set_xticks(range(len(sources)), ["1", "2", "3", "4", "All"])
        right.set_xlabel("Pass supplying KV for generated text")
        for ax in (left, right):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#dfdfdf", linewidth=0.6)
            ax.set_axisbelow(True)
        for extension in ("pdf", "png"):
            fig.savefig(RESULTS / f"kv_rounds/loop_reuse.{extension}", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
