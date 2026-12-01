"""Show paired first-to-final effects for each checkpoint on the same questions."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from kv_rounds import DEPTH, NAMES, OUT, output_dir
from matplotlib import font_manager
from score_kv_rounds import paired, table


def main():
    names = [
        "ouro-1.4b",
        "ouro-2.6b",
        "parcae-770m",
        "dory1.0-4b-bf16",
        "inkling-2-mini",
        "tml-d24-varloop-research-r3",
        "tml-d24-varloop-research",
    ]
    labels = [f"{NAMES[n]}（1→{DEPTH[n]} 轮）" for n in names]
    first_final, rows = [], []
    original = json.loads((OUT / "protocol.json").read_text())
    for name in names:
        folder = output_dir(name)
        protocol = json.loads((folder / "protocol.json").read_text())
        for field in (
            "ids",
            "data_sha256",
            "examples",
            "template",
            "stops",
            "max_generated_tokens",
            "scoring",
        ):
            assert protocol[field] == original[field], (name, field)
        summary = json.loads((folder / "summary.json").read_text())
        first_final.append(
            next(
                c
                for c in summary["contrasts"]
                if (c["earlier"], c["later"]) == (1, DEPTH[name])
            )
        )
        for r in summary["rows"]:
            rows.append(
                {
                    "model": NAMES[name],
                    "rounds_per_position": DEPTH[name],
                    "history_source": r["source"] or "full",
                    "questions": r["n"],
                    "correct": r["correct"],
                    "missing_answer": r["missing_answer"],
                    "reached_limit": r["cap"],
                    "wrong_to_right_vs_full": r["fixes_vs_full"],
                    "right_to_wrong_vs_full": r["breaks_vs_full"],
                    "common_prefix_positions": r["common_positions"],
                    "agreement_with_full": r["agreement"]["mean"],
                }
            )
    table(OUT, "cross_model.csv", rows)
    # Fixed and variable checkpoints both run exactly three rounds on the same questions.
    deltas = []
    ids = original["ids"]
    for name in ("inkling-2-mini", "tml-d24-varloop-research-r3"):
        with (output_dir(name) / "item_scores.csv").open() as f:
            correct = {
                (int(r["id"]), int(r["source"])): int(r["correct"])
                for r in csv.DictReader(f)
            }
        deltas.append(np.array([correct[i, 3] - correct[i, 1] for i in ids]))
    n = len(ids)
    weights = np.random.default_rng(406).multinomial(n, np.full(n, 1 / n), 20000)
    comparison = {
        "questions": n,
        "rounds_per_position": 3,
        "effect": "change in accuracy from sharing round 1 to round 3",
        "fixed_minus_variable": paired(deltas[0] - deltas[1], weights),
    }
    (OUT / "inkling_matched.json").write_text(json.dumps(comparison, indent=2) + "\n")

    font = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    font_manager.fontManager.addfont(font.get_file())
    plt.rcParams.update(
        {
            "font.family": font.get_name(),
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        1, 2, sharey=True, figsize=(10.4, 4.9), layout="constrained"
    )
    for axis, key, title in zip(
        axes,
        ["accuracy_delta", "fixed_text_agreement_delta"],
        ["各自写完整解法，终答正确率的变化", "读相同解法，与完整缓存选词一致率的变化"],
    ):
        axis.axvline(0, color="#7b8187", linestyle="--", linewidth=1)
        for i, c in enumerate(first_final):
            mean, lo, hi = (c[key][k] * 100 for k in ("mean", "low", "high"))
            axis.errorbar(
                mean,
                i,
                xerr=[[mean - lo], [hi - mean]],
                fmt="o",
                capsize=4,
                color="#16667a",
                lw=1.6,
            )
            axis.annotate(
                f"{mean:+.1f}",
                (mean, i),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        axis.set_yticks(range(len(names)), labels)
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("共享末轮减共享首轮（百分点）")
        axis.set_ylim(len(names) - 0.5, -0.65)
        axis.grid(axis="x", alpha=0.16)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "改变后文读取的 KV 来源 · GSM8K 同一批 128 题 · 按题配对 95% 区间", fontsize=13
    )
    for fmt in ("pdf", "png"):
        fig.savefig(OUT / f"cross_model.{fmt}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
