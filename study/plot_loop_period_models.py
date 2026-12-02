"""One panel: how far each model's late state is from its state L passes earlier."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results/loop_period_models"
NAMES = [
    ("inkling-2-mini", "Inkling 固定版", "#257de0", "o"),
    ("tml-d24-varloop-research", "Inkling 可变版", "#f47230", "s"),
    ("ouro-1.4b", "Ouro 1.4B", "#00b894", "^"),
    ("ouro-2.6b", "Ouro 2.6B", "#f2a600", "v"),
    ("huginn-0125", "Huginn", "#ee7fac", "D"),
    ("dory1.0-4b-bf16", "Dory 4B", "#008a17", "P"),
    ("parcae-770m", "Parcae 770M", "#6a4ce2", "X"),
]
mpl.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 2, "lines.markersize": 5})
rows = {r["model"]: r for r in csv.DictReader((OUT / "summary.csv").open())}
fig, ax = plt.subplots(figsize=(8.2, 5.0))
for key, label, color, m in NAMES:
    ax.plot(range(1, 9), [float(rows[key][f"lag{L}_over_state"]) for L in range(1, 9)], color=color, marker=m, label=label)
ax.set_yscale("log")
ax.set_xticks(range(1, 9))
ax.set_xlabel("往前看几轮（L）")
ax.set_ylabel("第 34–63 轮：与 L 轮前状态的距离 / 当前状态长度（对数轴）")
ax.set_title("同样 32 道题、同样 64 轮：后期状态离几轮前最近", fontsize=11)
ax.grid(axis="y", color="#e6e6e6", linewidth=0.8, which="major")
ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.tight_layout()
fig.savefig(OUT / "lag_profiles.png", dpi=180, bbox_inches="tight")
