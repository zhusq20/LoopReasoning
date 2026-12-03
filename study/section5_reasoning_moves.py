"""Replay fixed Inkling drafts and compare sentence openings by their reasoning function."""

import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

DATA = Path(__file__).resolve().parent / "results"
DRAFTS = DATA / "inkling_draft_dynamics"
OUT = DRAFTS / "reasoning_moves"
MOVES = {
    "compose": "沿用中间结果",
    "recheck": "同一路线复核",
    "alternative": "提出备选解释",
    "resolve": "决定采用哪条解释",
}


def replay_drafts(checkpoint, folder):
    import torch
    from transformers import AutoTokenizer
    import inkling_reasoning_length
    from inkling_draft_dynamics import replay, source_rows

    inkling_reasoning_length.MODEL = checkpoint
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = inkling_reasoning_length.load_model()
    folder.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for i, row in enumerate(source_rows()):
            arrays = replay(
                model, tokenizer, row, [[tokenizer.eos_token_id]], validate=i == 0
            )
            np.savez_compressed(
                folder / f"trace_{row['passes']}_{row['gsm8k_index']}.npz",
                **{
                    k: v
                    for k, v in arrays.items()
                    if k not in ("word_p", "cross_top_p")
                },
            )


def score(folder, checkpoint):
    import pandas as pd

    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    labels = pd.read_csv(OUT / "annotations.csv")
    spans = pd.read_csv(DRAFTS / "sentence_labels.csv")
    previous = pd.read_csv(DRAFTS / "features_by_draft.csv")
    audit, measured = [], []
    for depth in (1, 3, 5):
        rows = json.loads(
            (DATA / "inkling_reasoning_length" / f"passes_{depth}.json").read_text()
        )["rows"]
        for r in rows:
            q = r["gsm8k_index"]
            ids = r["reasoning_ids"]
            pieces = [tokenizer.decode([i], skip_special_tokens=False) for i in ids]
            assert "".join(pieces) == r["reasoning"]
            with np.load(folder / f"trace_{depth}_{q}.npz") as z:
                np.testing.assert_array_equal(z["target"][:-1], ids)
                assert z["target"][-1] == tokenizer.token_to_id("<|end_message|>")
                old = previous[(previous.qid == q) & (previous.source == depth)]
                diffs = [
                    abs(float(z[f"tv_{v.a}{v.b}"][:-1].mean()) - v.tv)
                    for v in old.itertuples()
                ]
                audit.append(
                    dict(
                        qid=q,
                        source_depth=depth,
                        n=len(ids),
                        agreed=int((z["top"][:-1, depth - 1] == ids).sum()),
                        max_abs_mean_tv_difference=max(diffs),
                    )
                )
                for a in labels[
                    (labels.qid == q) & (labels.source_depth == depth)
                ].itertuples():
                    ref = spans[
                        (spans.gsm8k_index == q)
                        & (spans.source_depth == depth)
                        & (spans.sentence == a.sentence)
                    ].iloc[0]
                    assert (a.start, a.end, a.text) == (
                        ref.start,
                        ref.end,
                        ref.text.strip(),
                    )
                    assert "".join(pieces[a.start : a.end]).strip() == a.text
                    ix = np.array(
                        [i for i in range(a.start, a.end) if pieces[i].strip()]
                    )
                    for where, pick in (("opening", ix[:1]), ("interior", ix[1:])):
                        if not len(pick):
                            continue
                        for low, high in ((1, 3), (3, 5)):
                            measured.append(
                                dict(
                                    qid=q,
                                    source_depth=depth,
                                    sentence=a.sentence,
                                    move=a.move,
                                    where=where,
                                    positions=len(pick),
                                    first_position=int(pick[0]),
                                    low=low,
                                    high=high,
                                    tv=float(z[f"tv_{low}{high}"][pick].mean()),
                                    relative_state_step=float(
                                        z[f"core_{low}{high}"][pick].mean()
                                    ),
                                    flip=float(
                                        (
                                            z["top"][pick, low - 1]
                                            != z["top"][pick, high - 1]
                                        ).mean()
                                    ),
                                )
                            )
    assert len(labels) == len(
        {(r["qid"], r["source_depth"], r["sentence"]) for r in measured}
    )
    pd.DataFrame(audit).to_csv(OUT / "replay_check.csv", index=False)
    m = pd.DataFrame(measured)
    m.to_csv(OUT / "measurements.csv", index=False)
    key = ["move", "where", "low", "high"]
    fields = ["tv", "relative_state_step", "flip"]
    by_draft = m.groupby(key + ["qid", "source_depth"])[fields].mean()
    by_question = by_draft.groupby(key + ["qid"]).mean()
    avg = (
        by_question.groupby(key)
        .mean()
        .join(
            m.groupby(key).agg(
                sentences=("sentence", "size"),
                positions=("positions", "sum"),
                questions=("qid", "nunique"),
            )
        )
    )
    # Compare like with like when only a few drafts contain an alternative.
    paired = by_draft["tv"].xs("opening", level="where").unstack("move")
    paired.dropna(subset=["compose", "alternative"])[["compose", "alternative"]].to_csv(
        OUT / "paired_openings.csv"
    )
    avg.to_csv(OUT / "by_move.csv")
    return avg.reset_index()


def draw(avg):
    import matplotlib.pyplot as plt
    from early_late_result_plots import paper_style, export, TEAL, RUST, MUTED, rule

    with paper_style():
        fig = plt.figure(figsize=(10.5, 5.2))
        fig.text(
            0.055,
            0.92,
            "开始新一步时，多两轮会改变多少选词概率？",
            fontsize=21,
            weight="bold",
        )
        fig.text(
            0.055,
            0.85,
            "可变版 Inkling  ·  12 道 GSM8K 题，每题 3 份自然草稿，每次重放固定已写文字。",
            color=MUTED,
            fontsize=10,
        )
        rule(fig, 0.805, 0.055, 0.95)
        for col, (where, title) in enumerate(
            (
                ("opening", "开始该动作的第一个文字片段"),
                ("interior", "该句其余有文字的片段"),
            )
        ):
            ax = fig.add_axes([0.225 + col * 0.39, 0.23, 0.305, 0.45])
            ax.set_title(title, fontsize=12, loc="left", pad=14)
            for j, (move, name) in enumerate(MOVES.items()):
                v = avg[(avg["move"] == move) & (avg["where"] == where)].sort_values(
                    "low"
                )
                early, late = v.tv.to_numpy() * 100
                ax.plot([early, late], [j - 0.12, j + 0.13], color="#b9c8c7", lw=2)
                for value, offset, color in [(early, -0.12, TEAL), (late, 0.13, RUST)]:
                    ax.scatter(value, j + offset, s=45, color=color, zorder=3)
                    ax.text(
                        value + 0.9,
                        j + offset,
                        f"{value:.1f}",
                        va="center",
                        fontsize=9,
                        color=color,
                    )
            ax.set_yticks(range(4), list(MOVES.values()) if col == 0 else [])
            xmax = 100 * avg.tv.max()
            ax.set(
                xlim=(0, 5 * np.ceil((xmax + 4) / 5)),
                ylim=(3.55, -0.55),
                xlabel="重新分配的概率质量（%）",
            )
            ax.grid(axis="x", color="#e2e9e7")
        fig.text(0.055, 0.114, "●  第 1→3 轮", color=TEAL, fontsize=10)
        fig.text(0.205, 0.114, "●  第 3→5 轮", color=RUST, fontsize=10)
        counts = avg[(avg["where"] == "opening") & (avg.low == 1)].set_index("move")
        legend = "、".join(
            f"{int(counts.loc[k, 'sentences'])} 句 / {int(counts.loc[k, 'questions'])} 题"
            for k in MOVES
        )
        fig.text(
            0.055,
            0.047,
            "各行从上到下分别覆盖 "
            + legend
            + "。句内、草稿内、同题内依次平均，再对题等权。",
            fontsize=9,
            color=MUTED,
        )
        export(fig, OUT, "reasoning_moves")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("traces", type=Path)
    p.add_argument(
        "--replay",
        action="store_true",
        help="Regenerate per-position traces in the supplied directory.",
    )
    args = p.parse_args()
    if args.replay:
        replay_drafts(args.checkpoint, args.traces)
    else:
        draw(score(args.traces, args.checkpoint))
