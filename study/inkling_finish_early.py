"""Interrupt the same one-pass draft at identifiable points and request the number."""

import csv
import json
from decimal import Decimal, InvalidOperation

import torch
from inkling_reasoning_length import (
    MODEL,
    OUT,
    load_model,
    parse_reply,
    render_question,
)
from transformers import AutoTokenizer

# Exact text ending an intermediate calculation and the first statement of the
# requested result, read from each saved one-pass draft.
CUTS = {
    997: ("500+1500+200=2200", "three times = 6600"),
    638: ("5.20/4 = 1.30", "Sum = 12.00"),
    395: ("2 boxes *15 =30", "Cards now =50 -12 =38"),
    1275: ("75 each = 150", "0.01*1600 = 16"),
    98: ("Potential equation: x + 20 + 5 = 30", "Then x = 5"),
    509: ("12/4=3", "Total Sophia = 4"),
    651: ("So green sales = 800", "1200+900=2100"),
    273: ("900/10 = 90", "630/2 = 315"),
    1216: ("40 entered => total 60", "200 - 180 = 20"),
    407: ("steps = 5,000", "Jog steps = 8,000 - 6,000 = 2,000"),
    889: ("4*10=40", "Difference=15"),
    1299: ("7.50 = $15.00", "Left = 40 - 27 = $13.00"),
}


def correct(text, gold):
    try:
        return Decimal(text.strip().replace(",", "").removeprefix("$")) == Decimal(
            gold.replace(",", "")
        )
    except InvalidOperation:
        return False


@torch.inference_mode()
def finish_capped(model, tk, eos):
    extra = []
    for depth in (1, 3, 5):
        rows = json.loads((OUT / f"passes_{depth}.json").read_text())["rows"]
        model.model.language_model.config.loop_num_passes = depth
        for row in rows:
            if row["ended"]:
                continue
            prompt = tk.encode(
                render_question(tk, row["question"]), add_special_tokens=False
            )
            start = torch.tensor([prompt + row["reply_ids"]], device="cuda")
            tokens = model.generate(start, do_sample=False, max_new_tokens=640)
            new = tokens[0, start.shape[1] :].tolist()
            ids = row["reply_ids"] + new
            extra.append(
                dict(
                    passes=depth,
                    gsm8k_index=row["gsm8k_index"],
                    extra_ids=new,
                    ended=eos in new,
                    **parse_reply(ids, tk),
                )
            )
    (OUT / "continued.json").write_text(json.dumps(extra, indent=2) + "\n")


@torch.inference_mode()
def main():
    tk = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = load_model()
    eos = tk.convert_tokens_to_ids("<|content_model_end_sampling|>")
    end = tk.convert_tokens_to_ids("<|end_message|>")
    finish_capped(model, tk, eos)
    records = json.loads((OUT / "passes_1.json").read_text())["rows"]
    prompts, cases = [], []
    for row in records:
        qid, draft = row["gsm8k_index"], row["reasoning"]
        intermediate, result = CUTS[qid]
        assert draft.index(intermediate) < draft.index(result)
        for stage, fragment in (
            ("before_draft", ""),
            ("intermediate", intermediate),
            ("result", result),
        ):
            cut = draft.index(fragment) + len(fragment) if fragment else 0
            prefix = draft[:cut]
            prompts.append(
                render_question(tk, row["question"])
                + "<|message_model|><|content_thinking|>"
                + prefix
                + "<|end_message|><|message_model|><|content_text|>ANSWER: "
            )
            cases.append(
                {
                    "gsm8k_index": qid,
                    "stage": stage,
                    "gold": row["gold"],
                    "draft_prefix": prefix,
                }
            )
    batch = tk(prompts, add_special_tokens=False, return_tensors="pt", padding=True).to(
        "cuda"
    )
    rows = []
    for depth in (1, 3, 5):
        model.model.language_model.config.loop_num_passes = depth
        tokens = model.generate(
            **batch, do_sample=False, max_new_tokens=16, eos_token_id=[end, eos]
        )
        for case, ids in zip(
            cases, tokens[:, batch.input_ids.shape[1] :].tolist(), strict=True
        ):
            stop = next((i for i, t in enumerate(ids) if t in (end, eos)), len(ids))
            answer = tk.decode(ids[:stop]).strip()
            rows.append(
                dict(
                    **case,
                    passes=depth,
                    answer=answer,
                    ended=stop < len(ids),
                    correct=correct(answer, case["gold"]),
                )
            )
    with (OUT / "finish_early.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
