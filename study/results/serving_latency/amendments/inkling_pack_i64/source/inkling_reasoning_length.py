"""Compare complete Inkling reasoning messages on the same GSM8K questions."""

import json
import random
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoTokenizer

STUDY = Path(__file__).resolve().parent
MODEL = STUDY.parent.parent / "models/tml-d24-varloop-research"
OUT = STUDY / "results/inkling_reasoning_length"
SEED = 1129
LIMIT = 640
INSTRUCTION = "\nGive the final answer on its own last line as ANSWER: <number>."


def parse_reply(ids, tokenizer):
    """Read reasoning and final text by native channel delimiters."""
    channel = None
    thinking, answer = [], []
    special = {
        tokenizer.convert_tokens_to_ids(s): s
        for s in (
            "<|content_thinking|>",
            "<|content_text|>",
            "<|message_model|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
        )
    }
    for token in ids:
        if token in special:
            marker = special[token]
            if marker == "<|content_model_end_sampling|>":
                break
            channel = {
                "<|content_thinking|>": thinking,
                "<|content_text|>": answer,
            }.get(marker)
        elif channel is not None:
            channel.append(token)
    return {
        "reasoning": tokenizer.decode(thinking),
        "reasoning_ids": thinking,
        "reasoning_tokens": len(thinking),
        "final": tokenizer.decode(answer),
    }


def render_question(tk, question):
    return tk.apply_chat_template(
        [{"role": "user", "content": question + INSTRUCTION}],
        tokenize=False,
        reasoning_effort=0.1,
        add_generation_prompt=True,
    )


def load_model():
    model, info = AutoModelForImageTextToText.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(str(info)[:1000])
    return model.to("cuda").eval()


@torch.inference_mode()
def main():
    dataset = [
        json.loads(s)
        for s in (STUDY / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    indices = random.Random(SEED).sample(range(len(dataset)), 12)
    tk = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    prompts = [render_question(tk, dataset[i]["question"]) for i in indices]
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model()
    eos = model.generation_config.eos_token_id
    assert eos == tk.convert_tokens_to_ids("<|content_model_end_sampling|>")
    batch = tk(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(
        "cuda"
    )
    for depth in (1, 3, 5):
        model.model.language_model.config.loop_num_passes = depth
        print(f"Generating with {depth} passes", flush=True)
        tokens = model.generate(
            **batch, do_sample=False, max_new_tokens=LIMIT, use_cache=True
        )
        replies = tokens[:, batch.input_ids.shape[1] :].tolist()
        rows = []
        for i, ids in zip(indices, replies, strict=True):
            ended = eos in ids
            if ended:
                ids = ids[: ids.index(eos) + 1]
            rows.append(
                dict(
                    gsm8k_index=i,
                    question=dataset[i]["question"],
                    gold=dataset[i]["answer"].split("#### ")[-1],
                    passes=depth,
                    ended=ended,
                    reply_ids=ids,
                    **parse_reply(ids, tk),
                )
            )
        result = {
            "indices": indices,
            "seed": SEED,
            "instruction": INSTRUCTION,
            "effort": 0.1,
            "max_new_tokens": LIMIT,
            "do_sample": False,
            "transformers": transformers.__version__,
            "checkpoint": (MODEL / ".cache/huggingface/download/config.json.metadata")
            .read_text()
            .splitlines()[0],
            "rows": rows,
        }
        path = OUT / f"passes_{depth}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(path)
        print([(r["reasoning_tokens"], r["ended"]) for r in rows], flush=True)


if __name__ == "__main__":
    main()
