"""Replay natural Inkling drafts at matched positions and continue after the first result."""

import csv
import json
import re
from contextlib import ExitStack

import numpy as np
import torch
from inkling_reasoning_length import MODEL, OUT, load_model, render_question
from transformers import AutoTokenizer

DEST = OUT.parent / "inkling_draft_dynamics"
DEPTHS = (1, 2, 3, 4, 5)
PAIRS = ((1, 3), (3, 5))
# Alternatives are measured on every prefix, whether or not the draft uses the word.
WORDS = (
    "wait",
    "actually",
    "hmm",
    "but",
    "maybe",
    "check",
    "alternative",
    "alternatively",
    "need",
    "ensure",
    "could",
    "should",
    "so",
    "thus",
    "therefore",
    "then",
    "total",
    "remaining",
    "difference",
    "answer",
    "final",
    "end_message",
)


def source_rows():
    marks = {}
    with (OUT / "first_result.csv").open() as f:
        for mark in csv.DictReader(f):
            marks[int(mark["gsm8k_index"]), int(mark["passes"])] = int(
                mark["through_first_result"]
            )
    rows = []
    for depth in (1, 3, 5):
        for row in json.loads((OUT / f"passes_{depth}.json").read_text())["rows"]:
            row["result_cut"] = marks[row["gsm8k_index"], depth]
            rows.append(row)
    return rows


def sentence_starts(tk, row):
    """Token indices predicting the first word of each sentence or nonempty new line."""
    ids, text = row["reasoning_ids"], row["reasoning"]
    pieces = [tk.decode([i]) for i in ids]
    assert "".join(pieces) == text
    # A period between two digits doesn't match. Keep whitespace with its original ID.
    offsets = np.cumsum([len(p) for p in pieces])
    starts = {0}
    for m in re.finditer(r"""(?:[.?!]["')]*\s+|\n+)\s*(?=\S)""", text):
        starts.add(int(np.searchsorted(offsets, m.end(), side="right")))
    return sorted(starts)


def word_ids(tk, word):
    if word == "end_message":
        return [tk.convert_tokens_to_ids("<|end_message|>")]
    ids = set()
    for spelling in (word, word.capitalize(), word.upper()):
        for space in ("", " "):
            form = space + spelling
            seq = tk.encode(form, add_special_tokens=False)
            if len(seq) == 1 and tk.decode(seq) == form:
                ids.add(seq[0])
    return sorted(ids)


def prefix_ids(tk, row):
    prefix = tk.encode(render_question(tk, row["question"]), add_special_tokens=False)
    heading = [
        tk.convert_tokens_to_ids(s)
        for s in ("<|message_model|>", "<|content_thinking|>")
    ]
    assert row["reply_ids"][:2] == heading
    return prefix + heading


def displacement(a, b):
    return torch.linalg.vector_norm(b - a, dim=-1) / torch.linalg.vector_norm(a, dim=-1)


def numpy(t):
    return t.detach().cpu().numpy()


@torch.inference_mode()
def replay(model, tk, row, lexicon, validate=False):
    draft = row["reasoning_ids"]
    prefix = prefix_ids(tk, row)
    ids = torch.tensor([prefix + draft], device="cuda")
    n = len(draft) + 1
    positions = torch.arange(n, device="cuda")
    next_ids = torch.tensor(
        draft + [tk.convert_tokens_to_ids("<|end_message|>")], device="cuda"
    )
    tm = model.model.language_model
    banks, exits, probs, messages = [], [], [], []

    # At the entrance of the first post-loop layer, the last completed block and
    # the partial block are exactly the two mutable outputs that the next pass reads.
    def capture_bank(module, args):
        tail, blocks = args[:2]
        bank = torch.cat((blocks[0, -n:, -1], tail[0, -n:]), dim=-1)
        banks.append(bank.float())

    def capture_exit(module, args):
        exits.append(args[0][0, -n:].float())

    def capture_message(module, args):
        blocks, tail, layer = args
        if layer == 0:
            assert blocks.shape[-2] == 1
            messages.append(torch.cat((blocks[0, -n:, 0], tail[0, -n:]), dim=-1))

    with ExitStack() as hooks:
        hooks.enter_context(
            tm.layers[tm.config.loop_layer_index_end].register_forward_pre_hook(
                capture_bank
            )
        )
        hooks.enter_context(model.lm_head.register_forward_pre_hook(capture_exit))
        for depth in DEPTHS:
            if validate and depth == 5:
                hooks.enter_context(
                    tm.message_input.register_forward_pre_hook(capture_message)
                )
            tm.config.loop_num_passes = depth
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=n).logits[0]
            probs.append(logits.float().softmax(-1))
    if validate:
        assert len(messages) == 4
        for sent, measured in zip(messages, banks[:4], strict=True):
            torch.testing.assert_close(sent.float(), measured, atol=0, rtol=0)
    assert len(banks) == len(exits) == len(probs) == 5
    top = torch.stack([p.argmax(-1) for p in probs], dim=1)
    arrays = {
        "target": numpy(next_ids),
        "top": numpy(top),
        "actual_p": numpy(torch.stack([p[positions, next_ids] for p in probs], dim=1)),
        # [position, evaluating pass, whose top choice] gives probabilities even of the losing option.
        "cross_top_p": numpy(torch.stack([p.gather(1, top) for p in probs], dim=1)),
        "word_p": numpy(
            torch.stack(
                [
                    torch.stack([p[:, ids].sum(1) for ids in lexicon], dim=1)
                    for p in probs
                ],
                dim=1,
            )
        ),
        "starts": sentence_starts(tk, row),
    }
    for da, db in PAIRS:
        i, j = da - 1, db - 1
        arrays[f"core_{da}{db}"] = numpy(displacement(banks[i], banks[j]))
        arrays[f"cos_{da}{db}"] = numpy(
            torch.nn.functional.cosine_similarity(banks[i], banks[j])
        )
        arrays[f"exit_{da}{db}"] = numpy(displacement(exits[i], exits[j]))
        arrays[f"tv_{da}{db}"] = numpy((probs[i] - probs[j]).abs().sum(-1) * 0.5)
    return arrays


def greedy_suffix(model, tk, prefixes, depth, limit=1024):
    """Use native attention masks and KV cache; end at the natural close of the scratchpad."""
    tm = model.model.language_model
    tm.config.loop_num_passes = depth
    end = tk.convert_tokens_to_ids("<|end_message|>")
    eos = tk.convert_tokens_to_ids("<|content_model_end_sampling|>")
    batch = tk.pad(
        {"input_ids": prefixes},
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    ).to("cuda")
    with torch.inference_mode():
        tokens = model.generate(
            **batch,
            do_sample=False,
            use_cache=True,
            max_new_tokens=limit,
            eos_token_id=[end, eos],
        )
    replies = []
    for ids in tokens[:, batch.input_ids.shape[1] :].tolist():
        stop = next((j for j, token in enumerate(ids) if token in (end, eos)), len(ids))
        replies.append(
            {
                "ids": ids[:stop],
                "text": tk.decode(ids[:stop]),
                "length": stop,
                "stop": ids[stop] if stop < len(ids) else None,
            }
        )
    return replies


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def matched_continuations(model, tk, rows):
    # Take the *same* natural one-pass prefix for every suffix depth; no instruction to stop.
    batch, meta = [], []
    for row in rows:
        if row["passes"] != 1:
            continue
        starts = sentence_starts(tk, row)
        cut = next(s for s in starts if s >= row["result_cut"])
        part = row["reasoning_ids"][:cut]
        batch.append(prefix_ids(tk, row) + part)
        meta.append(
            {"gsm8k_index": row["gsm8k_index"], "cut": cut, "prefix": tk.decode(part)}
        )
    for depth in (1, 3, 5):
        path = DEST / f"continue_{depth}.json"
        if path.exists():
            continue
        replies = greedy_suffix(model, tk, batch, depth)
        save_json(
            path,
            [dict(**m, **r, passes=depth) for m, r in zip(meta, replies, strict=True)],
        )
        print("continuations", depth, [r["length"] for r in replies], flush=True)


def main():
    DEST.mkdir(exist_ok=True)
    tk = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = load_model()
    lexicon = [word_ids(tk, w) for w in WORDS]
    rows = source_rows()
    method_path = DEST / "method.json"
    checked = (
        {tuple(pair) for pair in json.loads(method_path.read_text())["verified_banks"]}
        if method_path.exists()
        else set()
    )
    for row in rows:
        depth, qid = row["passes"], row["gsm8k_index"]
        path = DEST / f"trace_{depth}_{qid}.npz"
        validate = qid == rows[0]["gsm8k_index"]
        if path.exists() and (not validate or (depth, qid) in checked):
            continue
        arrays = replay(model, tk, row, lexicon, validate)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
        tmp.replace(path)
        if validate:
            checked.add((depth, qid))
        print("replayed", depth, qid, flush=True)
    save_json(
        method_path,
        {
            "depths": DEPTHS,
            "pairs": PAIRS,
            "words": WORDS,
            "word_ids": lexicon,
            "verified_banks": sorted(checked),
            "source": str(OUT.relative_to(DEST.parent)),
            "cuda": torch.cuda.get_device_name(),
            "torch": torch.__version__,
        },
    )
    matched_continuations(model, tk, rows)


if __name__ == "__main__":
    main()
