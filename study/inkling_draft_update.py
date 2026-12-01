"""Change the size of an early or late loop update along its native direction."""

import argparse
import json
from contextlib import ExitStack

import numpy as np
import torch
from inkling_draft_dynamics import (
    DEST,
    displacement,
    greedy_suffix,
    prefix_ids,
    save_json,
    source_rows,
)
from inkling_reasoning_length import MODEL, load_model, parse_reply, render_question
from transformers import AutoTokenizer


class CodaUpdate(ExitStack):
    """Change the two mutable core block outputs immediately before the post-loop layers."""

    def __init__(self, model, arm):
        super().__init__()
        self.tm = model.model.language_model
        self.arm = arm
        self.banks = []
        self.scale = None

    def __enter__(self):
        super().__enter__()
        self.enter_context(
            self.tm.message_input.register_forward_pre_hook(self.remember)
        )
        first_post = self.tm.layers[self.tm.config.loop_layer_index_end]
        self.enter_context(first_post.register_forward_pre_hook(self.replace))
        return self

    def remember(self, module, args):
        blocks, tail, layer = args
        if layer == 0:
            self.banks.append(torch.stack((blocks[..., -1, :], tail), dim=-2))

    def replace(self, module, args):
        tail, blocks = args[:2]
        assert len(self.banks) == 4 and self.tm.config.loop_num_passes == 5
        first, third = self.banks[0], self.banks[2]
        self.banks.clear()
        if self.arm == "one":
            used = first
        elif self.arm == "three":
            used = third
        elif self.arm in ("short_early", "long_late"):
            a, b = first.flatten(-2).float(), third.flatten(-2).float()
            c = torch.cat((blocks[..., -1, :], tail), dim=-1).float()
            early, late = displacement(a, b), displacement(b, c)
            if self.arm == "short_early":
                self.scale = (late / early.clamp_min(1e-12)).clamp(max=1)
                start, direction = a, b - a
            else:
                self.scale = (early / late.clamp_min(1e-12)).clamp(min=1)
                start, direction = b, c - b
            used = (
                (start + self.scale.unsqueeze(-1) * direction)
                .reshape_as(first)
                .to(first.dtype)
            )
        else:
            raise ValueError(self.arm)
        # The enclosing native loop also appends 'tail' to its history after this
        # layer. Both references must see the edit. The read-only prelude is untouched.
        blocks[..., -1, :].copy_(used[..., 0, :])
        tail.copy_(used[..., 1, :])


@torch.inference_mode()
def check_endpoints(model, tk, row):
    prompt = prefix_ids(tk, row) + row["reasoning_ids"][: row["result_cut"]]
    ids = torch.tensor([prompt], device="cuda")
    one_more = torch.tensor([[row["reasoning_ids"][row["result_cut"]]]], device="cuda")
    cfg = model.model.language_model.config

    def two_forwards():
        prefill = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        step = model(
            input_ids=one_more, cache=prefill.cache, use_cache=True, logits_to_keep=1
        )
        return [prefill.logits, step.logits]

    diffs = {}
    for depth, arm in ((1, "one"), (3, "three")):
        cfg.loop_num_passes = depth
        reference = two_forwards()
        cfg.loop_num_passes = 5
        with CodaUpdate(model, arm):
            edited = two_forwards()
        diffs[arm] = [
            float((x - y).abs().max()) for x, y in zip(reference, edited, strict=True)
        ]
        for actual, expected in zip(edited, reference, strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    return diffs


def draft_probabilities(model, ids, n):
    # Predict each of the n actual reasoning tokens, excluding the stop.
    return (
        model(input_ids=ids, use_cache=False, logits_to_keep=n + 1)
        .logits[0, :-1]
        .float()
        .softmax(-1)
    )


def mean_tv(a, b):
    return float((a - b).abs().sum(-1).mean() * 0.5)


@torch.inference_mode()
def size_test(model, tk, rows, arm):
    data = []
    cfg = model.model.language_model.config
    for r in rows:
        ids = torch.tensor([prefix_ids(tk, r) + r["reasoning_ids"]], device="cuda")
        n = len(r["reasoning_ids"])
        cfg.loop_num_passes = 1
        p1 = draft_probabilities(model, ids, n)
        cfg.loop_num_passes = 3
        p3 = draft_probabilities(model, ids, n)
        cfg.loop_num_passes = 5
        p5 = draft_probabilities(model, ids, n)
        with CodaUpdate(model, arm) as edit:
            pm = draft_probabilities(model, ids, n)
            scale = edit.scale[0, -n - 1 : -1]
        stats = {
            "gsm8k_index": r["gsm8k_index"],
            "n": n,
            "tv_13": mean_tv(p1, p3),
            "tv_35": mean_tv(p3, p5),
        }
        if arm == "short_early":
            stats.update(
                mean_early_fraction_kept=float(scale.mean()),
                positions_capped=int((scale < 1).sum()),
                tv_1_short=mean_tv(p1, pm),
                top_change_1_short=float(
                    (pm.argmax(-1) != p1.argmax(-1)).float().mean()
                ),
            )
        else:
            stats.update(
                mean_late_multiplier=float(scale.mean()),
                positions_extended=int((scale > 1).sum()),
                tv_3_long=mean_tv(p3, pm),
                top_change_3_long=float(
                    (pm.argmax(-1) != p3.argmax(-1)).float().mean()
                ),
            )
        data.append(stats)
    file = "update_readout.json" if arm == "short_early" else "long_update_readout.json"
    save_json(DEST / file, data)


@torch.inference_mode()
def lexical_forks(model, tk, rows):
    by_key = {(r["passes"], r["gsm8k_index"]): r for r in rows}
    # Illustrative matched prefixes from the replay. The first three compare two
    # words; the fourth also allows the genuine scratchpad stop marker.
    sites = [(3, 273, 121), (1, 98, 526), (3, 1216, 226), (3, 997, 354)]
    end = tk.convert_tokens_to_ids("<|end_message|>")
    prefixes, jobs, results = [], [], []
    for source, qid, idx in sites:
        row = by_key[source, qid]
        with np.load(DEST / f"trace_{source}_{qid}.npz") as f:
            t1, t3 = f["top"][idx, [0, 2]].tolist()
            assert t1 != t3
            selected_p = f["cross_top_p"][idx].copy()
        common = prefix_ids(tk, row) + row["reasoning_ids"][:idx]
        for depth, choice in ((1, t1), (3, t3)):
            record = {
                "source": source,
                "gsm8k_index": qid,
                "position": idx,
                "choice_depth": depth,
                "choice_id": choice,
                "choice": tk.decode([choice]),
                "p_each_pass": selected_p[:, depth - 1].tolist(),
            }
            results.append(record)
            if choice == end:
                record.update(text="", length=0, stop=end)
            else:
                prefixes.append(common + [choice])
                jobs.append(record)
    for job, reply in zip(jobs, greedy_suffix(model, tk, prefixes, 3), strict=True):
        job.update(
            text=tk.decode([job["choice_id"]] + reply["ids"]),
            length=1 + reply["length"],
            stop=reply["stop"],
        )
    save_json(DEST / "word_forks.json", results)


@torch.inference_mode()
def generate_update(model, tk, rows, arm):
    tag = "short" if arm == "short_early" else "long"
    native = {
        r["gsm8k_index"]: r for r in json.loads((DEST / "continue_1.json").read_text())
    }
    prefixes = [
        prefix_ids(tk, r) + r["reasoning_ids"][: native[r["gsm8k_index"]]["cut"]]
        for r in rows
    ]
    with CodaUpdate(model, arm):
        replies = greedy_suffix(model, tk, prefixes, 5)
    save_json(
        DEST / f"continue_{tag}_update.json",
        [
            dict(
                gsm8k_index=r["gsm8k_index"],
                cut=native[r["gsm8k_index"]]["cut"],
                **reply,
            )
            for r, reply in zip(rows, replies, strict=True)
        ],
    )
    prompts = [render_question(tk, r["question"]) for r in rows]
    batch = tk(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(
        "cuda"
    )
    eos = tk.convert_tokens_to_ids("<|content_model_end_sampling|>")
    with CodaUpdate(model, arm):
        tokens = model.generate(
            **batch, do_sample=False, use_cache=True, max_new_tokens=1536
        )
    records = []
    for r, ids in zip(
        rows, tokens[:, batch.input_ids.shape[1] :].tolist(), strict=True
    ):
        ended = eos in ids
        if ended:
            ids = ids[: ids.index(eos) + 1]
        records.append(
            dict(
                gsm8k_index=r["gsm8k_index"],
                gold=r["gold"],
                reply_ids=ids,
                ended=ended,
                **parse_reply(ids, tk),
            )
        )
    save_json(DEST / f"natural_{tag}_update.json", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=("short_early", "long_late"), default="short_early"
    )
    arm = parser.parse_args().arm
    rows = source_rows()
    shallow = [r for r in rows if r["passes"] == 1]
    tk = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = load_model()
    check_path = (
        "update_validation.json"
        if arm == "short_early"
        else "long_update_validation.json"
    )
    save_json(DEST / check_path, check_endpoints(model, tk, shallow[0]))
    print("native endpoints verified", flush=True)
    size_test(model, tk, shallow, arm)
    if arm == "short_early":
        lexical_forks(model, tk, rows)
        print("word forks complete", flush=True)
    generate_update(model, tk, shallow, arm)
    print("update generations complete", arm, flush=True)


if __name__ == "__main__":
    main()
