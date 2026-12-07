"""Does the deep three-pass return also recur in actual answer predictions?"""

import argparse
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import torch
from inkling_jacobian import InklingModel
from inkling_schedule_training import OUT, SEEDS, save
from real_loop_paths import encode_row, questions


@torch.no_grad()
def measure_answers(model, tokenizer, name, label="released"):
    validation = {}
    examples = []
    for item, prompt, gold in questions(96)[32:96]:
        ids, letters = encode_row(
            lambda s: tokenizer.encode(s, add_special_tokens=False).ids, prompt
        )
        assert item.startswith("arc") and len(letters) == 4
        examples.append((item, ids, letters, gold))
    results = {}
    for start in range(0, len(examples), 4):
        group = examples[start : start + 4]
        length = max(len(g[1]) for g in group)
        batch = torch.tensor(
            [g[1] + [0] * (length - len(g[1])) for g in group], device="cuda"
        )
        ends = torch.tensor(
            [i * length + len(g[1]) - 1 for i, g in enumerate(group)], device="cuda"
        )
        letters = torch.tensor([g[2] for g in group], device="cuda")
        state = model.prefill(batch)
        hist = deque(maxlen=3)
        rows = [[] for _ in group]
        for k in range(1, 64):
            meta = SimpleNamespace(
                positions=range(batch.numel()),
                graph_variant="first" if k == 1 else "later",
            )
            state, _ = model.recurrent_prepared(state, meta, None)
            if k not in (1, 2, 3, 4, 5) and k < 31:
                continue
            head = model.coda_hidden_prepared(state, meta, None)
            logits = model.lm.logit_softcap(model.lm.lm_head(head[ends]).float())
            if start == 0 and k == 3:
                model.tm.config.loop_num_passes = 3
                ref = (
                    model.lm(input_ids=batch, use_cache=False)
                    .logits.flatten(0, 1)[ends]
                    .float()
                )
                full = model.lm.logit_softcap(
                    model.lm.lm_head(head.view(len(group), length, -1)).float()
                )
                actual = full.flatten(0, 1)[ends]
                torch.testing.assert_close(actual, ref, rtol=0, atol=0)
                validation = {
                    "max_logit_error_all_position_head": float(
                        (actual - ref).abs().max()
                    ),
                    "max_logit_error_last_position_head": float(
                        (logits - ref).abs().max()
                    ),
                }
            probabilities = logits.softmax(-1)
            options = logits.gather(1, letters).softmax(-1).tolist()
            delta = (
                None
                if k < 34
                else torch.stack(
                    [
                        (probabilities - old).abs().sum(-1) / 2
                        for old in (hist[-1], hist[-3])
                    ],
                    dim=-1,
                ).tolist()
            )
            for j, row in enumerate(rows):
                row.append(
                    {
                        "pass": k,
                        "four_option_probabilities": options[j],
                        "tv_lag1_lag3": delta[j] if delta else None,
                    }
                )
            if k >= 31:
                hist.append(probabilities)
        for (item, _, _, gold), row in zip(group, rows, strict=True):
            results[item] = {"gold": gold, "readout": row}
        if len(results) % 16 == 0:
            print(name, label, "answer readouts", len(results), flush=True)
    save(
        OUT / name / f"{label}_answers.json",
        {"validation": validation, "questions": results},
    )


@torch.no_grad()
def trained_answers(cache):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    name = "inkling-2-mini"
    engine = InklingModel(name)
    params = dict(engine.model.tm.named_parameters())
    for seed in SEEDS:
        for schedule in ("three", "mixed"):
            label = f"{schedule}_{seed}"
            if (OUT / name / f"{label}_answers.json").exists():
                continue
            weights = torch.load(
                cache / name / (label + ".pt"), map_location="cpu", weights_only=True
            )
            for k, v in weights.items():
                assert (
                    params[k].dtype == v.dtype == torch.float32
                    and v.shape == params[k].shape
                )
                params[k].copy_(v)
            measure_answers(engine.model, engine.tokenizer, name, label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, default=Path("/tmp/inkling_schedule_weights")
    )
    trained_answers(parser.parse_args().cache)
