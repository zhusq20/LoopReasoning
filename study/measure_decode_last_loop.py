"""Measure the last recurrent update on the exact incremental autoregressive paths."""

import argparse
import hashlib
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from bench_convergence_infra import ROOT
from bench_draft_depth import OUT as DRAFT, read_rows
from convergence_infra_engine import InklingRunner, NativeRunner


@contextmanager
def final_states(runner, depth):
    """Capture the two mutable states. Exclude the immutable prompt injection."""
    states = []
    with ExitStack() as hooks:
        if isinstance(runner, InklingRunner):
            cfg = runner.cfg
            layers = runner.model.model.language_model.layers
            middle = cfg.loop_layer_index_start + cfg.n_layers_per_attn_res_block
            assert middle + cfg.n_layers_per_attn_res_block == cfg.loop_layer_index_end
            assert layers[middle].is_block_boundary
            block = []

            def remember_block(module, args):
                block[:] = [args[0][0, -1]]

            def remember_end(module, args, output):
                states.append(torch.cat((block[0], output[0, -1])))

            hooks.callback(
                layers[middle].register_forward_pre_hook(remember_block).remove
            )
            hooks.callback(
                layers[cfg.loop_layer_index_end - 1]
                .register_forward_hook(remember_end)
                .remove
            )
        else:
            original = runner.model.recurrent_prepared

            def trace(h, meta, cache, **kw):
                out = original(h, meta, cache, **kw)
                if cache.loop >= depth - 2:
                    state = out[0][-1]
                    states.append(state.chunk(2)[0] if runner.boundary else state)
                return out

            hooks.enter_context(patch.object(runner.model, "recurrent_prepared", trace))
        yield states


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("weights", type=Path)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/infra_figures/decode_states"
    )
    args = parser.parse_args()
    model = args.model
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_file(str(args.weights / "tokenizer.json"))
    runner = (InklingRunner if model.startswith(("inkling", "tml-")) else NativeRunner)(
        model, args.weights
    )
    depth = json.loads((DRAFT / "protocol.json").read_text())["target"][model]
    gsm = read_rows(ROOT / "data/gsm8k_test.jsonl")
    template = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    transfer = ROOT / "results/math_draft_transfer"
    math = json.loads((transfer / "protocol.json").read_text())
    math_prompts = {
        v["id"]: math["prompt_prefix"] + v["question_and_answer_cue"]
        for v in math["items"]
    }
    for corpus in ("gsm", "math"):
        paths = (
            [DRAFT / f"single-{model}-test.jsonl"]
            if corpus == "gsm"
            else sorted(transfer.glob(f"single-{model}-math-*.jsonl"))
        )
        rows = [r for path in paths for r in read_rows(path)]
        assert len(rows) == len({r["id"] for r in rows}) == 32
        output = args.out / f"{model}-{corpus}.jsonl"
        done = {r["id"] for r in read_rows(output)}
        for row in rows:
            i = row["id"]
            if i in done:
                continue
            prompt = (
                template["examples"]
                + template["template"].format(question=gsm[i]["question"])
                if corpus == "gsm"
                else math_prompts[i]
            )
            ids = tk.encode(prompt, add_special_tokens=False).ids
            if runner.bos is not None:
                ids.insert(0, runner.bos)
            assert (
                hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                == row["prompt_sha256"]
            )
            tokens = row["arms"]["0"]["tokens"]
            assert len(tokens) == 24 and row["target"] == depth
            cap = len(ids) + len(tokens) + 2
            runner.seed(i, cap)
            stream = runner.stream(depth, len(ids), cap)
            assert stream.step(ids, last=True) == tokens[:1]
            movement = []
            with final_states(runner, depth) as states:
                for prev, expected in zip(tokens[:-1], tokens[1:], strict=True):
                    states.clear()
                    assert stream.step([prev]) == [expected]
                    assert len(states) == (
                        depth if isinstance(runner, InklingRunner) else 2
                    )
                    before, after = (t.float() for t in states[-2:])
                    movement.append(
                        100
                        * torch.linalg.vector_norm(after - before)
                        / torch.linalg.vector_norm(before)
                    )
            record = dict(
                model=model,
                corpus=corpus,
                id=i,
                depth=depth,
                prompt_sha256=row["prompt_sha256"],
                token_ids=tokens[1:],
                relative_update_pct=torch.stack(movement).tolist(),
            )
            with output.open("a") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")
            print(corpus, i, flush=True)


if __name__ == "__main__":
    main()
