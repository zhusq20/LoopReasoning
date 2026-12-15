"""Measure the mutable state and five-choice predictions in the same MQuAKE forward."""

import argparse
import csv
from collections import deque
import gzip
import hashlib
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from data import ROOT
from loop_roles_engine import Engine
from paper_depths import BASE

OUT = ROOT / "results/paired_multihop"
MODELS = (
    BASE,
    "ouro-1.4b",
    "ouro-2.6b",
    "huginn-0125",
    "parcae-770m",
    "dory1.0-4b-bf16",
    "tml-d24-varloop-research",
    "inkling-2-mini",
)
FIELDS = [
    "id",
    "case_id",
    "group",
    "hop",
    "arm",
    "loop",
    "tokens",
    "gold",
    "pred",
    "gold_logp",
    "top2_gap",
    "prefix_step",
    "answer_step",
    "prefix_lag2",
    "prefix_lag3",
]


def prepare(engine, row):
    prompt = row["prompt"]
    if engine.name != BASE and engine.family in ("ink", "dory"):
        content = prompt.removesuffix("\nAnswer:") + "\nReply with the letter only."
        if engine.family == "dory":
            prompt = engine.tk.apply_chat_template(
                [dict(role="user", content=content)], tokenize=False,
                enable_thinking=False, add_generation_prompt=True,
            )
        else:
            prompt = (
                engine.tk.apply_chat_template(
                    [dict(role="user", content=content)],
                    tokenize=False,
                    reasoning_effort="none",
                )
                + "<|message_model|><|content_text|>"
            )
        assert not row.get("answer_lead")
    ids = engine.backend.encode(prompt, add_special_tokens=False).ids
    suffix = "" if engine.name != BASE and engine.family in ("ink", "dory") else " "
    exts = [
        engine.backend.encode(prompt + suffix + c, add_special_tokens=False).ids
        for c in "ABCDE"
    ]
    assert all(z[:-1] == ids for z in exts)
    assert len({z[-1] for z in exts}) == 5
    return dict(**row, ids=ids, choices=[z[-1] for z in exts])


def states(engine, batch, depth, checks=None):
    seqs = [r["ids"] for r in batch]
    if engine.family == "dory":
        # Use the official whole-model forward and replay its output layers with
        # exactly the captured masks, positions and full-prefix projection shape.
        original_depth = engine.model.model.config.n_recurrent_loops
        try:
            ids, boundaries, contexts, layers, final = engine._dory_forward(seqs, depth, {})
            bi = torch.arange(len(batch), device="cuda")
            ends = torch.tensor([len(s) - 1 for s in seqs], device="cuda")
            for loop, h in enumerate(boundaries, 1):
                z = engine._dory_exit(h, contexts, layers)
                if loop == depth:
                    torch.testing.assert_close(z, final, rtol=0, atol=0)
                if checks is not None and loop in {1, 2, 4, depth}:
                    engine.model.model.config.n_recurrent_loops = loop
                    reference = final if loop == depth else engine.model(
                        input_ids=ids, use_cache=False
                    ).logits
                    torch.testing.assert_close(z, reference, rtol=0, atol=0)
                    checks.append(dict(loop=loop, ids=[r["id"] for r in batch],
                                       max_abs_logit_error=(z-reference).abs().max().item(),
                                       exact_full_prefix_logits=True))
                yield [v[:len(s)] for v, s in zip(h, seqs)], z[bi, ends].float()
        finally:
            engine.model.model.config.n_recurrent_loops = original_depth
    elif engine.family == "ink":
        ids, n, h, offset = engine._ink_setup(seqs)
        ends = torch.tensor(
            [j * n + len(s) - 1 for j, s in enumerate(seqs)], device="cuda"
        )
        for loop in range(1, depth + 1):
            meta = SimpleNamespace(
                positions=range(ids.numel()),
                graph_variant="first" if loop == 1 else "later",
            )
            h, _ = engine.model.recurrent_prepared(h, meta, None)
            z = engine._ink_exit(h, meta, ends)
            core = h[:, offset:-1].reshape(len(batch), n, -1)
            yield [v[: len(s)] for v, s in zip(core, seqs)], z
    else:
        cache, meta, h, width, offsets, lens = engine._rlt_setup(
            seqs, [1301 + r["case_id"] for r in batch]
        )
        ends = torch.tensor([a + n - 1 for a, n in zip(offsets, lens)], device="cuda")
        for _ in range(depth):
            h, _ = engine.model.recurrent_prepared(h, meta, cache, compute_gate=False)
            yield h[:, :width].split(lens), engine._rlt_exit(h, meta, cache, ends)


@torch.inference_mode()
def run(args):
    started = time.monotonic()
    e = Engine(args.model, args.weights)
    rows = [
        prepare(e, json.loads(line))
        for line in (ROOT / "data/natural_khop.jsonl").read_text().splitlines()
    ]
    OUT.mkdir(exist_ok=True)
    if args.model == BASE:
        assert len(rows)==1084 and len({r["id"] for r in rows})==1084
        sample=[next(r["ids"] for r in rows if r["k"]==k) for k in (2,3,4)]
        errors=[e.verify_ink(sample,t) for t in (1,3,6)]
        assert max(errors)<1e-4, errors
        (OUT / f"{BASE}_check.json").write_text(json.dumps(dict(max_error=errors, loops=[1,3,6], prompt="plain", letters=rows[0]["choices"]),indent=2)+"\n")
    if args.check_only:
        assert e.family == "dory", "The independent Dory check uses its official forward."
        selected = [next(r for r in rows if r["arm"] == "composed" and r["k"] == k)
                    for k in (2, 3, 4)]
        selected.append(max(rows, key=lambda r: len(r["ids"])))
        checks = []
        for _ in states(e, selected, 128, checks):
            pass
        import transformers
        from transformers.models.dory import modeling_dory
        expected = json.loads((ROOT / "results/section5_grid/provenance.json").read_text())["models"][args.model]
        hashes = {}
        for name, digest in expected["files_sha256"].items():
            path = args.weights / name
            with path.open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
            assert hashes[name] == digest, name
        protocol = dict(model=args.model, revision=expected["revision"], weights=str(args.weights.resolve()),
                        files_sha256=hashes, dataset_sha256=hashlib.sha256((ROOT/"data/natural_khop.jsonl").read_bytes()).hexdigest(),
                        prompts=len(rows), composed=220, facts=644, bridges=220, reference=e.R,
                        composed_loops=128, control_loops=2*e.R, precision="bfloat16", attention="sdpa",
                        prompt="Native chat template, enable_thinking=False, add_generation_prompt=True; no added text after the template; reply with the letter only.",
                        candidate_ids=selected[0]["choices"], checks=checks,
                        prompt_tokens_min=min(len(r["ids"]) for r in rows), prompt_tokens_max=max(len(r["ids"]) for r in rows),
                        python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                        gpu=torch.cuda.get_device_name(),
                        modeling_sha256=hashlib.sha256(Path(modeling_dory.__file__).read_bytes()).hexdigest(),
                        seconds=time.monotonic()-started)
        (OUT / f"{args.model}_check.json").write_text(json.dumps(protocol, indent=2)+"\n")
        print(json.dumps(protocol), flush=True)
        return
    dest = OUT / (args.model + ".csv.gz")
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt", newline="", compresslevel=3) as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(FIELDS)
        for composed in (False, True):
            subset = sorted(
                (r for r in rows if (r["arm"] == "composed") == composed),
                key=lambda r: len(r["ids"]),
            )
            depth = 128 if composed else 2 * e.R
            for a in range(0, len(subset), args.batch):
                batch = subset[a : a + args.batch]
                cols = torch.tensor([r["choices"] for r in batch], device="cuda")
                gold = torch.tensor([r["gold"] for r in batch], device="cuda")
                previous = deque(maxlen=3)
                for loop, (chunks, z) in enumerate(states(e, batch, depth), 1):
                    h = [v.float() for v in chunks]
                    score = z.gather(1, cols)
                    gap = score.topk(2).values
                    fields = [
                        score.argmax(1),
                        score.log_softmax(1).gather(1, gold[:, None])[:, 0],
                        gap[:, 0] - gap[:, 1],
                    ]
                    for lag, answer_only in (
                        (1, False),
                        (1, True),
                        (2, False),
                        (3, False),
                    ):
                        if len(previous) < lag:
                            fields.append(
                                torch.full((len(h),), float("nan"), device="cuda")
                            )
                        else:
                            old = previous[-lag]
                            fields.append(
                                torch.stack(
                                    [
                                        (v[-1] - b[-1]).norm() / b[-1].norm()
                                        if answer_only
                                        else (v - b).norm() / b.norm()
                                        for v, b in zip(h, old)
                                    ]
                                )
                            )
                    obs = torch.stack(fields, dim=1).tolist()
                    for r, row, v in zip(batch, obs, h):
                        pred, lp, margin, *movement = row
                        w.writerow(
                            [
                                r["id"],
                                r["case_id"],
                                r["group"],
                                r["k"],
                                r["arm"],
                                loop,
                                len(v),
                                r["gold"],
                                int(pred),
                                lp,
                                margin,
                                *movement,
                            ]
                        )
                    previous.append(h)
                stream.flush()
                print(json.dumps(dict(composed=composed, done=a+len(batch), total=len(subset),
                                      seconds=round(time.monotonic()-started, 1))), flush=True)
    tmp.replace(dest)
    run_info = dict(model=args.model, batch=args.batch, rows=220*128+864*2*e.R,
                    seconds=time.monotonic()-started, output=dest.name,
                    output_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                    dataset_sha256=hashlib.sha256((ROOT/"data/natural_khop.jsonl").read_bytes()).hexdigest(),
                    source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                   for name in ("paired_multihop_convergence.py", "loop_roles_engine.py", "token_positions.py")})
    (OUT / f"{args.model}_run.json").write_text(json.dumps(run_info, indent=2)+"\n")
    print("complete", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("weights", type=Path)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--check-only", action="store_true")
    run(p.parse_args())
