"""Check segmented attention against independent, explicitly copied per-loop banks."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from bench_partitioned_kv import Banks, DEST, PAGE, descriptors, install
from bench_convergence_infra import ROOT
from bench_draft_depth import read_rows
from bench_terminal_kv import finalize
from check_terminal_kv_zeros import copy_last, records
from convergence_infra_engine import InklingRunner, NativeRunner


def copy_segment(stream, lo, hi):
    if hasattr(stream, "storage"):
        copy_last(stream, lo, hi)
    else:
        for group in stream.groups:
            for attr in ("keys", "values"):
                donor = getattr(stream.cache.layers[group[-1]], attr)
                for slot in group[:-1]:
                    dest = getattr(stream.cache.layers[slot], attr)
                    assert dest.data_ptr() != donor.data_ptr()
                    dest[..., lo:hi, :].copy_(donor[..., lo:hi, :])


def measure_allocator(runner, ids, first_row, model, directory):
    # Shapes and dtypes come from a real prefill. Only the values of these
    # immutable template positions are irrelevant to the allocation measurement.
    runner.seed(first_row["id"], len(ids) + 256)
    stream = runner.stream(first_row["R"], len(ids), len(ids))
    assert stream.step(ids, last=True) == first_row["arms"]["full"]["tokens"][:1]
    pairs, donors = descriptors(stream, len(ids))
    observed = [
        r for f in sorted(directory.glob(f"{model}-*.jsonl")) for r in read_rows(f)
    ]
    assert len(observed) == len({r["id"] for r in observed}) == 128
    replay = []
    for r in observed:
        p = r["prompt_tokens"]
        templates = {
            key: tuple(t[..., :1, :].expand(*t.shape[:-2], p, t.size(-1)) for t in pair)
            for key, pair in pairs.items()
        }
        sizes = {}
        for layout, arm in r["arms"].items():
            used = len(arm["tokens"]) - 1
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            banks = Banks(templates, donors, layout, p)
            banks.resize((used + PAGE - 1) // PAGE * PAGE)
            torch.cuda.synchronize()
            delta = torch.cuda.memory_allocated() - baseline
            assert delta >= banks.bytes() == arm["live_bytes"]
            sizes[layout] = delta
            del banks
            assert torch.cuda.memory_allocated() == baseline
        replay.append(dict(model=model, id=r["id"], cuda_bytes=sizes))
    (directory / f"allocator-{model}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in replay)
    )


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("weights", type=Path)
    ap.add_argument("--out", type=Path, default=DEST)
    ap.add_argument(
        "--allocator",
        action="store_true",
        help="Measure the CUDA allocator delta at all recorded stopping lengths",
    )
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    runner = (
        InklingRunner if a.model.startswith(("inkling", "tml-")) else NativeRunner
    )(a.model, a.weights)
    tk = Tokenizer.from_file(str(a.weights / "tokenizer.json"))
    text = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    qs = read_rows(ROOT / "data/gsm8k_test.jsonl")
    checks = []
    for row in records(a.model)[:2]:
        i = row["id"]
        ids = tk.encode(
            text["examples"] + text["template"].format(question=qs[i]["question"]),
            add_special_tokens=False,
        ).ids
        if runner.bos is not None:
            ids.insert(0, runner.bos)
        if a.allocator:
            measure_allocator(runner, ids, row, a.model, a.out)
            return
        p = len(ids)
        path = row["arms"]["full"]["tokens"][:24]
        assert len(path) >= PAGE + 1
        runner.seed(i, p + 256)
        for layout in ("generated", "prompt"):
            compact = runner.stream(row["R"], p, p)
            mirror = runner.stream(row["R"], p, p + len(path))
            first = compact.step(ids, last=True, return_logits=True)
            assert torch.equal(first, mirror.step(ids, last=True, return_logits=True))
            banks = Banks(*descriptors(compact, p), layout, p)
            install(compact, banks, p)
            finalize(mirror, False, p, p + len(path))
            if layout == "prompt":
                copy_segment(mirror, 0, p)
            difference = []
            same = 0
            for j, token in enumerate(path):
                if j == banks.capacity:
                    banks.resize(j + PAGE, keep=j)
                a_logits = compact.step([token], last=True, return_logits=True)
                b_logits = mirror.step([token], last=True, return_logits=True)
                difference.append(
                    float((a_logits.float() - b_logits.float()).abs().max())
                )
                same += int(a_logits.argmax() == b_logits.argmax())
                if layout == "generated":
                    copy_segment(mirror, p + j, p + j + 1)
            checks.append(
                dict(
                    id=i,
                    layout=layout,
                    positions=len(path),
                    top1_equal=same,
                    bitwise_equal=sum(x == 0 for x in difference),
                    max_logit_difference=max(difference),
                )
            )
    (a.out / f"check-{a.model}.json").write_text(json.dumps(checks, indent=2) + "\n")
    assert all(r["top1_equal"] == r["positions"] for r in checks), checks


if __name__ == "__main__":
    main()
