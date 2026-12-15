"""Generate worked solutions on the original 714 prompts, then read all three depths."""

import argparse
import gzip
import json
from pathlib import Path

from paper_depths import VAR

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "varloop_free"
CAP = 768
BATCH = 96


def cohort(tk, native=False):
    from loop_roles_data import load_items
    from token_positions import prompt_text, records

    paired = {f"GSM8K:{r['id']}" for r in records()}
    rows = []
    for r in load_items():
        if native:
            text = tk.apply_chat_template(
                [
                    dict(
                        role="user",
                        content=r["question"] + "\nSolve the problem step by step.",
                    )
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = prompt_text(r["question"], "worked", VAR, tk)
        ids = tk.encode(text, add_special_tokens=False)
        rows.append(
            dict(
                key=r["key"],
                paired=r["key"] in paired,
                prompt_ids=ids,
                gold=r["values"][-1],
                prompt=text,
            )
        )
    assert len(rows) == len({r["key"] for r in rows}) == 714
    assert sum(r["paired"] for r in rows) == 264
    return rows


def generate(weights, out, native):
    import torch
    import transformers
    from convergence_infra_engine import InklingRunner
    from recurrent_serving import RecurrentServing

    tk = transformers.AutoTokenizer.from_pretrained(weights)
    rows = cohort(tk, native)
    width = max(len(r["prompt_ids"]) for r in rows)
    print("prompts", len(rows), "max width", width)
    stops = {
        tk.eos_token_id,
        tk.convert_tokens_to_ids("<|end_message|>"),
        tk.pad_token_id,
    }
    special = {
        name: tk.convert_tokens_to_ids("<|" + name + "|>")
        for name in (
            "message_model",
            "content_thinking",
            "content_text",
            "end_message",
            "content_model_end_sampling",
        )
    }
    if native:
        stops = {tk.eos_token_id}
        assert stops == {special["content_model_end_sampling"]}
    runner = InklingRunner(VAR, weights)
    assert runner.cfg.loop_num_passes == 3 and width + CAP <= runner.cfg.sliding_window
    runner.broadcast_warmup = runner.ink_direct = True
    server = RecurrentServing(
        runner,
        rows[0]["prompt_ids"],
        0,
        BATCH,
        False,
        False,
        width,
        CAP,
        depth=3,
        donor=3,
    )
    meta = dict(
        model=VAR,
        native=native,
        special=special,
        revision=(weights / "REVISION").read_text().strip(),
        batch=BATCH,
        cap=CAP,
        width=width,
        stops=sorted(stops),
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
    )
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    pending = iter(enumerate(rows))
    active = {}
    n = 0
    with (out / "generations.tmp").open("w") as f:

        def push(lane, token):
            nonlocal n
            row = active[lane]
            seq = row["output_ids"]
            seq.append(token)
            if token not in stops and len(seq) < CAP:
                return
            row["stop"] = token if token in stops else None
            row["text"] = tk.decode(
                seq[:-1] if token in stops else seq, skip_special_tokens=False
            )
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
            n += 1
            if n <= 2 or n % 40 == 0 or token not in stops:
                print(n, row["key"], len(seq), row["stop"], repr(row["text"][-90:]))
            del active[lane]

        def refill(lane):
            while lane not in active:
                entry = next(pending, None)
                if entry is None:
                    return
                i, row = entry
                active[lane] = dict(row, output_ids=[])
                push(lane, server.admit(lane, row["prompt_ids"], i))

        for lane in range(BATCH):
            refill(lane)
        while active:
            tokens, _ = server.replay()
            for lane in list(active):
                push(lane, tokens[lane])
                refill(lane)
    assert n == len(rows)
    with gzip.open(out / "generations.jsonl.gz.tmp", "wb") as f:
        f.write((out / "generations.tmp").read_bytes())
    (out / "generations.jsonl.gz.tmp").replace(out / "generations.jsonl.gz")
    (out / "generations.tmp").unlink()
    print("completed", n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    import torch

    if args.out is None:
        args.out = OUT / "native" if args.native else OUT
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "generations.jsonl.gz").exists():
        parser.error("An archive already exists here. Use --out for a new run.")
    with torch.inference_mode():
        generate(args.weights, args.out, args.native)
