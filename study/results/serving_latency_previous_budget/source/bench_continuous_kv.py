"""Run saturated FIFO continuous batching with real GSM8K stops on one GPU."""

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from bench_batch_kv import GIB, ROOT, TOTAL_LIMIT
from continuous_kv_decode import ContinuousBatch
from convergence_infra_engine import InklingRunner, NativeRunner
from kv_rounds import stop_reason

OUT = ROOT / "results/continuous_kv"
CAP = 128
WINDOW = 128
MEASURED_WINDOWS = 3
SEEDS = (61101, 61102)


def check_recycling(runner, prompts, questions, depth, source, width):
    items = questions[:2]
    batch = ContinuousBatch(
        runner, [prompts[i] for i in items], items, depth, source, width, CAP
    )
    histories = {i: [] for i in questions[:4]}
    first = dict(zip(items, batch.first.tolist()))
    ages = [0, 0]
    tokens = batch.first.clone()
    # Old slots can contain arbitrary words, even NaN padding.
    for pair in batch.tail.values():
        for bank in pair:
            bank.fill_(torch.nan)
    for tick in range(12):
        if tick in (4, 8):
            slot = tick // 4 - 1
            new = questions[2 + slot]
            items[slot] = new
            first[new] = batch.replace(slot, prompts[new], new)
            tokens[slot] = first[new]
            ages[slot] = 0
            for pair in batch.tail.values():
                for bank in pair:
                    bank[slot].fill_(torch.nan)
        assert ages == batch.ages.tolist()
        inputs = tokens.tolist()
        with batch.decode_context():
            logits = batch.step(tokens, max(ages))
        tokens = logits.argmax(-1)
        for row, i in enumerate(items):
            histories[i].append((inputs[row], logits[row].float().cpu()))
            ages[row] += 1
    errors = []
    matches = []
    for i, records in histories.items():
        prompt = prompts[i]
        n = len(prompt)
        runner.seed(i, n + CAP)
        reference = runner.stream(depth, n, n + CAP, source)
        assert reference.step(prompt, last=True) == [first[i]]
        for inp, actual in records:
            expected = reference.step([inp], return_logits=True)[0].float().cpu()
            valid = torch.isfinite(expected)
            assert (
                torch.equal(valid, torch.isfinite(actual))
                and not torch.isnan(actual).any()
            )
            errors.append(
                float((actual[valid] - expected[valid]).norm() / expected[valid].norm())
            )
            matches.append(int(actual.argmax() == expected.argmax()))
    assert max(errors) < 0.12 and sum(matches) >= 0.80 * len(matches), (errors, matches)
    return dict(first=first, top1=matches, relative_l2=errors, rows_replaced=2)


class SaturatedQueue:
    def __init__(
        self, runner, prompts, order, depth, source, width, batch_size, tk, eos
    ):
        self.order, self.prompts, self.tk, self.eos = order, prompts, tk, eos
        self.size = batch_size
        self.serial = list(range(self.size))
        self.next_serial = self.size
        items = [order[q % len(order)] for q in self.serial]
        self.engine = ContinuousBatch(
            runner, [prompts[i] for i in items], items, depth, source, width, CAP
        )
        self.tokens = self.engine.first.clone()
        self.words = [[x] for x in self.tokens.tolist()]
        self.context = None
        self.initial_finished = []
        for row, words in enumerate(self.words):
            reason = stop_reason(tk, words, eos)
            if reason:
                self.initial_finished.append(
                    dict(serial=row, item=items[row], reason=reason, output=words)
                )
                self.refill(row, self.initial_finished)

    def refill(self, row, finished):
        # First-token stops also consume a request and get replaced immediately.
        count = 0
        while True:
            serial = self.next_serial
            self.next_serial += 1
            item = self.order[serial % len(self.order)]
            first = self.engine.replace(row, self.prompts[item], item)
            self.serial[row] = serial
            self.words[row] = [first]
            self.tokens[row] = first
            count += 1
            reason = stop_reason(self.tk, self.words[row], self.eos)
            if not reason:
                return count
            finished.append(
                dict(serial=serial, item=item, reason=reason, output=[first])
            )

    def close_context(self):
        if self.context is not None:
            self.context.__exit__(None, None, None)
            self.context = None

    def boundary(self):
        return list(zip(self.serial, map(len, self.words)))

    def window(self):
        start_slots = self.boundary()
        finished = []
        refills = []
        decode_seconds = 0.0
        prefill_seconds = 0.0
        torch.cuda.synchronize()
        begin = time.perf_counter()
        for _ in range(WINDOW):
            if self.context is None:
                self.context = self.engine.decode_context()
                self.context.__enter__()
            start = time.perf_counter()
            self.tokens = self.engine.step(
                self.tokens, max(map(len, self.words)) - 1
            ).argmax(-1)
            picked = self.tokens.tolist()  # synchronizes the greedy prediction
            decode_seconds += time.perf_counter() - start
            ended = []
            for row, token in enumerate(picked):
                words = self.words[row]
                words.append(token)
                reason = stop_reason(self.tk, words, self.eos)
                if reason or len(words) == CAP:
                    serial = self.serial[row]
                    finished.append(
                        dict(
                            serial=serial,
                            item=self.order[serial % len(self.order)],
                            reason=reason or "limit",
                            output=words,
                        )
                    )
                    ended.append(row)
            new = 0
            if ended:
                self.close_context()
                start = time.perf_counter()
                for row in ended:
                    new += self.refill(row, finished)
                torch.cuda.synchronize()
                prefill_seconds += time.perf_counter() - start
            refills.append(new)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - begin
        end_slots = self.boundary()
        assert len(finished) == sum(refills) and len(set(self.serial)) == self.size
        output = WINDOW * self.size + sum(refills)
        assert output == sum(len(q["output"]) for q in finished) + sum(
            n for _, n in end_slots
        ) - sum(n for _, n in start_slots)
        assert [n - 1 for _, n in end_slots] == self.engine.ages.tolist()
        return dict(
            seconds=seconds,
            decode_seconds=decode_seconds,
            prefill_seconds=prefill_seconds,
            output=output,
            decode_tokens=WINDOW * self.size,
            completed=len(finished),
            refill_counts=refills,
            start_slots=start_slots,
            end_slots=end_slots,
            finished=finished,
        )


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("weights", type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--kv-budget-gib", type=int, default=4)
    ap.add_argument(
        "--quality",
        action="store_true",
        help="Grade the independent 64 requests with saturated slot replacement.",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        TOTAL_LIMIT / torch.cuda.get_device_properties(0).total_memory
    )
    runner = (
        InklingRunner if args.model.startswith(("inkling", "tml-")) else NativeRunner
    )(args.model, args.weights)
    tok = Tokenizer.from_file(str(args.weights / "tokenizer.json"))
    historical = ROOT / "results/batch_kv"
    shape = {
        r["source"]: r
        for line in (historical / f"{args.model}.jsonl").read_text().splitlines()
        if (r := json.loads(line))["key"].startswith("gate-")
    }
    base = shape[None]
    donor, depth, width = base["donor"], base["depth"], base["width"]
    limit = args.kv_budget_gib * GIB
    if limit != 4 * GIB and args.out.resolve() == OUT.resolve():
        ap.error("Use a separate --out for a different KV budget.")

    def max_batch(src):
        return limit // (
            shape[src]["prompt_bytes"]
            + CAP * shape[src]["generated_bytes_per_position"]
        )

    arms = {
        "full": (None, max_batch(None)),
        "shared_common": (donor, max_batch(None)),
        "shared": (donor, max_batch(donor)),
    }
    eos = {1} if args.model == "parcae-770m" else set()
    for filename in ("config.json", "generation_config.json"):
        f = args.weights / filename
        if f.is_file():
            value = json.loads(f.read_text()).get("eos_token_id")
            if value is not None:
                eos.update(value if isinstance(value, list) else [value])
    manifest = json.loads(
        (ROOT / "results/terminal_kv/gsm128/protocol.json").read_text()
    )
    ids = manifest["inherited"] + manifest["additional"]
    data = [
        json.loads(line)
        for line in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    proto = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    prompts = {
        i: ([] if runner.bos is None else [runner.bos])
        + tok.encode(
            proto["examples"] + proto["template"].format(question=data[i]["question"]),
            add_special_tokens=False,
        ).ids
        for i in ids
    }
    assert max(map(len, prompts.values())) <= width and len(set(ids)) == 128
    # Disjoint repeat queues with all requests available indefinitely.
    perm = random.Random(SEEDS[0]).sample(ids, len(ids))
    orders = [perm[:64], random.Random(SEEDS[1]).sample(perm[64:], 64)]

    def save(name, record):
        file = args.out / f"{args.model}-{name}.json"
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(record) + "\n")
        tmp.replace(file)

    if args.quality:
        # Keep accepting subsequent requests through the last held-out completion.
        # Select the original cohort by arrival ID so short answers get no preference.
        held = json.loads((historical / "confirmation_ids.json").read_text())
        assert len(held) == len(set(held)) == 64 and set(held).isdisjoint(ids)
        held_prompts = {
            i: ([] if runner.bos is None else [runner.bos])
            + tok.encode(
                proto["examples"]
                + proto["template"].format(question=data[i]["question"]),
                add_special_tokens=False,
            ).ids
            for i in held
        }
        assert max(map(len, held_prompts.values())) <= width
        for arm in ("full", "shared"):
            if (args.out / f"{args.model}-quality-{arm}.json").exists():
                continue
            src, count = arms[arm]
            torch.cuda.reset_peak_memory_stats()
            queue = SaturatedQueue(
                runner, held_prompts, held, depth, src, width, count, tok, eos
            )
            answers = list(queue.initial_finished)
            try:
                while len(
                    {a["serial"] for a in answers if a["serial"] < len(held)}
                ) < len(held):
                    answers.extend(queue.window()["finished"])
            finally:
                queue.close_context()
            selected = sorted(
                (a for a in answers if a["serial"] < len(held)),
                key=lambda a: a["serial"],
            )
            assert [a["item"] for a in selected] == held
            peak = torch.cuda.max_memory_allocated()
            assert queue.engine.bytes <= limit and peak <= TOTAL_LIMIT
            save(
                f"quality-{arm}",
                dict(
                    model=args.model,
                    arm=arm,
                    gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                    batch=count,
                    source=src,
                    cap=CAP,
                    width=width,
                    depth=depth,
                    kv_bytes=queue.engine.bytes,
                    peak_bytes=peak,
                    finished=selected,
                ),
            )
            print("held-out quality outputs", arm, len(selected), flush=True)
            del queue
            gc.collect()
            torch.cuda.empty_cache()
        return

    checks = {}
    for src in (None, donor):
        checks[str(src)] = check_recycling(runner, prompts, ids, depth, src, width)
        print("recycle gate", src, sum(checks[str(src)]["top1"]), flush=True)
    save("checks", checks)
    for rep, order in enumerate(orders):
        sequence = list(arms)
        if rep:
            sequence.reverse()
        for arm in sequence:
            file = args.out / f"{args.model}-{rep}-{arm}.json"
            if file.exists():
                existing = json.loads(file.read_text())
                assert existing["kv_budget"] == limit and existing["queue"] == order
                continue
            src, count = arms[arm]
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            queue = SaturatedQueue(
                runner, prompts, order, depth, src, width, count, tok, eos
            )
            kv = queue.engine.bytes
            per = (
                shape[src]["prompt_bytes"]
                + CAP * shape[src]["generated_bytes_per_position"]
            )
            assert kv == count * per and kv <= limit
            if arm != "shared_common":
                assert kv + per > limit
            try:
                windows = []
                for w in range(MEASURED_WINDOWS + 1):
                    row = queue.window()
                    if w == 0:
                        assert all(serial >= count for serial, _ in row["end_slots"])
                    print(
                        rep,
                        arm,
                        w,
                        row["completed"],
                        round(row["output"] / row["seconds"], 1),
                        flush=True,
                    )
                    windows.append(row)
            finally:
                queue.close_context()
            peak = torch.cuda.max_memory_allocated()
            assert peak <= TOTAL_LIMIT
            save(
                f"{rep}-{arm}",
                dict(
                    model=args.model,
                    rep=rep,
                    arm=arm,
                    source=src,
                    depth=depth,
                    gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                    batch=count,
                    cap=CAP,
                    width=width,
                    kv_bytes=kv,
                    kv_budget=limit,
                    peak_bytes=peak,
                    process_limit=TOTAL_LIMIT,
                    queue=order,
                    steps_per_window=WINDOW,
                    warmup_windows=1,
                    windows=windows,
                ),
            )
            del queue
            gc.collect()


if __name__ == "__main__":
    main()
