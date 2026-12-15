"""Single-request end-to-end timing for the original two-stage CoT decoder."""

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

import torch
from loop_cot_budget import (
    ROOT,
    OUT,
    GSM_SHA,
    AutoTokenizer,
    InklingRunner,
    complete,
    correct,
    render_question,
)

DEST = ROOT / "results/review2/latency"
DEPTHS = (1, 3, 5)
CAPS = (0, 32, 96, 192, "natural")


def archive():
    answers = {}
    for d in DEPTHS:
        for path in [
            OUT / f"cot_depth_{d}.csv",
            *OUT.parent.glob(f"paired_multihop/long_gsm_d{d}_*.csv"),
        ]:
            with path.open() as f:
                for r in csv.DictReader(f):
                    if "condition" in r:
                        if r["condition"] != "generated" or r["budget"] != "2048":
                            continue
                        assert r["draft_ended"] == "True"
                        cap, stop = "natural", r["ended"]
                    else:
                        cap, stop = int(r["budget"]), r["answer_ended"]
                    key = int(r["id"]), d, cap
                    assert key not in answers
                    answers[key] = r["answer"], stop == "True", r["correct"] == "True"
    assert len(answers) == 128 * 15
    return answers


def exclusive(uuid):
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            uuid,
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return set(output.split()) == {str(os.getpid())}


@torch.inference_mode()
def run(weights):
    source = (ROOT / "data/gsm8k_test.jsonl").read_bytes()
    assert hashlib.sha256(source).hexdigest() == GSM_SHA
    data = list(map(json.loads, source.splitlines()))
    sample = random.Random(50419).sample(range(len(data)), 128)
    tk = AutoTokenizer.from_pretrained(weights, padding_side="left")
    model = InklingRunner("tml-d24-varloop-research", weights).model
    cfg = model.model.language_model.config
    stops = {tk.eos_token_id, tk.convert_tokens_to_ids("<|end_message|>")}
    switch = tk.encode(
        "<|end_message|><|message_model|><|content_text|>ANSWER: ",
        add_special_tokens=False,
    )
    refs = archive()
    prop = torch.cuda.get_device_properties(0)
    uuid = str(prop.uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    print(uuid, prop.name, torch.__version__, cfg.max_position_embeddings, flush=True)

    def prompt(i):
        return tk.encode(
            render_question(tk, data[i]["question"])
            + "<|message_model|><|content_thinking|>",
            add_special_tokens=False,
        )

    def measure(p, d, cap):
        cfg.loop_num_passes = d
        limit = (
            cfg.max_position_embeddings - len(p) - len(switch) - 16
            if cap == "natural"
            else cap
        )
        torch.cuda.synchronize()
        start = time.perf_counter()
        if limit:
            (draft,), (ended,) = complete(model, tk, [p], limit, stops)
        else:
            draft, ended = [], False
        (answer,), (stop,) = complete(model, tk, [p + draft + switch], 16, stops)
        torch.cuda.synchronize()
        sec = time.perf_counter() - start
        return (
            sec,
            len(draft),
            ended,
            tk.decode(answer, skip_special_tokens=False),
            len(answer),
            stop,
        )

    path = DEST / "timings.csv"
    done = set()
    if path.exists():
        with path.open() as f:
            for row in csv.DictReader(f):
                assert row["uuid"] == uuid and None not in row.values()
                key = int(row["id"]), int(row["depth"]), row["cap"], int(row["rep"])
                assert key not in done
                done.add(key)
    warm = prompt(next(i for i in range(len(data)) if i not in sample))
    for d in DEPTHS:
        measure(warm, d, 8)
    rng = random.Random(121404)
    with path.open("a", newline="") as f:
        writer = None
        for i in sample:
            p = prompt(i)
            gold = data[i]["answer"].split("#### ")[-1]
            settings = [(d, cap) for d in DEPTHS for cap in CAPS]
            rng.shuffle(settings)
            for d, cap in settings:
                old, old_stop, old_ok = refs[i, d, cap]
                for rep in range(1, 4):
                    key = i, d, str(cap), rep
                    if key in done:
                        continue
                    while True:
                        while not exclusive(uuid):
                            print("GPU shared, waiting", uuid, flush=True)
                            time.sleep(30)
                        sec, n, ended, ans, length, stop = measure(p, d, cap)
                        if exclusive(uuid):
                            break
                    row = dict(
                        id=i,
                        depth=d,
                        cap=cap,
                        rep=rep,
                        seconds=sec,
                        draft_tokens=n,
                        draft_ended=ended,
                        answer_tokens=length,
                        answer_ended=stop,
                        answer=ans,
                        gold=gold,
                        correct=stop and correct(ans, gold),
                        archived=old,
                        archived_stop=old_stop,
                        archived_correct=old_ok,
                        match=ans == old and stop == old_stop,
                        uuid=uuid,
                    )
                    if writer is None:
                        writer = csv.DictWriter(
                            f, fieldnames=list(row), lineterminator="\n"
                        )
                        if not done:
                            writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    done.add(key)
                    print(len(done), key, round(sec, 3), flush=True)
    assert len(done) == 5760


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    run(parser.parse_args().weights)
