"""After rejecting two different draft tokens, compare the verifiers on the same committed path."""

import argparse
import csv
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from bench_convergence_infra import ROOT
from convergence_infra_engine import InklingRunner, NativeRunner


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    ink = a.model.startswith(("inkling", "tml-"))
    r = (InklingRunner if ink else NativeRunner)(a.model, a.weights)
    tk = Tokenizer.from_file(str(a.weights / "tokenizer.json"))
    R = json.loads((ROOT / "results/convergence_infra/protocol.json").read_text())[
        "target_depth"
    ][a.model]
    q = [
        json.loads(line)
        for line in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    with a.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "id", "step", "serial", "reject_a", "reject_b"])
        for i in (0, 1, 2, 4):
            ids = tk.encode(
                "Q: " + q[i]["question"] + "\nA:", add_special_tokens=False
            ).ids
            if r.bos is not None:
                ids = [r.bos] + ids
            r.seed(i, len(ids) + 12)
            serial, first, second = [
                r.stream(R, len(ids), len(ids) + 12) for _ in range(3)
            ]
            tok = serial.step(ids, last=True)[0]
            assert first.step(ids, last=True) == second.step(ids, last=True) == [tok]
            for s in (first, second):
                if hasattr(s, "enable_rollback"):
                    s.enable_rollback()
            for j in range(8):
                gold = serial.step([tok])[0]
                rejected = [n for n in (17, 34, 51) if n != gold][:2]
                picks = []
                for s, bad in zip((first, second), rejected, strict=True):
                    picks.append(s.step([tok, bad])[0])
                    s.finish_verify(True)
                assert picks[0] == picks[1], (a.model, i, j, picks)
                w.writerow([a.model, i, j, gold, *picks])
                tok = gold
            f.flush()


if __name__ == "__main__":
    main()
