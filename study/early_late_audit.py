"""Check the saved trajectories against independently tokenized frozen text and validate completed causal arms."""

import argparse
import json
from functools import partial
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

from early_late_coverage import MODELS, ROOT
from early_late_inputs import prompt
from score_early_late import load, table


def check_answers(model, tokenizer_file, rows):
    from early_late_answers import grade
    from early_late_families import IFM

    if model in IFM or model in ("d112", "d28"):
        from xllm.config import TokenizerConf
        from xllm.data.dataset_streamer.tokenizer import build_tokenizer

        folder = Path(tokenizer_file).parent
        spec = json.loads((folder.parent / "config.json").read_text())["tokenizer"]
        native = build_tokenizer(TokenizerConf.from_dict({**spec, "path": str(folder)}))
        decode = partial(native.decode, cut_at_eos=False)
    else:
        tokenizer = Tokenizer.from_file(tokenizer_file)
        decode = partial(tokenizer.decode, skip_special_tokens=False)
    output = []
    for ds in ("2Wiki", "MuSiQue", "GSM8K"):
        selected = [r for r in rows if r["dataset"] == ds]
        data = load(ROOT / "eval" / model / "answers", selected)
        normal = edited = 0
        for r, record in zip(selected, data, strict=True):
            assert record["id"] == r["id"] and record["dataset"] == ds
            for arm, answer in record["answers"].items():
                ids = answer["tokens"]
                if answer["stop"] == "eos":
                    text = decode(ids[:-1]).strip()
                else:
                    text = decode(ids).partition("\n")[0].strip()
                assert text == answer["text"], (model, r["id"], arm)
                assert all(answer[k] == v for k, v in grade(text, r).items()), (
                    model,
                    r["id"],
                    arm,
                )
                if arm.startswith("depth_"):
                    normal += 1
                else:
                    edited += 1
        output.append(
            dict(
                model=model,
                dataset=ds,
                questions=len(selected),
                normal_responses_redecoded_and_rescored=normal,
                intervention_responses_redecoded_and_rescored=edited,
            )
        )
    return output


def main(tokenizers):
    rows = list(map(json.loads, (ROOT / "inputs" / "eval.jsonl").open()))
    causal, coverage = [], []
    for m in MODELS:
        print(m, flush=True)
        tk = Tokenizer.from_file(tokenizers[m])
        blanks = set()
        for ds in ("2Wiki", "MuSiQue", "GSM8K"):
            selected = [r for r in rows if r["dataset"] == ds]
            trace = ROOT / "eval" / m / "trace"
            recs = load(trace, selected)
            lead = 0
            lengths = []
            for data, r in zip(recs, selected, strict=True):
                assert data["id"] == r["id"] and data["group"] == r["group"]
                text = prompt(r)
                encoded = tk.encode(text, add_special_tokens=False).ids
                joined = tk.encode(
                    text + " " + r["answer"], add_special_tokens=False
                ).ids
                offset = len(data["prompt_ids"]) - len(encoded)
                prepend_bos = m in (
                    "d28",
                    "d112",
                    "ouro",
                    "middle",
                    "middle-prelude-injection",
                    "huginn",
                    "ouro-raw-injection",
                    "parcae-770m",
                    "huginn-0125",
                )
                assert (
                    offset == int(prepend_bos)
                    and data["prompt_ids"][offset:] == encoded
                ), (m, r["id"])
                assert (
                    joined[: len(encoded)] == encoded
                    and joined[len(encoded) :] == data["gold_ids"]
                )
                assert all(np.isfinite(v["absolute"]) for v in data["movement"])
                lengths.append(len(data["prompt_ids"]))
                for t in data["gold_ids"]:
                    if not tk.decode([t], skip_special_tokens=False).strip():
                        blanks.add(t)
                lead += data["gold_ids"][0] in blanks
            coverage.append(
                dict(
                    model=m,
                    dataset=ds,
                    full_prompts_exact=len(selected),
                    gold_tokens_exact=len(selected),
                    max_prompt_tokens=max(lengths),
                    median_prompt_tokens=np.median(lengths),
                    answers_with_whitespace_first_piece=lead,
                )
            )
            micro = [r for r in selected if r["micro"]]
            path = ROOT / "eval" / m / "intervention"
            if micro and all((path / (r["id"] + ".json.gz")).is_file() for r in micro):
                measurements = load(path, micro)
                for a in measurements[0]["conditions"]:
                    errors = []
                    writes = []
                    for x, r in zip(measurements, micro, strict=True):
                        assert x["id"] == r["id"] and x["group"] == r["group"]
                        v = x["conditions"][a]
                        expected = x["conditions"]["normal"]["S"] - v["S"]
                        errors.append(abs(expected - v["H"]))
                        writes.append(v.get("actual_write", 0))
                        assert np.isfinite(v["S"]) and errors[-1] < 1e-5
                        if a.startswith("zero"):
                            assert (
                                v["S"] == x["conditions"]["normal"]["S"]
                                and writes[-1] == 0
                            )
                    causal.append(
                        dict(
                            model=m,
                            dataset=ds,
                            condition=a,
                            checked=len(measurements),
                            max_score_identity_error=max(errors),
                            zero_write=sum(t == 0 for t in writes),
                        )
                    )
        (ROOT / "summary" / ("whitespace_" + m + ".json")).write_text(
            json.dumps(sorted(blanks)) + "\n"
        )
    table(ROOT / "summary" / "prompt_audit.csv", coverage)
    if causal:
        table(ROOT / "summary" / "causal_audit.csv", causal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "tokenizer_paths",
        help="JSON mapping model names to their frozen tokenizer.json files",
    )
    p.add_argument(
        "--answers",
        action="store_true",
        help="Decode all saved greedy responses again and check their grades.",
    )
    args = p.parse_args()
    tokenizers = json.loads(Path(args.tokenizer_paths).read_text())
    if args.answers:
        rows = list(
            map(json.loads, (ROOT / "inputs/eval.jsonl").read_text().splitlines())
        )
        checked = [r for m in MODELS for r in check_answers(m, tokenizers[m], rows)]
        table(ROOT / "summary/short_answer_audit.csv", checked)
    else:
        main(tokenizers)
