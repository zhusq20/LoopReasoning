"""Gate all draft depths on reference prefixes, freeze on calibration only, then compare three arms."""

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from bench_convergence_infra import ROOT, now, run_arm
from bench_convergence_solutions import solve
from bench_draft_depth import OUT, read_rows, freeze
from convergence_infra_engine import NativeRunner, InklingRunner
from kv_rounds import stop_reason
from loop_wavefront import decode_wavefront
from wavefront_cache import NativeWave


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("weights", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results/supplement_pipeline/e1")
    ap.add_argument(
        "--phases",
        nargs="+",
        default=["check", "regression", "calibration", "test", "math", "solutions"],
        choices=["check", "regression", "calibration", "test", "math", "solutions"],
    )
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(1)
    name = args.model
    proto = json.loads((OUT / "protocol.json").read_text())
    old = json.loads((ROOT / "results/kv_rounds/protocol.json").read_text())
    math = json.loads((ROOT / "results/math_draft_transfer/protocol.json").read_text())
    items = {r["id"]: r for r in math["items"]}
    data = [
        json.loads(s) for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()
    ]
    depth_policy = json.loads(
        (ROOT / "results/supplement_pipeline/depth_policy.json").read_text()
    )
    fixed = depth_policy["fixed_pipeline_depths"]
    depths = proto["candidates"][name]
    T = proto["target"][name]
    nonpipe = json.loads((OUT / f"single-{name}-decode-selection.json").read_text())[
        "selected"
    ]
    ink = name.startswith(("tml-", "inkling"))
    runner = (InklingRunner if ink else NativeRunner)(name, args.weights)
    if ink:
        from wavefront_inkling import InklingWave
    wave = InklingWave if ink else NativeWave
    tk = Tokenizer.from_file(str(args.weights / "tokenizer.json"))
    eos = {1} if name == "parcae-770m" else set()
    for fn in ["config.json", "generation_config.json"]:
        path = args.weights / fn
        if path.exists():
            val = json.loads(path.read_text()).get("eos_token_id")
            if val is not None:
                eos.update(val if isinstance(val, list) else [val])
    args.out.mkdir(parents=True, exist_ok=True)
    gate_path = args.out / f"wave-{name}-check.jsonl"
    excluded = set(
        proto["calibration"] + proto["test"] + old["ids"] + [proto["warmup"]]
    )
    check_ids = [
        i
        for i, r in enumerate(data)
        if i not in excluded
        and len(tk.encode(" " + r["answer"], add_special_tokens=False).ids) >= 17
    ][:8]
    regression_path = args.out / f"wave-{name}-regression.jsonl"
    regression_ids = proto["test"][:4]
    sources = [
        "loop_wavefront.py",
        "wavefront_norm.py",
        *(
            [
                "wavefront_inkling.py",
                "wavefront_inkling_cache.py",
                "wavefront_inkling_ops.py",
            ]
            if ink
            else ["wavefront_cache.py"]
        ),
    ]
    digest = hashlib.sha256()
    for source in sources:
        digest.update((Path(__file__).resolve().parent / source).read_bytes())
    version = digest.hexdigest()
    gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)

    def validate(phase):
        path = gate_path if phase == "check" else regression_path
        expected = check_ids if phase == "check" else regression_ids
        records = read_rows(path)
        if len(records) != len(expected) or {r["id"] for r in records} != set(expected):
            raise RuntimeError(f"Incomplete {phase} for {name}: {path}")
        for r in records:
            if r.get("engine_sha256") != version:
                raise RuntimeError(f"Engine changed since {phase}: {path}")
            if phase == "check":
                ok = len(r["serial"]) == 16 and all(
                    r["arms"][str(d)]["predictions"] == r["serial"] for d in depths
                )
            else:
                ok = (
                    len(r["serial"]) == 24
                    and r["arms"][str(fixed[name])]["tokens"] == r["serial"]
                )
            if not ok:
                raise RuntimeError(
                    f"{phase} top-1 mismatch on item {r['id']} for {name}: {path}"
                )

    for phase in args.phases:
        if phase == "regression" and not ink:
            continue
        if phase != "check":
            validate("check")
        if ink and phase not in ("check", "regression"):
            validate("regression")
        if phase == "regression":
            test_ids, modes = regression_ids, [fixed[name]]
        elif phase in ("check", "calibration"):
            test_ids = check_ids if phase == "check" else proto["calibration"]
            modes = depths
        else:
            calibrated = freeze(args.out, "wave", name, depths, proto)
            selected = fixed.get(name, calibrated)
            if selected not in depths:
                raise ValueError("Requested pipeline depth was not validated")
            modes = ["serial", "nonpipe", "pipeline"]
            test_ids = (
                list(items)[:-1]
                if phase == "math"
                else proto["solution_test" if phase == "solutions" else phase]
            )
        suffix = f"-{args.shard}" if args.shards > 1 else ""
        if args.shards > 1 and phase in ("calibration", "check", "regression"):
            raise ValueError("Gate and calibration must run unsharded")
        path = args.out / f"wave-{name}-{phase}{suffix}.jsonl"
        previous = read_rows(path)
        if any(r.get("engine_sha256") != version for r in previous):
            raise RuntimeError(f"Refusing to mix engine versions in {path}")
        if phase not in ("check", "regression", "calibration") and any(
            r["arms"]["pipeline"]["draft"] != selected for r in previous
        ):
            raise ValueError(
                f"Existing measurements use a different pipeline depth in {path}"
            )
        done = {r["id"] for r in previous}
        warm = list(items)[-1] if phase == "math" else proto["warmup"]
        for j, i in enumerate([warm, *test_ids], -1):
            if j >= 0 and (i in done or j % args.shards != args.shard):
                continue
            text = (
                old["examples"] + old["template"].format(question=data[i]["question"])
                if phase != "math"
                else math["prompt_prefix"] + items[i]["question_and_answer_cue"]
            )
            if phase == "math":
                assert (
                    hashlib.sha256(text.encode()).hexdigest()
                    == items[i]["prompt_sha256"]
                )
            ids = tk.encode(text, add_special_tokens=False).ids
            if runner.bos is not None:
                ids = [runner.bos] + ids
            limit = (
                6
                if j < 0
                else 17
                if phase == "check"
                else 256
                if phase == "solutions"
                else 24
            )
            runner.seed(i, len(ids) + limit + 2)
            row = dict(
                id=i,
                engine_sha256=version,
                gpu_uuid=gpu_uuid,
                model=name,
                phase=phase,
                prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                arms={},
            )
            forced = None
            if phase == "regression":
                serial = runner.stream(T, len(ids), len(ids) + limit + 2)
                tokens = [serial.step(ids, last=True)[0]]
                for _ in range(1, limit):
                    tokens.append(serial.step(tokens[-1:])[0])
                row["serial"] = tokens
                del serial
            if phase == "check":
                forced = tk.encode(
                    " " + data[i]["answer"], add_special_tokens=False
                ).ids[:limit]
                serial = runner.stream(T, len(ids), len(ids) + limit + 2)
                first = serial.step(ids, last=True)[0]
                row.update(
                    forced=forced,
                    serial=[serial.step([x])[0] for x in forced[:-1]],
                    first=first,
                )
                del serial
            k = max(j, 0) % len(modes)
            for mode in modes[k:] + modes[:k]:
                stop = (
                    (lambda out: stop_reason(tk, out, eos))
                    if phase == "solutions"
                    else (lambda out: None)
                )
                if mode in ("serial", "nonpipe"):
                    spec = mode == "nonpipe"
                    res = (
                        solve(runner, ids, T, nonpipe, spec, stop, limit)
                        if phase == "solutions"
                        else run_arm(runner, ids, T, nonpipe, spec, limit)
                    )
                else:
                    d = mode if isinstance(mode, int) else selected
                    start = now()
                    engine = wave(runner, ids, T, d, len(ids) + limit + 2)
                    with (
                        engine.decode_context()
                        if hasattr(engine, "decode_context")
                        else nullcontext()
                    ):
                        ready = now()
                        res = decode_wavefront(
                            engine, engine.first, T, d, limit, stop, forced
                        )
                        end = now()
                    res.update(
                        decode_s=end - ready,
                        prefill_s=ready - start,
                        seconds=end - start,
                        draft=d,
                    )
                    if phase == "check":
                        assert engine.first == row["first"]
                    else:
                        del res["predictions"]
                    del engine
                row["arms"][str(mode)] = res
            if j >= 0:
                with path.open("a") as f:
                    print(json.dumps(row), file=f)
                print(phase, i, flush=True)

        if phase in ("check", "regression"):
            validate(phase)


if __name__ == "__main__":
    main()
