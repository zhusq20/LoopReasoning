"""Compare reusable Inkling buffers with explicit history assembly and archived serving."""

import argparse
import gc
import json
import sys
from itertools import product
from pathlib import Path

import torch


@torch.inference_mode()
def kernels():
    from continuous_kv_decode import ContinuousBatch
    from inkling_continuous_stages import VisitCache

    torch.manual_seed(61207)
    checked = 0
    for shared, repeats in product((False, True), (1, 3)):
        b, h, p, g, d = 3, 2, 7, 9, 16
        # Poison unused generation positions: a wrong mask must not pass silently.
        tails = {i: tuple(torch.randn(b, h, g, d, device="cuda", dtype=torch.bfloat16)
                          for _ in range(2)) for i in range(2)}
        prefix = {i: tuple(torch.randn(b, h, p, d, device="cuda", dtype=torch.bfloat16)
                           for _ in range(2)) for i in range(2)}
        engine = ContinuousBatch.__new__(ContinuousBatch)
        engine.b, engine.width, engine.cap, engine.bucket = b, p, g, g - 1
        engine.prefix, engine.tail = prefix, tails
        engine.route = {0: 0, 1: 0 if shared else 1}
        engine.ink_pack_max_bytes = 0
        engine.ink_repeats = {0: repeats, 1: repeats}
        lower = ContinuousBatch.__new__(ContinuousBatch)
        lower.__dict__.update(engine.__dict__)
        cache = VisitCache.__new__(VisitCache)
        cache.engine = engine
        cache.visits = [(engine, 0), (lower, 1)]
        for ages in ([0, 2, 6], [7, 1, 0]):
            engine.ages = torch.tensor(ages, device="cuda")
            lower.ages = engine.ages + torch.tensor([1, 0, 1], device="cuda")
            for tensor in tails.values():
                for t in tensor:
                    t.normal_()
            original = {i: tuple(t.clone() for t in pair) for i, pair in tails.items()}
            # A strided projection, not a contiguous special case.
            kv = torch.randn(2, 2 * b, 1, h, 2 * d, device="cuda", dtype=torch.bfloat16)
            keys, values = (t.transpose(1, 2)[..., ::2] for t in kv)
            reference = []
            for lane, e in enumerate((engine, lower)):
                out = torch.zeros(2, b, h, p + g, d, device="cuda", dtype=torch.bfloat16)
                for row, age in enumerate(e.ages.tolist()):
                    for side, current in enumerate((keys, values)):
                        history = torch.cat((prefix[lane][side][row],
                                             original[engine.route[lane]][side][row, :, :age],
                                             current[lane * b + row]), dim=1)
                        out[side, row, :, -history.size(1):] = history
                        if engine.route[lane] == lane:
                            original[lane][side][row, :, age] = current[lane * b + row, :, 0]
                reference.append(out)
            expected = torch.cat(reference, dim=1).repeat_interleave(repeats, dim=2)
            actual = torch.stack(cache.update(keys, values, 0))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for idx, pair in tails.items():
                for side, tensor in enumerate(pair):
                    torch.testing.assert_close(tensor, original[idx][side], rtol=0, atol=0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = cache.update(keys, values, 0)
            pointer = captured[0].data_ptr()
            for _ in range(3):
                graph.replay()
            assert captured[0].data_ptr() == pointer
            torch.testing.assert_close(torch.stack(captured), expected, rtol=0, atol=0)
            checked += 1
    conv_cases = 0
    for channels, width in ((5, 4), (33, 3)):
        cache = VisitCache.__new__(VisitCache)
        cache.engine = engine
        cache.visits = [(engine, 0), (lower, 1)]
        cache.rings = {i: torch.randn(b, width + 2, channels, device="cuda")
                       for i in ((0, 0), (1, 0))}
        cache.conv_scratch = torch.empty(2*b*channels*(width+1), device="cuda")
        for ages in ([0, 1, 7], [12, 0, 4]):
            engine.ages.copy_(torch.tensor(ages, device="cuda"))
            lower.ages.copy_(engine.ages + torch.tensor([1, 0, 1], device="cuda"))
            values = torch.randn(2*b, 2*channels, 1, device="cuda")[:, ::2]
            expected = torch.empty(2*b, channels, width+1, device="cuda")
            rings = {k: v.clone() for k,v in cache.rings.items()}
            for lane, e in enumerate((engine, lower)):
                for row, age in enumerate(e.ages.tolist()):
                    for tap in range(width+1):
                        pos = (age + tap + 2) % (width + 2)
                        if tap == width:
                            rings[lane,0][row,pos] = values[lane*b+row,:,0]
                        expected[lane*b+row,:,tap] = rings[lane,0][row,pos]
            actual = cache.update_conv_state(values, 0, 0, width)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for key in rings:
                torch.testing.assert_close(cache.rings[key], rings[key], rtol=0, atol=0)
            conv_cases += 1
    return dict(history_cases=checked, convolution_cases=conv_cases,
                exact=True, graph_replays_per_history_case=3)


@torch.inference_mode()
def model_check(args):
    if args.legacy:
        sys.path.insert(0, str(args.legacy.resolve()))
    from bench_serving_budget import POLICY, release
    from convergence_infra_engine import InklingRunner
    from recurrent_serving import RecurrentServing
    from serving_peak_protocol import Workload, read, write

    runner = InklingRunner(args.model, args.weights)
    runner.ink_direct = args.direct
    runner.broadcast_warmup = True
    workload = Workload(args.weights, runner.bos, read(args.protocol))
    depth, donor = POLICY[args.model]
    records = {}
    for arm in ("full", "spec", "shared", "joint"):
        release()
        server = RecurrentServing(runner, workload.prompts[workload.warm], workload.warm,
                                  3, arm in ("shared", "joint"), arm in ("spec", "joint"),
                                  workload.width, 32, depth=depth, donor=donor)
        rows, lengths, admissions = [], [0]*3, []
        for tick in range(100):
            for row in range(3):
                if tick == 0 or lengths[row] >= 32 or (tick, row) in ((9, 0), (17, 1), (29, 2)):
                    item = workload.tune[(tick + row) % 12]
                    first = server.admit(row, workload.prompts[item], item)
                    lengths[row] = 1
                    admissions.append([tick, row, item, first])
            if server.speculate and tick % 7 == 3:
                server.guess[0] = 1
            tokens, hits = server.replay()
            rows.append([tokens, hits])
            for row, token in enumerate(tokens):
                lengths[row] += int(token >= 0)
        records[arm] = dict(ticks=rows, admissions=admissions,
                            peak_reserved_bytes=torch.cuda.max_memory_reserved())
        del server
        gc.collect()
    result = dict(model=args.model, legacy=bool(args.legacy), direct=args.direct, records=records)
    if args.compare:
        before = read(args.compare)
        for arm, record in records.items():
            assert record["ticks"] == before["records"][arm]["ticks"], arm
            assert record["admissions"] == before["records"][arm]["admissions"], arm
        result["exact_tokens_hits_and_admissions"] = True
    write(args.out, result)
    print(json.dumps({k:v for k,v in result.items() if k != "records"}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model")
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--protocol", type=Path, default=Path("study/results/serving_budget/model_budgets/protocol.json"))
    ap.add_argument("--legacy", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.model:
        model_check(args)
    else:
        result = kernels()
        print(json.dumps(result))
        if args.out:
            args.out.write_text(json.dumps(result, indent=2) + "\n")
