"""Time identical mathematical prefixes and continuations across sparse loop budgets."""

import argparse
import hashlib
import os
import random
import subprocess
import time
from pathlib import Path

import torch
import transformers
from inkling_moe_eval import (
    ARMS,
    BATCH,
    OUT,
    claim,
    generate,
    input_ids,
    load,
    pack,
    problems,
    save,
)


def unique_bytes(tensors):
    buffers = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
        for t in tensors
        if isinstance(t, torch.Tensor) and t.numel()
    }
    return sum(buffers.values())


def weight_info(model, gates):
    core = gates.layers
    return dict(
        model_parameter_bytes=unique_bytes(model.parameters()),
        model_buffer_bytes=unique_bytes(model.buffers()),
        text_parameter_bytes=unique_bytes(model.model.language_model.parameters()),
        middle_parameter_bytes=unique_bytes(
            p for layer in core for p in layer.parameters()
        ),
        middle_expert_bytes=unique_bytes(
            p for layer in core for p in layer.mlp.experts.parameters()
        ),
        physical_language_layers=len(model.model.language_model.layers),
        middle_layers=len(core),
        experts_per_layer=core[0].mlp.gate.num_experts,
        experts_per_position=core[0].mlp.gate.top_k,
    )


def tenants():
    dev = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0]
    data = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            dev,
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return [
        row.strip()
        for row in data.splitlines()
        if row.split(",")[0].strip() != str(os.getpid())
    ]


@torch.inference_mode()
def identity_check(model, tk, control, rows):
    # Check the active production route intervention against independently gathering
    # the native router's full logits in a post-forward hook (including cached steps).
    ids, mask, pos = pack(
        [input_ids(tk, r) for r in rows], model.generation_config.pad_token_id
    )
    results = {}
    for depth, anchor in ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2)):
        model.model.language_model.config.loop_num_passes = depth
        outputs = []
        for reference in (True, False):
            ref_saved, counts, handles = {}, {}, []
            if reference and anchor:

                def hook(i):
                    def post(mod, args, out):
                        counts[i] = counts.get(i, 0) + 1
                        k = counts[i]
                        if k == anchor:
                            ref_saved[i] = out[2]
                        if k > anchor:
                            idx = ref_saved[i]
                            score = mod.score_fn(out[0]).gather(1, idx)
                            return (
                                out[0],
                                (score / (score.sum(-1, keepdim=True) + 1e-20))
                                * mod.routed_scaling_factor,
                                idx,
                            )

                    return post

                handles = [
                    layer.mlp.gate.register_forward_hook(hook(i))
                    for i, layer in enumerate(control.layers)
                ]
            if not reference:
                control.install(anchor)
            z, cache = [], None
            cur, att, positions = ids, mask, pos
            try:
                for _ in range(3):
                    counts.clear()
                    ref_saved.clear()
                    control.begin(len(rows), capture=not reference)
                    out = model(
                        input_ids=cur,
                        attention_mask=att,
                        position_ids=positions,
                        cache=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    if not reference:
                        routes = control.prompt_routes(depth)
                        if anchor:
                            assert all(
                                layer[anchor - 1] == later
                                for row in routes
                                for layer in row
                                for later in layer[anchor:]
                            )
                    z.append(out.logits[:, -1].detach().clone())
                    cache = out.cache
                    cur = z[-1].argmax(-1)[:, None]
                    att = torch.cat([att, torch.ones_like(att[:, :1])], 1)
                    positions = positions[:, -1:] + 1
            finally:
                for handle in handles:
                    handle.remove()
                control.remove()
            outputs.append(torch.stack(z))
        delta = (outputs[0].float() - outputs[1].float()).abs()
        results[f"{depth}-{anchor}"] = float(delta.max())
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    return results


@torch.inference_mode()
def time_work(model, tk, ctrl, arm, rows):
    depth, anchor = ARMS[arm]
    model.model.language_model.config.loop_num_passes = depth
    texts = [input_ids(tk, r) for r in rows]
    ids, mask, pos = pack(texts, model.generation_config.pad_token_id)
    # Identical forced inputs across arms, including the same 16 cached forwards.
    # Long references provide real mathematical text for the matched workload.
    continuations = [
        tk.encode(r["solution"], add_special_tokens=False)[:16] for r in rows
    ]
    assert all(len(c) == 16 for c in continuations)
    tail = torch.tensor(continuations, device="cuda")
    ctrl.remove()
    if anchor:
        ctrl.install(anchor)
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    ctrl.begin(len(rows))
    out = model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=pos,
        use_cache=True,
        logits_to_keep=1,
    )
    torch.cuda.synchronize()
    prefilled = time.perf_counter()
    for i in range(16):
        ctrl.begin(len(rows))
        pos = pos[:, -1:] + 1
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
        out = model(
            input_ids=tail[:, i : i + 1],
            attention_mask=mask,
            position_ids=pos,
            cache=out.cache,
            use_cache=True,
            logits_to_keep=1,
        )
    torch.cuda.synchronize()
    end = time.perf_counter()
    peak = torch.cuda.max_memory_allocated()
    ctrl.begin(0)
    ctrl.remove()
    return dict(
        prefill_s=prefilled - start,
        decode_s=end - prefilled,
        total_s=end - start,
        decode_tokens_s=16 * len(rows) / (end - prefilled),
        layers_in_cache=len(out.cache.layers),
        matched_attention_kv_bytes=unique_bytes(
            tensor
            for layer in out.cache.layers
            for tensor in (layer.keys, layer.values)
        ),
        peak_allocated_bytes=peak,
        resident_start_bytes=resident,
        padded_prompt_tokens=ids.shape[1],
    )


def time_full_answers(args, model, tk, ctrl):
    rows = problems(args.data)
    ids = {r["unique_id"]: input_ids(tk, r) for r in rows}
    rows.sort(key=lambda r: (len(ids[r["unique_id"]]), r["unique_id"]))
    for arm in ARMS:
        generate(
            model,
            tk,
            ctrl,
            arm,
            [ids[r["unique_id"]] for r in rows[:BATCH]],
            capture_routes=False,
        )
    batches = list(range(len(rows) // BATCH))
    offset = args.offset % len(batches)
    for g in batches[offset:] + batches[:offset]:
        path = args.out / "full_times" / args.name / f"{g:02}.json"
        with claim(path) as owned:
            if not owned or path.exists():
                continue
            batch = rows[g * BATCH : (g + 1) * BATCH]
            names = [r["unique_id"] for r in batch]
            seqs = [ids[i] for i in names]
            arms = list(ARMS)
            random.Random(7103 + g // len(arms)).shuffle(arms)
            j = g % len(arms)
            arms = arms[j:] + arms[:j]
            measures = {}
            others = tenants()
            for arm in arms:
                items, seconds = generate(
                    model, tk, ctrl, arm, seqs, capture_routes=False
                )
                measures[arm] = dict(
                    seconds=seconds,
                    outputs=[
                        {k: x[k] for k in ("output_ids", "answer", "stop")}
                        for x in items
                    ],
                )
            save(
                path,
                dict(
                    model=args.name,
                    batch=g,
                    ids=names,
                    gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                    gpu_name=torch.cuda.get_device_name(),
                    other_gpu_processes_before=others,
                    other_gpu_processes_after=tenants(),
                    arm_order=arms,
                    arms=measures,
                ),
            )
            print(
                args.name,
                g,
                [(a, round(v["seconds"], 2)) for a, v in measures.items()],
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--name", required=True, choices=["fixed", "variable"])
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--groups", type=int, default=10)
    p.add_argument("--full-answers", action="store_true")
    p.add_argument("--offset", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(1)
    tk, model, ctrl = load(args.weights, args.name)
    if args.full_answers:
        time_full_answers(args, model, tk, ctrl)
        return
    ordered = sorted(
        problems(args.data),
        key=lambda r: hashlib.sha256(
            ("moe-matched-cost-v1/" + r["unique_id"]).encode()
        ).digest(),
    )
    rows = [
        r
        for r in ordered
        if len(tk.encode(r["solution"], add_special_tokens=False)) >= 16
    ]
    audit = identity_check(model, tk, ctrl, rows[:2])
    torch.cuda.empty_cache()
    dest = args.out / "timing" / args.name
    save(
        dest / "runtime.json",
        dict(
            gpu=torch.cuda.get_device_name(),
            gpu_index=os.environ["CUDA_VISIBLE_DEVICES"],
            torch=torch.__version__,
            transformers=transformers.__version__,
            cuda=torch.version.cuda,
            kernel="HF eager attention, BF16 grouped_mm",
            logit_max_abs_error=audit,
            **weight_info(model, ctrl),
        ),
    )
    for batch in (1, 8):
        for arm in ARMS:
            time_work(model, tk, ctrl, arm, rows[:batch])
        for group in range(args.groups):
            # Same items for all arms; one randomized ordering per five groups,
            # rotated to give each arm each timing position once.
            arm_order = list(ARMS)
            random.Random(6321 + batch + group // 5).shuffle(arm_order)
            start = group % len(arm_order)
            arm_order = arm_order[start:] + arm_order[:start]
            selected = rows[8 + group * 8 : 8 + group * 8 + batch]
            path = dest / f"b{batch}-g{group:02}.json"
            if path.exists():
                continue
            others = tenants()
            timings = {}
            for arm in arm_order:
                timings[arm] = time_work(model, tk, ctrl, arm, selected)
            save(
                path,
                dict(
                    batch=batch,
                    group=group,
                    ids=[r["unique_id"] for r in selected],
                    arm_order=arm_order,
                    other_gpu_processes_before=others,
                    other_gpu_processes_after=tenants(),
                    arms=timings,
                ),
            )
            print(
                args.name,
                batch,
                group,
                {k: round(v["total_s"], 3) for k, v in timings.items()},
                flush=True,
            )


if __name__ == "__main__":
    main()
