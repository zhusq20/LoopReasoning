# Reusing Inkling serving buffers

The model has read the question and all committed output. A normal step runs every recurrent pass and takes the highest-probability next token. The speculative path also processes a guessed following token; full-depth verification decides whether that guess survives. A token is a text fragment processed by the model, sometimes a digit or part of a word.

## What changes

`ContinuousBatch.ink_buffer` reserves one flat attention workspace for the maximum number of live rows, the full prompt-plus-output span, and the widest KV head geometry. Each sequential attention call views only the needed part. Persistent prompt and generated-history banks are separate. Ordinary decoding reserves B rows; speculation reserves 2B rows. The allocation is warmed before CUDA Graph capture.

`VisitCache.update` packs the verifier directly into the first B rows and the draft directly into the second B rows of this same final buffer. `_pack_ink` accepts explicit side and row strides, so a lane can write into a non-contiguous slice without another allocation or concatenation. The two launches remain ordered. In shared-history mode, the draft can depend on the verifier publishing its current key and value; a single unordered launch could race.

`VisitCache.update_conv_state` likewise gathers directly into one reusable convolution workspace. Per-pass ring histories remain independent. They support a committed position and a speculative position, including rollback and request replacement. The scratch is overwritten only after the previous consumer finishes on the same CUDA stream. It is private to each serving instance and is not a general concurrent-stream cache API.

## Required computation versus implementation workspace

For fixed Inkling, the current schedule executes 48 layer-row visits per request per ordinary tick and 54 per speculative tick. For variable Inkling the counts are 72 and 78. Both schedules compute two suffix/output-head rows during speculation, and a failed guess needs repair. The rewrite does not remove or approximate those computations.

Per-pass prompt KV, selected generated-history KV, loop messages, and convolution histories retain their original semantics. Some information must survive to produce the same result without recomputation, but this does not imply that the present representation is memory-optimal. Per-visit dense packing, concatenating two full packed histories, and retaining distinct temporary allocations are implementation choices rather than algorithmic requirements. The remaining measured workspace difference is not an algorithmic lower bound.

The new packed KV workspace contains `2 * live_rows * (prompt_width + output_cap) * max(KV_heads * head_dim)` BF16 elements. With 448 prompt slots, 256 output slots, eight KV heads and head dimension 128, it uses 2.75 MiB per ordinary request and 5.5 MiB per speculative request. The shared generated-KV saving remains 24 MiB per request for fixed Inkling and 48 MiB for variable Inkling.

## Exact checks

`check_inkling_buffers.py` checks explicit KV assembly and donor-bank writes, mixed ages, strided inputs, CUDA Graph replay, and convolution-ring wraparound. The released weights are separately run through the archived and optimized implementations. All four methods must reproduce every token, hit flag, and admission in 100 ticks with three slots, forced wrong guesses, staggered replacement and cap-triggered recycling. Both checkpoints passed.

## Reproduction

The original protocol, measurement policy, budgets, and device assignments are frozen in this directory. The archived three implementation files are in `before/`. New benchmark source snapshots are content-addressed under `sources/`. The fixed-original-concurrency diagnostics live under `matched_original/`; those selection files are intentionally inherited, while the measurements are new.

```bash
PYTHONPATH=study:vllm-rlt /tmp/lr-supp/e1/bin/python study/run_peak_serving.py \
  --out study/results/serving_budget/inkling_kv_optimized \
  --gpus 4,5,6,7 --models inkling-2-mini tml-d24-varloop-research
PYTHONPATH=study:vllm-rlt /tmp/lr-supp/e1/bin/python study/score_inkling_buffer_optimization.py
```

The batch search, 512-question held-out evaluation, 256-token primary cap and 512-token control are preserved. Memory budgets include weights and workspace; they are not KV-only allowances. Original results remain in the neighboring `model_budgets/` directory. Do not infer optimized throughput from the tensor-size calculation; use the completed serving measurements.
