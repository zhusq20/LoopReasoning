# Reusing Inkling serving buffers

The model has read the question and all committed output. A normal step runs every recurrent pass and takes the highest-probability next token. The speculative path also processes a guessed following token; full-depth verification decides whether that guess survives. A token is a text fragment processed by the model, sometimes a digit or part of a word.

## What changes

`ContinuousBatch.ink_buffer` creates the final attention input directly with one entry per query head. `_pack_ink` gathers each original KV head into its query-head replicas while positioning the request history. No compact packed history is retained beside a separately expanded copy. Only the first replica publishes the current KV head back to persistent history, avoiding duplicate concurrent writes.

`VisitCache.update` writes the verifier directly into the first B rows and the draft directly into the second B rows of that final buffer. Explicit side and row strides allow the two launches to target disjoint slices. The launches remain ordered because a draft can need the verifier's newly published shared history. The same packing optimization applies to ordinary and speculative decoding, with or without KV sharing.

The final attention tensor lives only through its consumer. During CUDA Graph capture, the allocator can reuse its storage for later attention and expert workspaces. Graph replay reuses the captured addresses without new allocations. A first implementation that kept a large permanently live scratch tensor was rejected: it removed concatenations but prevented useful workspace reuse and barely changed peak allocated memory. The superseded trial is archived separately.

`ink_attention_context` temporarily tells each attention layer that the supplied heads are already expanded, so the released eager attention skips its redundant `repeat_kv`. It restores the previous counts on exit, including exceptions and nested contexts. Prompt admission retains the original release cache behavior. All attention matrix shapes, BF16 intermediates, positional biases, sinks, softmax and matrix multiplication operations remain unchanged.

`VisitCache.update_conv_state` gathers directly into one reusable convolution workspace. Per-pass ring histories remain independent and support committed and speculative positions, repairs and request replacement. All consumers and overwrites run in sequence on the serving stream. These workspaces are private to each serving instance.

## Required computation versus implementation workspace

For fixed Inkling, the current schedule executes 48 layer-row visits per request per ordinary tick and 54 per speculative tick. For variable Inkling the counts are 72 and 78. Both schedules compute two suffix/output-head rows during speculation, and a failed guess needs repair. The rewrite does not remove or approximate those computations.

Per-pass prompt KV, selected generated-history KV, loop messages, and convolution histories retain their original semantics. Some information must survive to produce the same result without recomputation, but this does not imply that the present representation is memory-optimal. Per-visit dense packing, concatenating two full packed histories, and retaining distinct temporary allocations are implementation choices rather than algorithmic requirements. The remaining measured workspace difference is not an algorithmic lower bound.

The optimized path still materializes a dense history with replicated query-head inputs because the released eager attention consumer is preserved. Eliminating that representation would require changing the attention consumer as well. This experiment removes redundant intermediates while retaining the original attention arithmetic; it does not establish the minimum possible workspace.

With 448 prompt slots, 256 output slots, eight KV heads, 24 query heads and head dimension 128, the released eager attention's compact plus expanded KV inputs require 11 MiB per ordinary request, or 22 MiB per speculative request when both positions are live. Direct packing requires only the final expanded inputs: 8.25 and 16.5 MiB respectively. This removes 2.75 and 5.5 MiB per request from that phase. The graph allocator may reuse this storage during other phases, so total serving peak memory must be measured rather than inferred by adding these numbers. Shared generated-KV storage still saves 24 MiB per request for fixed Inkling and 48 MiB for variable Inkling.

## Exact checks

`check_inkling_buffers.py` checks explicit KV assembly and donor-bank writes, mixed ages, strided inputs, CUDA Graph replay, and convolution-ring wraparound. The released weights are separately run through the archived and optimized implementations. All four methods must reproduce every token, hit flag, and admission in 100 ticks with three slots, forced wrong guesses, staggered replacement and cap-triggered recycling. Both checkpoints passed.

Measurements use the immutable source hashes in `validation.json` and each environment record. During the final run, separate work added a conditional 64-bit offset path to the workspace kernel for buffers beyond the signed 32-bit element range. This condition is false for every recorded trial here. Offline compilation of 16 specializations at the experiment's actual head and history dimensions produces identical normalized PTX before and after that follow-up, including paired inputs and both publication modes; see [workspace equivalence](workspace_offset_equivalence.json). The frozen measurement sources and their validation hashes are retained unchanged.

## Reproduction

The original protocol, measurement policy and budgets are frozen in this directory. Original physical GPU assignments are retained except for fixed Inkling at 67 GiB, reassigned to an exclusive GPU of the same type after an unrelated resident service occupied the original card; see experiment.json. All four methods at each budget share a physical GPU. The archived three implementation files are in `before/`. New benchmark source snapshots are content-addressed under `sources/`. The fixed-original-concurrency diagnostics live under `matched_original/`; those selection files are intentionally inherited, while the measurements are new.

```bash
PYTHONPATH=study:vllm-rlt /tmp/lr-supp/e1/bin/python study/run_peak_serving.py \
  --out study/results/serving_budget/inkling_kv_optimized_v2 \
  --gpus 0,4,5,7 --primary-only --models inkling-2-mini tml-d24-varloop-research
CUDA_VISIBLE_DEVICES=5 PYTHONPATH=study:vllm-rlt /tmp/lr-supp/e1/bin/python \
  study/bench_peak_serving.py inkling-2-mini /tmp/lr-supp/models/inkling-2-mini 59 \
  --profile --out study/results/serving_budget/inkling_kv_optimized_v2/matched_original
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=study:vllm-rlt /tmp/lr-supp/e1/bin/python \
  study/bench_peak_serving.py tml-d24-varloop-research /tmp/lr-supp/models/tml-d24-varloop-research 61 \
  --profile --out study/results/serving_budget/inkling_kv_optimized_v2/matched_original
PYTHONPATH=study:vllm-rlt /tmp/lr-supp/e1/bin/python study/score_inkling_buffer_optimization.py
```

The batch search, 512-question held-out evaluation and 256-token primary cap are preserved. The rerun covers all 24 primary points plus the original matched-concurrency diagnostics; this scope was recorded before any formal confirmation. Memory budgets include weights and workspace; they are not KV-only allowances. Original results remain in the neighboring `model_budgets/` directory. Do not infer optimized throughput from the tensor-size calculation; use the completed serving measurements.

These commands resume the archived experiment. For a fresh rerun, retain the frozen protocol, repeat policy and budget plans, rerun the correctness checks, and copy the original selections into the matched-concurrency diagnostic directory. Do not regenerate the budgets from an optimized pilot: that would change the comparison. Queue and completion helpers used on this host are archived in orchestration/.

Full Chrome operator traces are archived losslessly in Git as adjacent `operators-*.trace.json.gz` files. Run `gzip -dk PATH.trace.json.gz` to restore a trace while retaining its archive. The uncompressed `operators-*.trace.json` files remain available locally and are ignored by Git. The [archive manifest](../trace_archives.csv) records original paths, byte counts and SHA-256 checksums of the uncompressed contents. The adjacent `operators-*.json` files retain the operator counts, shapes, GPU times, layer scopes and exclusivity records used in the report.
