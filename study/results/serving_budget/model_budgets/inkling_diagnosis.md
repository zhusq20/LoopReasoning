# Why the combined Inkling path can lose throughput

This page records the implementation **before temporary-buffer optimization**. Its measurements are retained as the baseline. The [optimized rerun](../inkling_kv_optimized_v2/README.md) repeats all four methods at the original three budgets per Inkling checkpoint and separately compares memory and execution at the original matched concurrency. See the [implementation notes](../inkling_kv_optimized_v2/IMPLEMENTATION.md) for which copies were removed and which speculative computations remain.

Removing the former 48-request ceiling does not make the combined path consistently fastest. The measurements identify two costs: speculation can add execution and repair work at a fixed concurrency, and its extra non-KV workspace can reduce the concurrency that fits the same budget. The balance differs between the two released checkpoints. The table below separates these effects at the middle memory budget; the matched-concurrency runs are separate instrumented windows, so they are not an exact additive decomposition of the primary throughput gap.

| Checkpoint | Budget (GiB) | Primary shared → both (token/s) | Selected shared → both concurrency | Matched concurrency | Matched shared → both (token/s) | Extra non-KV peak (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| Inkling fixed | 59 | 378.9 → 343.5 | 63 → 56 | 56 | 393.2 → 374.0 | +1.436 |
| Inkling variable | 61 | 284.7 → 268.1 | 61 → 52 | 52 | 303.6 → 307.0 | +1.578 |

For fixed Inkling, the combined path is slower even at the same larger concurrency, and its smaller budget-feasible concurrency adds a second constraint. For variable Inkling, the larger matched-concurrency comparison is close, while the combined path fits fewer requests; its small execution benefit does not survive the independent memory-constrained selection. These are measurements of the present implementation, not a claim that the two techniques cannot be made complementary. Each primary operating point has one evaluation window after the runtime reduction; small differences should not be treated as repeat-stable wins.

The comparisons below hold concurrency fixed and partition observed time per emitted output token. The primary throughput figure independently tunes each method under its memory budget. These two comparisons answer different questions: execution cost at the same batch size, and the best measured deployment throughput at the same memory allowance.

## Inkling fixed

The checkpoint executes 6 prefix layers, a 12-layer recurrent block visited 3 times, and 6 suffix layers. The draft stops after pass 2. Baseline schedules 48 layer-row visits per request per tick. The speculative schedule executes 54, because both the verified state and the draft pass through the suffix, and it evaluates two output-head rows. It reduces serial layer stages from 48 to 36 by packing verifier and draft rows together. It therefore trades fewer serial stages for more total work; these counts alone do not predict the measured time.

| Budget (GiB) | Method | Largest short-stream feasible concurrency | Selected concurrency | Confirmed token/s |
|---:|---|---:|---:|---:|
| 56 | Baseline | 37 | 37 | 321.3 |
| 56 | Spec decoding | 31 | 31 | 266.9 |
| 56 | KV sharing | 43 | 43 | 343.3 |
| 56 | Both | 36 | 36 | 306.1 |
| 59 | Baseline | 56 | 56 | 361.9 |
| 59 | Spec decoding | 48 | 42 | 298.7 |
| 59 | KV sharing | 68 | 63 | 378.9 |
| 59 | Both | 56 | 56 | 343.5 |
| 67 | Baseline | 111 | 111 | 445.2 |
| 67 | Spec decoding | 95 | 95 | 374.2 |
| 67 | KV sharing | 134 | 117 | 473.4 |
| 67 | Both | 109 | 109 | 403.8 |

At **8 concurrent requests**, shared KV delivered 153.9 output tokens/s and the combined path delivered 148.1 (0.962×). The CUDA graph took 45.690 versus 44.913 ms per tick. The combined path committed 0.947 output tokens per row per tick; 5.3% of row-ticks produced no committed token, including admission setup and repair after rejected guesses. Its acceptance rate was 94.91%. GPU graph time per committed decode token was 5.7113 versus 5.9264 ms. The combined-minus-shared changes in total time per delivered token were +0.0433 ms for prompt admission, +0.2127 ms for decode and transfer, and +0.0001 ms for host scheduling. The largest absolute phase difference was in decode replay and output transfer.

At this same concurrency, serving peak memory was 52.917 GiB for shared KV and 53.143 GiB for the combined path. Both reserved 0.844 GiB of persistent attention KV. The measured non-KV peak difference was +0.227 GiB. This includes graph pools, activations, recurrent state and allocator effects; it is not a tensor-by-tensor attribution. The serving peak excludes checkpoint loading, which can otherwise conceal execution workspace differences at small concurrency.

At **56 concurrent requests**, shared KV delivered 393.2 output tokens/s and the combined path delivered 374.0 (0.951×). The CUDA graph took 97.615 versus 102.096 ms per tick. The combined path committed 0.945 output tokens per row per tick; 5.5% of row-ticks produced no committed token, including admission setup and repair after rejected guesses. Its acceptance rate was 94.52%. GPU graph time per committed decode token was 1.7431 versus 1.9294 ms. The combined-minus-shared changes in total time per delivered token were -0.0553 ms for prompt admission, +0.1863 ms for decode and transfer, and -0.0001 ms for host scheduling. The largest absolute phase difference was in decode replay and output transfer.

At this same concurrency, serving peak memory was 57.364 GiB for shared KV and 58.800 GiB for the combined path. Both reserved 5.906 GiB of persistent attention KV. The measured non-KV peak difference was +1.436 GiB. This includes graph pools, activations, recurrent state and allocator effects; it is not a tensor-by-tensor attribution. The serving peak excludes checkpoint loading, which can otherwise conceal execution workspace differences at small concurrency.

At 56 requests, switching from full to shared history saves 1.312 GiB of persistent attention KV (24 MiB per request). Adding speculation to shared KV costs 1.436 GiB of measured non-KV peak memory, about 109% of that storage saving. This shows why the combined path retains much less of sharing's capacity benefit. These are two memory components; their difference is not an exact full-versus-combined peak estimate because the other workspaces can also differ.

Layer hooks also group GPU kernel time by the actual prefix, recurrent, suffix and output-head executions. Rows denote the batch dimension seen by that stage. Kernel time is attributed to non-overlapping layer scopes; CPU launch gaps are excluded.

| Method | Stage and rows | GPU time (ms / 8 ticks) | Layer or head calls |
|---|---|---:|---:|
| KV sharing | `stage/prefix/rows=8` | 40.174 | 48 |
| KV sharing | `stage/recurrent/rows=8` | 275.892 | 288 |
| KV sharing | `stage/suffix/rows=8` | 38.766 | 48 |
| KV sharing | `stage/output_head/rows=8` | 2.379 | 8 |
| Both | `stage/prefix/rows=8` | 39.800 | 48 |
| Both | `stage/recurrent/rows=16` | 125.586 | 96 |
| Both | `stage/recurrent/rows=8` | 97.880 | 96 |
| Both | `stage/suffix/rows=16` | 50.232 | 48 |
| Both | `stage/output_head/rows=16` | 2.454 | 8 |

The following separate eager diagnostic reports GPU time owned by PyTorch operators over eight ticks at the smaller matched concurrency. It starts from the first eight calibration prompts and four warm-up ticks, so its generated positions and expert routing need not match the timed evaluation streams. CUDA kernel rows are excluded from this sum to avoid counting kernels again alongside their owning operators. These measurements locate operator costs; their total is not the graph-replay throughput denominator.

| Method | Operator | GPU time (ms / 8 ticks) | Calls |
|---|---|---:|---:|
| KV sharing | `aten::_grouped_mm` | 52.221 | 384 |
| KV sharing | `aten::copy_` | 32.392 | 768 |
| KV sharing | `aten::_grouped_mm` | 31.183 | 384 |
| KV sharing | `aten::mean` | 13.408 | 2768 |
| KV sharing | `aten::cat` | 12.778 | 3776 |
| KV sharing | `aten::bmm` | 10.850 | 192 |
| KV sharing | `aten::copy_` | 8.014 | 4032 |
| KV sharing | `aten::bmm` | 6.806 | 384 |
| Both | `aten::_grouped_mm` | 26.094 | 144 |
| Both | `aten::copy_` | 23.782 | 288 |
| Both | `aten::_grouped_mm` | 20.396 | 144 |
| Both | `aten::cat` | 17.927 | 3304 |
| Both | `aten::_grouped_mm` | 15.182 | 144 |
| Both | `aten::_grouped_mm` | 12.158 | 144 |
| Both | `aten::copy_` | 12.152 | 288 |
| Both | `aten::bmm` | 10.839 | 192 |

[Raw phase timings](inkling-2-mini/59GiB/profile-summary.json)

## Inkling variable

The checkpoint executes 6 prefix layers, a 12-layer recurrent block visited 5 times, and 6 suffix layers. The draft stops after pass 3. Baseline schedules 72 layer-row visits per request per tick. The speculative schedule executes 78, because both the verified state and the draft pass through the suffix, and it evaluates two output-head rows. It reduces serial layer stages from 72 to 48 by packing verifier and draft rows together. It therefore trades fewer serial stages for more total work; these counts alone do not predict the measured time.

| Budget (GiB) | Method | Largest short-stream feasible concurrency | Selected concurrency | Confirmed token/s |
|---:|---|---:|---:|---:|
| 56 | Baseline | 24 | 24 | 182.5 |
| 56 | Spec decoding | 21 | 21 | 197.3 |
| 56 | KV sharing | 32 | 32 | 223.0 |
| 56 | Both | 27 | 27 | 225.1 |
| 61 | Baseline | 48 | 48 | 252.9 |
| 61 | Spec decoding | 41 | 41 | 249.7 |
| 61 | KV sharing | 61 | 61 | 284.7 |
| 61 | Both | 52 | 52 | 268.1 |
| 74 | Baseline | 107 | 107 | 322.6 |
| 74 | Spec decoding | 96 | 96 | 308.5 |
| 74 | KV sharing | 139 | 139 | 351.0 |
| 74 | Both | 114 | 114 | 320.5 |

At **8 concurrent requests**, shared KV delivered 100.2 output tokens/s and the combined path delivered 110.3 (1.101×). The CUDA graph took 71.310 versus 63.200 ms per tick. The combined path committed 0.983 output tokens per row per tick; 1.7% of row-ticks produced no committed token, including admission setup and repair after rejected guesses. Its acceptance rate was 98.73%. GPU graph time per committed decode token was 8.9137 versus 8.0327 ms. The combined-minus-shared changes in total time per delivered token were -0.0395 ms for prompt admission, -0.8736 ms for decode and transfer, and +0.0003 ms for host scheduling. The largest absolute phase difference was in decode replay and output transfer.

At this same concurrency, serving peak memory was 53.052 GiB for shared KV and 53.317 GiB for the combined path. Both reserved 1.172 GiB of persistent attention KV. The measured non-KV peak difference was +0.266 GiB. This includes graph pools, activations, recurrent state and allocator effects; it is not a tensor-by-tensor attribution. The serving peak excludes checkpoint loading, which can otherwise conceal execution workspace differences at small concurrency.

At **52 concurrent requests**, shared KV delivered 303.6 output tokens/s and the combined path delivered 307.0 (1.011×). The CUDA graph took 144.453 versus 139.348 ms per tick. The combined path committed 0.987 output tokens per row per tick; 1.3% of row-ticks produced no committed token, including admission setup and repair after rejected guesses. Its acceptance rate was 98.91%. GPU graph time per committed decode token was 2.7779 versus 2.7163 ms. The combined-minus-shared changes in total time per delivered token were +0.0257 ms for prompt admission, -0.0620 ms for decode and transfer, and -0.0001 ms for host scheduling. The largest absolute phase difference was in decode replay and output transfer.

At this same concurrency, serving peak memory was 59.233 GiB for shared KV and 60.811 GiB for the combined path. Both reserved 7.617 GiB of persistent attention KV. The measured non-KV peak difference was +1.578 GiB. This includes graph pools, activations, recurrent state and allocator effects; it is not a tensor-by-tensor attribution. The serving peak excludes checkpoint loading, which can otherwise conceal execution workspace differences at small concurrency.

At 52 requests, switching from full to shared history saves 2.438 GiB of persistent attention KV (48 MiB per request). Adding speculation to shared KV costs 1.578 GiB of measured non-KV peak memory, about 65% of that storage saving. This shows why the combined path retains much less of sharing's capacity benefit. These are two memory components; their difference is not an exact full-versus-combined peak estimate because the other workspaces can also differ.

Layer hooks also group GPU kernel time by the actual prefix, recurrent, suffix and output-head executions. Rows denote the batch dimension seen by that stage. Kernel time is attributed to non-overlapping layer scopes; CPU launch gaps are excluded.

| Method | Stage and rows | GPU time (ms / 8 ticks) | Layer or head calls |
|---|---|---:|---:|
| KV sharing | `stage/prefix/rows=8` | 39.758 | 48 |
| KV sharing | `stage/recurrent/rows=8` | 476.974 | 480 |
| KV sharing | `stage/suffix/rows=8` | 38.500 | 48 |
| KV sharing | `stage/output_head/rows=8` | 2.378 | 8 |
| Both | `stage/prefix/rows=8` | 39.376 | 48 |
| Both | `stage/recurrent/rows=16` | 252.750 | 192 |
| Both | `stage/recurrent/rows=8` | 99.114 | 96 |
| Both | `stage/suffix/rows=16` | 49.950 | 48 |
| Both | `stage/output_head/rows=16` | 2.448 | 8 |

The following separate eager diagnostic reports GPU time owned by PyTorch operators over eight ticks at the smaller matched concurrency. It starts from the first eight calibration prompts and four warm-up ticks, so its generated positions and expert routing need not match the timed evaluation streams. CUDA kernel rows are excluded from this sum to avoid counting kernels again alongside their owning operators. These measurements locate operator costs; their total is not the graph-replay throughput denominator.

| Method | Operator | GPU time (ms / 8 ticks) | Calls |
|---|---|---:|---:|
| KV sharing | `aten::_grouped_mm` | 79.383 | 576 |
| KV sharing | `aten::copy_` | 48.618 | 1152 |
| KV sharing | `aten::_grouped_mm` | 47.757 | 576 |
| KV sharing | `aten::mean` | 24.137 | 5072 |
| KV sharing | `aten::bmm` | 22.939 | 384 |
| KV sharing | `aten::cat` | 20.875 | 6144 |
| KV sharing | `aten::copy_` | 12.211 | 6112 |
| KV sharing | `aten::mul` | 10.977 | 5072 |
| Both | `aten::_grouped_mm` | 43.545 | 240 |
| Both | `aten::copy_` | 39.611 | 480 |
| Both | `aten::cat` | 27.554 | 4720 |
| Both | `aten::_grouped_mm` | 25.574 | 240 |
| Both | `aten::_grouped_mm` | 21.588 | 144 |
| Both | `aten::_grouped_mm` | 12.820 | 144 |
| Both | `aten::copy_` | 12.152 | 288 |
| Both | `aten::mean` | 11.668 | 1656 |

[Raw phase timings](tml-d24-varloop-research/61GiB/profile-summary.json)

## Temporary KV buffers in this implementation

Sharing persistent generated KV does not eliminate the temporary attention inputs used by speculation. Each visit first materializes a contiguous prompt-plus-generation KV buffer. When draft and verifier visits run together, the implementation then concatenates those buffers along the batch dimension. These intermediate buffers, recurrent state and graph pools contribute to the non-KV difference measured above. The code identifies a concrete source of extra storage and copies; the peak-memory difference is not a tensor-by-tensor attribution. [Per-visit packing](../../../continuous_kv_decode.py) · [Draft/verifier concatenation](../../../inkling_continuous_stages.py)

## Longer output-cap control

At each Inkling checkpoint's middle budget, all four methods are independently recalibrated with a 512-token cap on the same physical GPU. The table compares KV sharing with the combined path using the first evaluation window. The larger cap changes both reserved KV and the generated workload, so it is not an intervention on generation length alone. Actual lengths, completed requests/s and answer quality are reported in the main report and length_control.csv.

| Checkpoint | Cap (output tokens) | Shared (token/s; concurrency) | Both (token/s; concurrency) | Both / shared |
|---|---:|---:|---:|---:|
| Inkling fixed | 256 | 378.9; 63 | 343.5; 56 | 0.907× |
| Inkling fixed | 512 | 384.9; 55 | 338.4; 46 | 0.879× |
| Inkling variable | 256 | 284.7; 61 | 268.1; 52 | 0.942× |
| Inkling variable | 512 | 265.4; 50 | 256.9; 44 | 0.968× |

## Scope

The raw token-rate benchmark includes all emitted text until the frozen stop rule or output cap. Inspection of actual Inkling answers found repeated answers and notes after an initial final-answer sentence. The following accounting detects a complete answer line followed by a newline, independently of the gold answer. Text after that line is not necessarily all useless: later corrections can change the number. This analysis does not stop generation early and is not a retimed application throughput result. The 512-token control therefore tests output-cap and storage effects, not necessarily longer useful reasoning.

| Checkpoint | Cap | Budget (GiB) | Method | Output after first answer line (%) | Capped after answer line / 512 | Final number differs from first |
|---|---:|---:|---|---:|---:|---:|
| Inkling fixed | 256 | 59 | Baseline | 30.1 | 125 | 5 |
| Inkling fixed | 256 | 59 | Spec decoding | 30.8 | 128 | 6 |
| Inkling fixed | 256 | 59 | KV sharing | 30.1 | 140 | 5 |
| Inkling fixed | 256 | 59 | Both | 28.8 | 135 | 3 |
| Inkling fixed | 512 | 59 | Baseline | 47.7 | 125 | 5 |
| Inkling fixed | 512 | 59 | Spec decoding | 47.9 | 124 | 4 |
| Inkling fixed | 512 | 59 | KV sharing | 46.5 | 140 | 7 |
| Inkling fixed | 512 | 59 | Both | 43.7 | 126 | 4 |
| Inkling variable | 256 | 61 | Baseline | 53.3 | 373 | 12 |
| Inkling variable | 256 | 61 | Spec decoding | 53.9 | 374 | 15 |
| Inkling variable | 256 | 61 | KV sharing | 53.8 | 367 | 25 |
| Inkling variable | 256 | 61 | Both | 54.5 | 373 | 22 |
| Inkling variable | 512 | 61 | Baseline | 71.3 | 376 | 21 |
| Inkling variable | 512 | 61 | Spec decoding | 70.3 | 374 | 21 |
| Inkling variable | 512 | 61 | KV sharing | 70.5 | 366 | 34 |
| Inkling variable | 512 | 61 | Both | 69.9 | 359 | 25 |

[All answer-ending statistics](answer_endings.csv). Completed requests/s, actual output lengths and full-answer accuracy are retained in the main CSV alongside output tokens/s.

The measured implementation uses released Transformers Inkling layers, BF16 expert weights, grouped matrix multiplication and eager attention inside CUDA graphs. The optional causal_conv1d extension is absent; Transformers reports using its reference PyTorch fallback. It does not measure the release's native quantized serving engine. Shared generated KV reduces storage while all recurrent visits still execute. Extra concurrency helps only while it improves the measured service rate; neither shared storage nor a high proposal acceptance rate guarantees that adding speculation reduces wall time.
