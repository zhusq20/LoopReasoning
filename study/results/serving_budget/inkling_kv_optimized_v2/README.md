# Inkling temporary-buffer optimization

The measurements separate removable implementation costs from the extra work in this speculative schedule. Direct packing removes intermediate copies without changing model arithmetic. Speculation still schedules 54 rather than 48 layer-row visits per fixed-depth request per tick, and 78 rather than 72 for variable depth; both checkpoints also evaluate two output-head rows, and rejected guesses need repair.

At the original matched concurrency of 56, Inkling fixed's combined path changes from 58.800 to 58.526 GiB of serving peak memory and from 102.1 to 90.3 ms per graph tick. Its extra non-KV peak relative to KV sharing alone changes from 1.436 to 1.314 GiB. Persistent KV is unchanged; generated-history sharing still saves 1.312 GiB at this concurrency. These are separate memory components, not an exact subtraction of the full and combined paths' total peaks. The remaining difference includes both live algorithm state and other implementation workspace.

At the original matched concurrency of 52, Inkling variable's combined path changes from 60.811 to 60.516 GiB of serving peak memory and from 139.3 to 117.7 ms per graph tick. Its extra non-KV peak relative to KV sharing alone changes from 1.578 to 1.391 GiB. Persistent KV is unchanged; generated-history sharing still saves 2.438 GiB at this concurrency. These are separate memory components, not an exact subtraction of the full and combined paths' total peaks. The remaining difference includes both live algorithm state and other implementation workspace.

The optimization preserves the model computations and the verifier-before-draft publication order. It directly packs both visits into the attention input with one copy per query head, removing the separate compact buffers, batch concatenation and subsequent grouped-query head expansion. The resulting tensor is local to each attention call; the CUDA Graph pool reuses its storage for later layers and MLP workspaces, with no allocation during replay. Convolution gathers write directly into a reusable final batch buffer. Persistent prompt KV, generated KV, recurrent messages, and per-pass convolution history keep their original meaning.

The frozen protocol uses 256 calibration questions and 512 independent evaluation questions and the original three total-memory budgets per checkpoint. All four methods at a budget use the same exclusive NVIDIA L20X. Original physical GPUs are retained except for fixed Inkling at 67 GiB, reassigned to another L20X because the original card was occupied by an unrelated resident service; treat its before/after timing comparison accordingly. The middle-budget matched-concurrency diagnostics retain the original physical GPUs. Every method repeats concurrency selection. The timed queue stays full, includes replacement prompt processing, and runs for at least 60 seconds and 128 ticks. Each primary point has one confirmation window. Output token counts include emitted stopping tokens and exclude prompts, padding, and rejected guesses. A token is a text fragment handled by the model, sometimes a digit or part of a word.

## Same-budget results

Concurrency below is selected by calibration throughput. It can be smaller than the largest tested feasible setting, whose before/after values are retained separately in before_after.csv. Small differences in these single confirmation windows do not establish a stable ranking.

| Checkpoint | Budget (GiB) | Method | Before → after concurrency | Before → after output tokens/s | Ratio | Correct / 512 after |
|---|---:|---|---:|---:|---:|---:|
| Inkling fixed | 56 | Baseline | 37 → 37 | 321.3 → 325.8 | 1.014× | 475 |
| Inkling fixed | 56 | Spec decoding | 31 → 32 | 266.9 → 307.8 | 1.153× | 472 |
| Inkling fixed | 56 | KV sharing | 43 → 44 | 343.3 → 368.7 | 1.074× | 460 |
| Inkling fixed | 56 | Spec + KV sharing | 36 → 37 | 306.1 → 335.3 | 1.095× | 474 |
| Inkling fixed | 59 | Baseline | 56 → 57 | 361.9 → 379.9 | 1.050× | 478 |
| Inkling fixed | 59 | Spec decoding | 42 → 50 | 298.7 → 350.3 | 1.173× | 472 |
| Inkling fixed | 59 | KV sharing | 63 → 63 | 378.9 → 400.1 | 1.056× | 460 |
| Inkling fixed | 59 | Spec + KV sharing | 56 → 58 | 343.5 → 379.0 | 1.103× | 460 |
| Inkling fixed | 67 | Baseline | 111 → 113 | 445.2 → 459.6 | 1.032× | 470 |
| Inkling fixed | 67 | Spec decoding | 95 → 98 | 374.2 → 419.8 | 1.122× | 473 |
| Inkling fixed | 67 | KV sharing | 117 → 119 | 473.4 → 504.7 | 1.066× | 470 |
| Inkling fixed | 67 | Spec + KV sharing | 109 → 98 | 403.8 → 431.7 | 1.069× | 470 |
| Inkling variable | 56 | Baseline | 24 → 24 | 182.5 → 188.1 | 1.031× | 471 |
| Inkling variable | 56 | Spec decoding | 21 → 22 | 197.3 → 207.8 | 1.054× | 465 |
| Inkling variable | 56 | KV sharing | 32 → 32 | 223.0 → 232.0 | 1.041× | 464 |
| Inkling variable | 56 | Spec + KV sharing | 27 → 28 | 225.1 → 238.2 | 1.058× | 469 |
| Inkling variable | 61 | Baseline | 48 → 48 | 252.9 → 272.9 | 1.079× | 467 |
| Inkling variable | 61 | Spec decoding | 41 → 43 | 249.7 → 277.4 | 1.111× | 465 |
| Inkling variable | 61 | KV sharing | 61 → 59 | 284.7 → 293.6 | 1.031× | 465 |
| Inkling variable | 61 | Spec + KV sharing | 52 → 53 | 268.1 → 297.6 | 1.110× | 466 |
| Inkling variable | 74 | Baseline | 107 → 110 | 322.6 → 364.2 | 1.129× | 465 |
| Inkling variable | 74 | Spec decoding | 96 → 97 | 308.5 → 362.8 | 1.176× | 466 |
| Inkling variable | 74 | KV sharing | 139 → 141 | 351.0 → 387.6 | 1.104× | 468 |
| Inkling variable | 74 | Spec + KV sharing | 114 → 105 | 320.5 → 368.8 | 1.150× | 472 |

## Original matched-concurrency diagnostic

These separate instrumented windows preserve the original matched batch sizes. Serving peaks exclude loading; all persistent KV bytes are unchanged at the same batch size. Their time breakdown is not an additive decomposition of the independently retuned primary results.

| Checkpoint | Method | Batch | Before → after serving peak (GiB) | Saved (GiB) | Before → after graph time (ms/tick) |
|---|---|---:|---:|---:|---:|
| Inkling fixed | Baseline | 8 | 52.917 → 52.893 | 0.023 | 45.518 → 44.241 |
| Inkling fixed | Spec decoding | 8 | 53.143 → 53.100 | 0.043 | 41.537 → 39.061 |
| Inkling fixed | KV sharing | 8 | 52.917 → 52.893 | 0.023 | 45.690 → 44.406 |
| Inkling fixed | Spec + KV sharing | 8 | 53.143 → 53.100 | 0.043 | 44.913 → 42.378 |
| Inkling fixed | KV sharing | 56 | 57.364 → 57.212 | 0.152 | 97.615 → 94.063 |
| Inkling fixed | Spec + KV sharing | 56 | 58.800 → 58.526 | 0.273 | 102.096 → 90.303 |
| Inkling variable | Baseline | 8 | 53.052 → 53.024 | 0.027 | 71.487 → 69.572 |
| Inkling variable | Spec decoding | 8 | 53.317 → 53.268 | 0.049 | 58.773 → 54.862 |
| Inkling variable | KV sharing | 8 | 53.052 → 53.024 | 0.027 | 71.310 → 69.400 |
| Inkling variable | Spec + KV sharing | 8 | 53.317 → 53.268 | 0.049 | 63.200 → 59.212 |
| Inkling variable | KV sharing | 52 | 59.233 → 59.126 | 0.107 | 144.453 → 133.812 |
| Inkling variable | Spec + KV sharing | 52 | 60.811 → 60.516 | 0.295 | 139.348 → 117.651 |

## Operator evidence

The combined path's eager diagnostic uses eight ticks at batch eight. These totals include all concatenate and copy operators, including unrelated operations that remain. They are separate from the graph-replay throughput denominator.

| Checkpoint | Before → after concatenate calls | Before → after concatenate GPU time (ms) | Before → after copy GPU time (ms) |
|---|---:|---:|---:|
| Inkling fixed | 3304 → 2440 | 17.93 → 8.02 | 67.60 → 31.76 |
| Inkling variable | 4720 → 3280 | 27.55 → 10.96 | 94.11 → 42.22 |

## Validation and limits

Both checkpoints reproduce every old output, guess hit/miss flag, and slot-admission result across four methods, three simultaneous slots and 100 ticks per method. The check forces wrong guesses, replaces requests at different ticks, and recycles slots at the output cap. Synthetic buffer checks compare exact KV contents and donor-bank updates against explicit assembly, including mixed ages, strided projections and CUDA Graph replay. Convolution ring checks include wraparound and mixed ages.

At deployment size, the 5 operating points with unchanged selected concurrency reproduce 2,560/2,560 archived complete answers token for token, including their stopping reason; see deployment_output_check.json. Retuning concurrency changes BF16 matrix shapes and request grouping, so complete freely generated answers need not remain identical across operating points. Accuracy, actual lengths, capped answers and requests/s are retained in peaks.csv. These measurements use the existing BF16 Transformers implementation with eager attention and grouped expert matrix multiplication, not the native quantized release engine.

Speculation still computes extra suffix and output-head rows and maintains a second live position. Rejected guesses still require repair. The optimized path still materializes dense, query-head-expanded histories for the unchanged eager attention consumer. The measured residual difference includes these effects and remaining implementation workspace; it is not a lower bound required by the algorithm.

[Implementation and reproduction](IMPLEMENTATION.md) · [Exact checks](validation.json) · [Full measurements](peaks.csv) · [Before/after comparison](before_after.csv) · [Matched memory](matched_memory.csv) · [Concatenation and copy operators](concatenation.csv) · [Audit](audit.json) · [Figure](optimized_serving.pdf) · [LaTeX](optimized_serving.tex)

The operator diagnostic sums all aten::cat and aten::copy_ operators across eight eager ticks at batch eight; it is not restricted to KV and is separate from the graph-replay throughput denominator. This rerun covers the 24 primary operating points with the original 256-token output cap.
