# Sustained serving throughput at model specific memory budgets

The Inkling rows in this archived report precede temporary-buffer optimization. See the [optimized Inkling rerun](../inkling_kv_optimized_v2/README.md) for all four methods at the same original budgets, together with matched-concurrency memory and execution diagnostics.

Each method selects its concurrency using 256 calibration questions, then evaluates a prespecified permutation of 512 independent GSM8K questions with an always-full queue. The timed window lasts at least 60 seconds and 128 scheduler ticks. This measures saturated throughput without a latency bound. All initial requests finish before timing starts. Replacement prompts are processed afresh inside the timed window. The first full evaluation permutation supplies 512 complete answers, finishing outside the timed window when necessary.

A token is one piece of text handled by the model, sometimes a digit or part of a word. Throughput counts emitted output tokens, including the first token and emitted stop tokens. It excludes question tokens, padding and rejected guesses. Answers stop naturally at EOS or the solution delimiter, or at 256 output tokens. The additional Inkling control allows 512 output tokens. Each physical slot reserves its checkpoint's aligned prompt width and the full output cap. Raising that cap reserves additional KV even when a response ends early; actual output lengths and capped counts are reported separately. These are operating points of this fixed-slot implementation, not a paged-KV production engine.

![Throughput and concurrency](throughput_concurrency.png)

**Figure 1. Independently evaluated throughput and the best calibrated concurrency.** Each row has its own three memory budgets, selected before throughput measurements from observed fixed runtime memory and full-KV bytes per slot. The spacing adds KV allowances equivalent to 8, 32 and 96 full-KV slots above a conservative fixed bound, plus 0.75 GiB, with a maximum allowance of 120 GiB. Actual capacity is measured and can be larger when the checkpoint-loading peak exceeds the fixed serving footprint. Memory includes checkpoint-loading peaks, graph pools, temporary activations, KV and sampled external CUDA allocations. The allowance covers CUDA-visible memory; fixed driver-reserved memory outside CUDA's usable total is excluded. The chips physically contain more memory than the enforced allocator budgets. Estimates are checked against the complete measured run. To reduce runtime at the user's request, pending second and third repeats were canceled. Every primary point, including points completed before that change, uses repeat zero. Completed extra repeats remain in the raw records and confirmations CSV; the figure has no repeat-range error bars. [Recorded measurement-policy change](measurement_policy.json). Points report the best operating point found by the documented calibration search, rather than an exhaustive proof over every integer concurrency. [PDF](throughput_concurrency.pdf) · [LaTeX](throughput_concurrency.tex) · [All points](peaks.csv) · [Searches](search.csv)

## Memory points and deployed policies

Prompts retain each visit's own KV. Only generated-token history is shared; each current position still uses its own KV. The donor and draft depth are frozen across the three budgets. Speculation uses one-token lookahead with full-depth greedy verification.

| Checkpoint | Budgets (GiB) | Fixed bound (GiB) | Full KV per slot (MiB) | Shared KV per slot (MiB) | Full passes | Draft pass | KV donor pass |
|---|---|---:|---:|---:|---:|---:|---:|
| Ouro-1.4B | 9, 22, 55 | 3.94 | 528.00 | 384.00 | 4 | 2 | 2 |
| Ouro-2.6B | 16, 41, 107 | 6.64 | 1056.00 | 768.00 | 4 | 2 | 2 |
| Dory-4B | 12, 15, 25 | 9.09 | 154.00 | 134.00 | 2 | 1 | 2 |
| Huginn | 23, 63, 120 | 8.91 | 1701.56 | 1062.19 | 32 | 16 | 16 |
| Parcae-770M | 5, 10, 23 | 2.61 | 206.25 | 153.75 | 8 | 4 | 3 |
| Inkling fixed | 56, 59, 67 | 53.69 | 132.00 | 108.00 | 3 | 2 | 3 |
| Inkling variable | 56, 61, 74 | 53.69 | 198.00 | 150.00 | 5 | 3 | 3 |

The four experiment devices are NVIDIA L20X cards with 143,771 MiB reported by NVML and driver 570.148.08. Every method at one model-budget point uses the same physical card. [Hardware record](hardware.json) · [Checkpoint identities and previously verified weight digests](checkpoint_provenance.json)

## Measured operating points

Each entry is output tokens/s followed by concurrent requests in parentheses.

| Checkpoint | Budget (GiB) | Baseline | Spec decoding | KV sharing | Both |
|---|---:|---:|---:|---:|---:|
| Ouro-1.4B | 9 | 364.7 (9) | 479.1 (8) | 466.3 (12) | 634.8 (12) |
| Ouro-1.4B | 22 | 816.0 (34) | 991.6 (34) | 933.8 (46) | 1101.9 (46) |
| Ouro-1.4B | 55 | 1200.3 (98) | 1317.6 (98) | 1263.9 (134) | 1333.5 (134) |
| Ouro-2.6B | 16 | 174.2 (8) | 243.3 (8) | 219.5 (11) | 301.5 (11) |
| Ouro-2.6B | 41 | 421.4 (32) | 538.6 (32) | 477.1 (44) | 559.3 (44) |
| Ouro-2.6B | 107 | 608.3 (96) | 656.0 (96) | 644.6 (131) | 686.4 (131) |
| Dory-4B | 12 | 464.2 (18) | 549.6 (18) | 496.0 (20) | 586.8 (20) |
| Dory-4B | 15 | 706.5 (37) | 772.8 (36) | 773.3 (43) | 846.8 (43) |
| Dory-4B | 25 | 1008.2 (103) | 1022.8 (101) | 1060.0 (117) | 1070.8 (115) |
| Huginn | 23 | 117.6 (7) | 175.7 (8) | 155.3 (11) | 216.9 (12) |
| Huginn | 63 | 263.3 (32) | 313.6 (32) | 313.8 (51) | 358.6 (48) |
| Huginn | 120 | 342.2 (66) | 372.1 (61) | 377.8 (105) | 398.3 (105) |
| Parcae-770M | 5 | 537.2 (8) | 641.6 (8) | 694.6 (12) | 821.1 (12) |
| Parcae-770M | 10 | 1197.6 (34) | 1369.3 (34) | 1292.4 (45) | 1365.6 (45) |
| Parcae-770M | 23 | 1589.0 (98) | 1655.3 (98) | 1520.0 (130) | 1523.6 (130) |
| Inkling fixed | 56 | 321.3 (37) | 266.9 (31) | 343.3 (43) | 306.1 (36) |
| Inkling fixed | 59 | 361.9 (56) | 298.7 (42) | 378.9 (63) | 343.5 (56) |
| Inkling fixed | 67 | 445.2 (111) | 374.2 (95) | 473.4 (117) | 403.8 (109) |
| Inkling variable | 56 | 182.5 (24) | 197.3 (21) | 223.0 (32) | 225.1 (27) |
| Inkling variable | 61 | 252.9 (48) | 249.7 (41) | 284.7 (61) | 268.1 (52) |
| Inkling variable | 74 | 322.6 (107) | 308.5 (96) | 351.0 (139) | 320.5 (114) |

## Answer quality and output lengths

Accuracy uses all 512 evaluation questions, including capped or unparseable answers. Questions are excluded from all earlier donor-selection and serving-selection pools. Concurrency and draft acceptance are measured under each method's own KV policy; KV sharing can change answers. Close BF16 scores can also change choices across batch shapes. Every answer is scored from its actual emitted IDs. [Per-budget accuracy, capped counts and lengths](peaks.csv) · [Individual timing repeats](confirmations.csv) · [Paired gains, losses and conservative pointwise 95% intervals](paired.csv)

Separate GPU checks exercise verification, forced rejection and slot replacement against sequential decoding under the same KV policy. Both Ouro checkpoints match all checked decisions (over 1,000 per policy); Dory, Huginn, Parcae and fixed Inkling match 90/90 per speculative arm. Variable Inkling matches 89/90 with full KV and 88/90 with shared KV. Its differing choices have reference top-two score margins of 0.019–0.032, and two speculative scores are tied at BF16 precision. These checks do not establish bitwise equivalence for every serving shape; actual answer differences remain in the quality results. [Variable Inkling check and score margins](tml-d24-varloop-research/verifier_check.json)

The table averages the three budget-specific accuracies for each method. Each accuracy has denominator 512 and uses the same questions; averaging budgets does not increase the number of independent questions.

| Checkpoint | Baseline (%) | Spec decoding (%) | KV sharing (%) | Both (%) |
|---|---:|---:|---:|---:|
| Ouro-1.4B | 81.8 | 81.6 | 78.0 | 77.9 |
| Ouro-2.6B | 90.4 | 90.6 | 87.9 | 88.0 |
| Dory-4B | 89.1 | 88.9 | 87.5 | 87.4 |
| Huginn | 35.0 | 35.8 | 33.9 | 33.5 |
| Parcae-770M | 1.0 | 0.9 | 1.3 | 1.7 |
| Inkling fixed | 92.6 | 92.4 | 90.5 | 90.8 |
| Inkling variable | 91.3 | 90.7 | 90.9 | 91.1 |

Parcae's low GSM8K accuracy limits the practical interpretation of its high raw token rate. The measured answer quality is part of the comparison, and no quality-preservation claim follows from throughput alone.

## Inkling timing and the longer output control

![Inkling timing](inkling_timing.png)

**Figure 2. Time per delivered output token at matched concurrency.** Separate instrumented windows time fresh prompt admission, graph replay with output transfer, and host-side stopping and replacement work. All four methods use a common small concurrency of at most eight. The shared and combined methods are additionally compared at the smaller of their two independently selected concurrencies, to measure execution cost near their operating points. CUDA events additionally measure the decode graph itself. Repair-row fraction counts rows producing no committed token, divided by concurrency times scheduler ticks; this includes first-step setup as well as post-rejection repair. Acceptance divides accepted proposals by all proposals reaching verification. Operator traces use eager calls to recover operator names and are not substituted for graph-replay throughput. [PDF](inkling_timing.pdf) · [LaTeX](inkling_timing.tex) · [Phase timings](inkling_diagnostics.csv)

| Checkpoint | Output cap | Budget (GiB) | Method | token/s | Requests/s | Concurrency | Accuracy (%) | Mean output tokens | Capped / 512 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Inkling fixed | 256 | 59 | Baseline | 361.9 | 2.395 | 56 | 93.4 | 140.4 | 159 |
| Inkling fixed | 256 | 59 | Spec decoding | 298.7 | 2.149 | 42 | 92.2 | 141.0 | 162 |
| Inkling fixed | 256 | 59 | KV sharing | 378.9 | 2.407 | 63 | 89.8 | 151.6 | 197 |
| Inkling fixed | 256 | 59 | Both | 343.5 | 2.181 | 56 | 89.8 | 151.1 | 192 |
| Inkling fixed | 512 | 59 | Baseline | 331.3 | 1.448 | 42 | 93.2 | 219.9 | 159 |
| Inkling fixed | 512 | 59 | Spec decoding | 289.9 | 1.382 | 36 | 93.4 | 217.7 | 156 |
| Inkling fixed | 512 | 59 | KV sharing | 384.9 | 1.530 | 55 | 89.5 | 248.7 | 195 |
| Inkling fixed | 512 | 59 | Both | 338.4 | 1.299 | 46 | 90.6 | 238.0 | 181 |
| Inkling variable | 256 | 61 | Baseline | 252.9 | 0.950 | 48 | 91.2 | 226.6 | 428 |
| Inkling variable | 256 | 61 | Spec decoding | 249.7 | 1.016 | 41 | 90.8 | 224.5 | 423 |
| Inkling variable | 256 | 61 | KV sharing | 284.7 | 1.083 | 61 | 90.6 | 221.8 | 414 |
| Inkling variable | 256 | 61 | Both | 268.1 | 1.110 | 52 | 91.0 | 222.1 | 417 |
| Inkling variable | 512 | 61 | Baseline | 217.5 | 0.473 | 35 | 91.6 | 434.7 | 421 |
| Inkling variable | 512 | 61 | Spec decoding | 220.5 | 0.457 | 31 | 89.8 | 437.4 | 425 |
| Inkling variable | 512 | 61 | KV sharing | 265.4 | 0.570 | 50 | 89.6 | 428.4 | 413 |
| Inkling variable | 512 | 61 | Both | 256.9 | 0.527 | 44 | 90.8 | 424.0 | 409 |

[Measured explanation of the Inkling execution costs](inkling_diagnosis.md)

## Search and reproduction

A one-slot probe starts a geometric capacity search; allocation failures bracket the feasible boundary to within two percent or one slot. Actual continuously replenished streams validate that boundary. A geometric sweep includes one request and the historical 48-request setting when feasible. Two rounds refine neighboring points around the fastest observed calibration setting. The three fastest candidates are retimed on a second calibration permutation; pooled calibration throughput freezes the selected concurrency before evaluation. A candidate that later fails the longer evaluation stream is excluded for memory infeasibility. The next smaller eligible candidate is ranked by calibration throughput; additional smaller candidates are calibrated on both tuning orders if necessary. Its earlier evaluation orders are also rerun at the new concurrency. Failures, initial selections and fallback histories remain in raw records and the summary table. No evaluation throughput is used for selection. GPU exclusivity was initially checked at startup and through sampled external memory use. After detecting another service on the same cards, NVML ownership sampling every 0.25 seconds was added through checkpoint loading, warm-up, timing and answer completion. Known overlapping records are preserved under invalidated/ or per-point interference/ and are excluded from selection and reporting. New measurements wait for exclusive access and retry overlap cases without lowering concurrency. The primary confirmation runs methods in the same prespecified order on the same physical card. Additional repeats completed before the runtime reduction used reverse and rotated orders; those observations remain supplementary. Memory-recovery reruns retain their actual timestamps. Each model uses the released checkpoint and the same depth, donor, BF16 backend and one-token lookahead as the prior four-arm study.

Run from the repository root with the established environment:

```sh
export PYTHONPATH=study:vllm-rlt:/tmp/lr-supp/par OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
/tmp/lr-supp/e1/bin/python study/check_peak_serving_protocol.py
/tmp/lr-supp/e1/bin/python study/run_peak_serving.py --gpus 4,5,6,7
/tmp/lr-supp/e1/bin/python study/score_model_budget_serving.py --weights /tmp/lr-supp/models
```

[Frozen workload and measurement settings](protocol.json) · [Runner](../../../bench_peak_serving.py) · [Concurrency selection](../../../search_steady_serving.py) · [Queue accounting](../../../steady_serving.py). Per-point environment files record source hashes, GPU UUID, runtime and weight storage. [Completed data audit](audit.json). Prior finite-queue and preliminary uncapped results remain in their original directories.
