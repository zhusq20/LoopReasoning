# Pipeline decoding results

Each model reads the question and worked examples, then predicts the next token, a piece of text that may be a digit or part of a word. Each step chooses the most probable token. Held-out arms feed back their own generated text. [Methods, caption and reproduction commands](README.md)

## E1. Batched pipeline decoding on seven checkpoints

At every candidate depth the packed pipeline matched the incremental serial top choice at all 16 positions in each of eight reference solutions, giving 3,712/3,712 agreements. At loop 1 both Inkling checkpoints also reproduced four complete 24-token serial generations, covering 184 post-prefill choices and eight first tokens. The earlier grouped control diverged at the first post-prefill choice on GSM8K item 224 for Inkling-F. The new decoder and the serial arm both chose token ID 149998 there. These four items were previously examined for numerical debugging and are part of the 32-question GSM8K short benchmark. All seven replay gates and both regression gates passed before calibration or held-out timing. [Per-question checks and traces](e1/)

The 16 calibration questions use post-prefill decode time. Huginn uses the specified fourth loop, and both Inkling checkpoints use their specified first loop. The other four models use their new calibration winner. The fastest calibration depth for Huginn was loop 6. Both Inkling calibration winners were loop 1. All 560 serial traces reproduce the earlier token IDs. The final pipeline reproduces all 560 complete serial sequences, covering 24,966 post-prefill generated positions. Ratios above 1 indicate faster decoding. Intervals resample whole paired questions 5,000 times. [Depth policy](depth_policy.json) · [Full E1 estimates](e1.csv)

![Pipeline and non-pipeline decode speedup relative to serial on GSM8K and MATH-500](figure9c.png)

### GPU decode time and agreement on short outputs

**GSM8K** · 32 questions, 24 output tokens per question. The first prediction follows prefill. The other 23 are timed.

| Model | Pipeline d/T | Pipeline speedup (×) | Non-pipeline speedup (×) | Accepted / verified proposals | Pipeline γ | Entire serial sequences | Serial position matches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Parcae 770M | 2/8 | 1.08 [1.03, 1.13] | 1.27 [1.24, 1.30] | 612/704 (86.9%) | 2.66 | 32/32 | 100.0% |
| Huginn | 4/32 | 1.46 [1.34, 1.59] | 1.39 [1.34, 1.43] | 516/704 (73.3%) | 2.59 | 32/32 | 100.0% |
| Dory 4B | 1/2 | 0.98 [0.97, 0.99] | 1.04 [1.02, 1.05] | 682/704 (96.9%) | 1.86 | 32/32 | 100.0% |
| Ouro 1.4B | 1/4 | 1.94 [1.87, 2.03] | 1.38 [1.35, 1.41] | 606/704 (86.1%) | 2.61 | 32/32 | 100.0% |
| Ouro 2.6B | 1/4 | 2.22 [2.13, 2.31] | 1.41 [1.39, 1.44] | 647/704 (91.9%) | 2.94 | 32/32 | 100.0% |
| Inkling-F | 1/3 | 1.06 [1.03, 1.09] | 1.19 [1.16, 1.22] | 537/704 (76.3%) | 1.95 | 32/32 | 100.0% |
| Inkling-V | 1/5 | 1.60 [1.54, 1.66] | 1.46 [1.44, 1.48] | 657/704 (93.3%) | 3.50 | 32/32 | 100.0% |

**MATH-500** · 32 questions, 24 output tokens per question. The first prediction follows prefill. The other 23 are timed.

| Model | Pipeline d/T | Pipeline speedup (×) | Non-pipeline speedup (×) | Accepted / verified proposals | Pipeline γ | Entire serial sequences | Serial position matches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Parcae 770M | 2/8 | 1.12 [1.08, 1.17] | 1.29 [1.26, 1.32] | 635/704 (90.2%) | 2.83 | 32/32 | 100.0% |
| Huginn | 4/32 | 1.68 [1.53, 1.85] | 1.41 [1.38, 1.45] | 565/704 (80.3%) | 3.05 | 32/32 | 100.0% |
| Dory 4B | 1/2 | 0.96 [0.95, 0.97] | 1.01 [1.00, 1.03] | 671/704 (95.3%) | 1.84 | 32/32 | 100.0% |
| Ouro 1.4B | 1/4 | 2.02 [1.92, 2.13] | 1.39 [1.36, 1.42] | 622/704 (88.4%) | 2.73 | 32/32 | 100.0% |
| Ouro 2.6B | 1/4 | 1.96 [1.86, 2.06] | 1.35 [1.33, 1.37] | 597/704 (84.8%) | 2.55 | 32/32 | 100.0% |
| Inkling-F | 1/3 | 1.10 [1.06, 1.13] | 1.23 [1.21, 1.26] | 568/704 (80.7%) | 2.06 | 32/32 | 100.0% |
| Inkling-V | 1/5 | 1.64 [1.58, 1.71] | 1.48 [1.46, 1.50] | 663/704 (94.2%) | 3.58 | 32/32 | 100.0% |

Dory runs two full loops and drafts at loop 1. Its sequential-step ceiling is 2×. The gray ticks in the figure give the ceiling for each model and depth. [Figure PDF](figure9c.pdf) · [LaTeX](figure9c.tex)

### Full GSM8K solutions and long-output stability

| Model | Output tokens, serial / pipeline | Decode-time speedup (×) | Throughput ratio (×) | Accepted / verified | γ | Entire serial sequences | Serial position matches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Parcae 770M | 2,056 / 2,056 | 1.23 [1.16, 1.27] | 1.23 [1.16, 1.27] | 94.4% | 3.36 | 16/16 | 100.0% |
| Huginn | 1,536 / 1,536 | 1.46 [1.34, 1.58] | 1.46 [1.34, 1.58] | 74.7% | 2.81 | 16/16 | 100.0% |
| Dory 4B | 1,781 / 1,781 | 0.99 [0.99, 1.00] | 0.99 [0.99, 1.00] | 97.7% | 1.94 | 16/16 | 100.0% |
| Ouro 1.4B | 1,649 / 1,649 | 2.17 [2.08, 2.27] | 2.17 [2.08, 2.27] | 90.3% | 3.03 | 16/16 | 100.0% |
| Ouro 2.6B | 1,492 / 1,492 | 2.39 [2.30, 2.47] | 2.39 [2.30, 2.47] | 93.7% | 3.27 | 16/16 | 100.0% |
| Inkling-F | 2,766 / 2,766 | 1.14 [1.11, 1.18] | 1.14 [1.11, 1.18] | 83.3% | 2.24 | 16/16 | 100.0% |
| Inkling-V | 3,494 / 3,494 | 1.77 [1.73, 1.81] | 1.77 [1.73, 1.81] | 95.6% | 4.19 | 16/16 | 100.0% |

The 16 solutions per checkpoint stop at the original stopping rule or 256 generated tokens. Output counts include the first token and any emitted stop symbol, and exclude the prompt. The throughput ratio accounts for length differences. At each position the comparison uses the token IDs at that index and counts unmatched suffixes as differences.

### Pipeline versus block verification

| Model | Pipeline / non-pipeline speed, GSM8K (×) | Pipeline / non-pipeline speed, MATH-500 (×) | Non-pipeline steps/token | Non-pipeline ms/step | Pipeline steps/token | Pipeline ms/step |
| --- | --- | --- | --- | --- | --- | --- |
| Parcae 770M | 0.85 [0.82, 0.88] | 0.87 [0.84, 0.90] | 5.03 | 5.19 | 2.92 | 10.38 |
| Huginn | 1.05 [0.99, 1.12] | 1.19 [1.10, 1.28] | 20.84 | 1.95 | 11.44 | 3.18 |
| Dory 4B | 0.95 [0.93, 0.96] | 0.95 [0.94, 0.96] | 1.55 | 33.10 | 1.08 | 49.98 |
| Ouro 1.4B | 1.40 [1.37, 1.45] | 1.45 [1.40, 1.52] | 2.73 | 10.43 | 1.50 | 13.32 |
| Ouro 2.6B | 1.57 [1.52, 1.62] | 1.45 [1.40, 1.51] | 2.72 | 21.21 | 1.46 | 26.18 |
| Inkling-F | 0.89 [0.88, 0.91] | 0.89 [0.87, 0.91] | 2.27 | 45.93 | 1.50 | 78.22 |
| Inkling-V | 1.10 [1.07, 1.13] | 1.11 [1.07, 1.14] | 3.17 | 43.29 | 1.41 | 87.96 |

The direct paired speed ratio divides non-pipeline decode time by pipeline decode time on the same questions. The last four columns pool both short benchmarks. Multiplying sequential loop steps per token by wall milliseconds per step gives observed decode milliseconds per token. Wall time per step also includes readout, scheduling, and cache work. It is not a recurrent-layer microbenchmark.

Across the 64 short questions, Inkling-F accepted 78.5% of verified proposals. Pipelining reduced its sequential steps per generated token from 2.27 to 1.50, but the average cost per step rose from 45.93 to 78.22 ms. This gives 104.35 ms per token for block verification and 117.22 ms for the pipeline. Inkling-V accepted 93.8%, reduced steps per token from 3.17 to 1.41 and reached 124.28 ms per token, ahead of block verification at 137.08 ms. The direct speed intervals are above one for Inkling-V and below one for Inkling-F on both short sets.

### Before and after batching

| Model | Previous / current pipeline d | Previous pipeline ms/token | Current pipeline ms/token | Previous / current time (×) | Entire serial sequences, both short sets and long solutions |
| --- | --- | --- | --- | --- | --- |
| Parcae 770M | 2 / 2 | 32.5 | 30.3 | 1.07 | 80/80 |
| Huginn | 4 / 4 | 64.3 | 36.4 | 1.77 | 80/80 |
| Dory 4B | 1 / 1 | 46.8 | 54.0 | 0.87 | 80/80 |
| Ouro 1.4B | 1 / 1 | 21.6 | 19.9 | 1.08 | 80/80 |
| Ouro 2.6B | 1 / 1 | 73.6 | 38.3 | 1.92 | 80/80 |
| Inkling-F | 1 / 1 | 159.6 | 117.2 | 1.36 | 80/80 |
| Inkling-V | 1 / 1 | 217.1 | 124.3 | 1.75 | 80/80 |

The time columns pool the two equal-sized short sets, totalling 1,472 timed tokens per checkpoint. Both runs used the same model weights, prompts and GPU type. The current three arms were retimed together on each question. Across runs the assigned physical card may differ. For any model whose depth changed, this comparison includes the change chosen by recalibration. [Paired before/after ratios and intervals by benchmark](e1_before_after.csv) · [Pre-optimization data](before_batching/e1.csv) · [Earlier controlled diagnosis](COST_ANALYSIS_zh.md)

The packed normalization test checked 2,844,672 FP32 or BF16 outputs against the release reduction applied one position at a time. 67,328 convolution and message-gate outputs matched the released operations bit for bit. Tests also compared the entire convolution bank after each filter write and checked both full and sliding KV windows after rejection. [Numerical kernel and cache checks](batching_checks.json)

| Model | Live positions | Loops advanced | Previous GPU kernel launches | Current GPU kernel launches |
| --- | --- | --- | --- | --- |
| Huginn | 3 | 4 | 2086 | 550 |
| Inkling-F | 3 | 1 | 9057 | 3662 |
| Inkling-V | 3 | 1 | 9057 | 3662 |

The profiler samples the first three-position recurrence on GSM8K item 900 with the same positions, loop depths and shallow decisions. These traces were collected outside the timing runs. [Trace records](cost/)


## E2. Which change affects accuracy, latency and memory?

On Ouro 1.4B, sharing generated KV in serial decoding reduces the allocated generated KV from 192 to 48 MiB and moves accuracy from 412/512 to 399/512. Adding pipelining to that shared cache preserves the correct-answer count, with six questions corrected and six newly wrong. The complete token sequence agrees on 452/512 questions. Its decode-time speedup over shared serial is 1.69×. Under the original conservative interval, the paired accuracy comparisons leave meaningful uncertainty.

At draft depth 2, the shared-cache pipeline takes less total decode time than the four-cache pipeline (1.07×). With four caches, moving the draft from pass 2 to pass 1 gives another 1.30× time improvement. This latter comparison keeps the cache treatment fixed. The tables also show the net effect of changing depth and sharing together (D to E).

### Ouro 1.4B · 512 paired GSM8K solutions

| Arm | Correct / 512 | Decode s/question | Decode tokens/s | Mean prompt KV (MiB) | Generated KV capacity (MiB) | Accepted / verified |
| --- | --- | --- | --- | --- | --- | --- |
| A | 412 | 4.276 | 22.8 | 236.1 | 192.0 | — |
| B | 399 | 4.082 | 23.6 | 236.1 | 48.0 | — |
| C | 413 | 2.580 | 37.5 | 236.1 | 192.0 | 47839/49566 |
| D | 413 | 1.988 | 48.8 | 236.1 | 192.0 | 45195/49647 |
| E | 399 | 2.411 | 39.8 | 236.1 | 48.0 | 47862/49084 |

| Baseline → comparison | Decode-time speedup (×) | Throughput ratio (×) | Identical solutions | New correct / new wrong | Accuracy change (pp, 95% CI) |
| --- | --- | --- | --- | --- | --- |
| A → B | 1.05 [1.02, 1.07] | 1.03 | 105/512 | 29/42 | -2.54 [-7.73, +2.69] |
| A → C | 1.66 [1.64, 1.67] | 1.65 | 446/512 | 6/5 | +0.20 [-2.11, +2.49] |
| A → D | 2.15 [2.13, 2.17] | 2.14 | 438/512 | 5/4 | +0.20 [-1.92, +2.30] |
| B → E | 1.69 [1.68, 1.70] | 1.69 | 452/512 | 6/6 | +0.00 [-2.39, +2.39] |
| C → E | 1.07 [1.04, 1.10] | 1.06 | 98/512 | 35/49 | -2.73 [-8.32, +2.90] |
| D → E | 0.82 [0.80, 0.84] | 0.82 | 104/512 | 32/46 | -2.73 [-8.14, +2.72] |
| C → D | 1.30 [1.29, 1.31] | 1.30 | 438/512 | 3/3 | +0.00 [-1.80, +1.80] |
| A → E | 1.77 [1.73, 1.82] | 1.74 | 103/512 | 32/45 | -2.54 [-7.92, +2.88] |

### Ouro 2.6B · 512 paired GSM8K solutions

| Arm | Correct / 512 | Decode s/question | Decode tokens/s | Mean prompt KV (MiB) | Generated KV capacity (MiB) | Accepted / verified |
| --- | --- | --- | --- | --- | --- | --- |
| A | 465 | 7.945 | 11.8 | 472.2 | 384.0 | — |
| B | 452 | 7.556 | 12.2 | 472.2 | 96.0 | — |
| E | 452 | 4.423 | 20.8 | 472.2 | 96.0 | 46259/47029 |

| Baseline → comparison | Decode-time speedup (×) | Throughput ratio (×) | Identical solutions | New correct / new wrong | Accuracy change (pp, 95% CI) |
| --- | --- | --- | --- | --- | --- |
| A → B | 1.05 [1.03, 1.07] | 1.03 | 124/512 | 12/25 | -2.54 [-6.37, +1.34] |
| B → E | 1.71 [1.69, 1.73] | 1.70 | 443/512 | 4/4 | +0.00 [-2.02, +2.02] |
| A → E | 1.80 [1.77, 1.83] | 1.76 | 123/512 | 13/26 | -2.54 [-6.46, +1.44] |

A and B run serially with four KV copies and shared pass-2 KV respectively. C and D use four KV copies and draft after pass 2 and pass 1 respectively. E shares pass-2 KV and drafts after pass 2. Capacities in the arm tables are allocated tensor bytes; prompt KV remains per-loop in every arm. Accuracy intervals use the conservative simultaneous bounds on paired improvements and harms. [Arm totals](e2_arms.csv) · [Paired contrasts](e2_pairs.csv)

## E3. How does the optimized engine scale with concurrency?

| Concurrent requests | Decoder | Decode tokens/s | Decode speedup (×) | End-to-end output tokens/s | Serial matches | Recurrent graph replays |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Serial | 58.3 | 1.00 [1.00, 1.00] | 40.7 | 128/128 | 11776 |
| 1 | Pipeline d=1 | 112.0 | 1.92 [1.90, 1.94] | 61.8 | 122/128 | 5821 |
| 1 | Pipeline d=2 | 80.3 | 1.38 [1.37, 1.38] | 49.6 | 124/128 | 8984 |
| 4 | Serial | 206.1 | 1.00 [1.00, 1.00] | 138.9 | 128/128 | 2945 |
| 4 | Pipeline d=1 | 359.5 | 1.74 [1.71, 1.78] | 201.4 | 121/128 | 1573 |
| 4 | Pipeline d=2 | 282.1 | 1.37 [1.36, 1.38] | 170.5 | 126/128 | 2262 |
| 16 | Serial | 637.8 | 1.00 [1.00, 1.00] | 328.0 | 128/128 | 737 |
| 16 | Pipeline d=1 | 993.5 | 1.56 [1.53, 1.59] | 394.1 | 128/128 | 412 |
| 16 | Pipeline d=2 | 849.1 | 1.33 [1.31, 1.35] | 373.4 | 128/128 | 576 |

The optimized serial decoder reaches 58.3 tokens/s at concurrency 1. Pass-1 drafting gives 1.92×, 1.74× and 1.56× at concurrency 1, 4 and 16. The gain already shrinks at the first tested increase in concurrency. Pass-2 drafting gives 1.38×, 1.37× and 1.33×.

The 128 prompts are identical across arms. Each contributes 23 timed decode tokens. All nine configurations use the same GPU, and every measured cohort starts decode with exactly one output token per request. Intervals resample cohorts of concurrent requests. The speed comparison measures the combined effects of the optimized runtime. Identifying the contribution of individual kernel launches would require operator profiling. [E3 data](e3.csv)

