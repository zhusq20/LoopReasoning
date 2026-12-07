# Latency and throughput from one request to capacity

Status: all seven four-method sweeps completed and audited.
This report snapshot contains 393 measured points from 7 checkpoints.

The [revised figure collection](figures_readable/README.md) separates the four methods into panels with common coordinates and uses logarithmic latency axes to expose low-load detail. Separate percentage-gain figures show speculation's effect under full and shared KV, with one curve per panel and zero marking equality. The original measurements, scoring snapshot and audit are unchanged.

A token is one piece of text processed by the model, sometimes a digit or part of a word. The model reads the frozen worked examples and a GSM8K question, then writes its solution from its actual committed text. Baseline and KV sharing run every configured loop to choose each next token. Spec decoding and Both use earlier loops to draft ahead while later loops verify a preceding guess; the full-depth prediction decides what is emitted. Both shallow drafts and final decisions choose the highest-probability token.

Seven released checkpoints each use a 120 GiB single-GPU memory budget to include high load beyond the previous model-specific budgets. Four methods use the same GPU, frozen runtime, question order, fixed loop count, greedy full-depth verification and 256-output-token cap. The variable-loop Inkling checkpoint is evaluated at five loops; this is not an adaptive-halting sweep. Prompts retain per-pass KV; shared methods reuse only generated-history KV.

Concurrency is a closed-loop client count with zero think time. Arrival is when a replacement request becomes ready, before serialized replacement prefills; this is not an externally imposed arrival rate or a network service. TTFT includes that internal wait and prefill. Request latency ends when the final token is host-visible. TPOT for each request is (last-token time minus first-token time)/(output length minus one); single-token answers have no TPOT.

Quantiles use linear interpolation over the same 128 newly admitted evaluation questions at every point. All 128 finish while replacements continue, so slow unfinished answers are not omitted. New timed admissions cycle through a frozen permutation of 512 independent held-out GSM8K questions. Before timing, the first concurrency-count warm-up admissions finish while replacements from a separate 256-question tuning pool continue. Any warm-up replacements still active at the start contribute their output emitted inside the timed window to aggregate throughput, but never enter the latency cohort. Completion records identify these requests by a null serial number; the metrics CSV records their completed and remaining counts, and their exact output fraction when all have finished by the window's end. The timed window lasts at least 60 seconds and 128 scheduler ticks and includes replacement prompt processing, drafting, verification, rejected-proposal repair and host stopping. Throughput counts all emitted output in that window, including first and emitted stop tokens, and excludes prompts, padding and rejected guesses. Loading, graph capture, warm-up, tokenization and retrospective answer scoring are outside timing. Acceptance divides accepted guesses by all guesses reaching verification. Repair fraction divides row-ticks with no committed output by concurrency times scheduler ticks, including first-step setup as well as rejection recovery.

Results describe the pinned BF16 fixed-slot implementation on NVIDIA L20X GPUs, including its Inkling kernels. GPU process ownership is sampled throughout each measurement; runs overlapping another GPU process are excluded and retained under interference records or archived preflights. One measurement per point follows the existing reduced-repeat policy; small differences are not repeat-stable evidence. Actual output strings can differ across methods and batch shapes. The paired data retain identical-output counts, accuracy, mean and p95 output-length ratios, and changes in capped-answer counts; faster per-token decoding does not guarantee lower end-to-end tail latency. No p95 service-level capacity or online goodput is inferred from these closed-loop curves.

The metrics CSV also records the largest group of latency-cohort requests becoming ready at the same timestamp, and the total and length-capped completions triggering that refill. These counts help distinguish serialized prefill waiting after synchronized completions from changes in per-token decoding speed. If multiple groups tie for largest, the first observed group is reported. See the interpretation for the variable-loop checkpoint's first-token waiting spikes.

The fixed-loop Inkling sweep uses a separately frozen indexing correction for KV buffers whose bank offset exceeds 2^31-1 elements. Four offline specializations confirm unchanged generated instructions below that boundary; a reserved-GPU check verifies packing and cache updates above it. No formal fixed-loop Inkling point preceded this correction. Workload, timing, memory allowance and all four methods are unchanged. See the [runtime amendment](amendments/inkling_pack_i64/AMENDMENT.md) and [protocol mappings](protocol_amendments.json).

| Checkpoint | Full decoding loops | Draft loops in speculative methods |
|---|---:|---:|
| Ouro-1.4B | 4 | 2 |
| Ouro-2.6B | 4 | 2 |
| Dory-4B | 2 | 1 |
| Huginn | 32 | 16 |
| Parcae-770M | 8 | 4 |
| Inkling fixed | 3 | 2 |
| Inkling variable | 5 | 3 |

![P95 request latency and throughput, one method per panel](figures_readable/latency_p95.png)

![Speculation benefits at matched concurrency under full KV](figures_readable/spec_gains_full.png)

[Shared-KV speculation gains](figures_readable/spec_gains_shared.png) · [Median request latency](figures_readable/latency_median.png) · [Median per-token latency](figures_readable/decode_median.png) · [Enlarged checkpoint plots and paper files](figures_readable/README.md). Positive percentages favor speculation; latency reduction uses the reference latency as its denominator. Gain curves compare equal concurrency, while the absolute curves and cross-load tables support comparisons at a target throughput.

## Single-request versus highest matched concurrency

Every speedup is reference time / speculative time; throughput ratios are speculative / reference. These are observed points, not significance tests. Different output lengths and quality must be considered alongside end-to-end latency.

| Checkpoint | Comparison | Concurrent requests | Throughput ratio | Median TPOT speedup | P95 request latency speedup | Accuracy change (pp) |
|---|---|---:|---:|---:|---:|---:|
| Ouro-1.4B | spec/full | 1 | 1.468 | 1.489 | 1.461 | +0.00 |
| Ouro-1.4B | spec/full | 222 | 1.032 | 1.024 | 1.016 | +0.00 |
| Ouro-1.4B | joint/shared | 1 | 1.608 | 1.668 | 1.506 | +0.00 |
| Ouro-1.4B | joint/shared | 308 | 1.000 | 1.013 | 1.022 | +0.00 |
| Ouro-2.6B | spec/full | 1 | 1.489 | 1.514 | 1.464 | -0.78 |
| Ouro-2.6B | spec/full | 108 | 1.071 | 1.067 | 1.073 | +2.34 |
| Ouro-2.6B | joint/shared | 1 | 1.663 | 1.714 | 1.692 | -0.78 |
| Ouro-2.6B | joint/shared | 149 | 1.042 | 1.050 | 1.072 | -0.78 |
| Dory-4B | spec/full | 1 | 1.414 | 1.485 | 1.281 | -0.78 |
| Dory-4B | spec/full | 716 | 0.937 | 0.931 | 0.940 | +0.00 |
| Dory-4B | joint/shared | 1 | 1.304 | 1.321 | 1.278 | +0.00 |
| Dory-4B | joint/shared | 822 | 0.947 | 0.943 | 0.949 | +0.00 |
| Huginn | spec/full | 1 | 1.567 | 1.595 | 1.579 | -1.56 |
| Huginn | spec/full | 66 | 1.101 | 1.092 | 1.090 | +0.78 |
| Huginn | joint/shared | 1 | 1.557 | 1.569 | 1.631 | -0.78 |
| Huginn | joint/shared | 106 | 1.050 | 1.052 | 1.099 | +1.56 |
| Parcae-770M | spec/full | 1 | 1.293 | 1.284 | 1.308 | -0.78 |
| Parcae-770M | spec/full | 569 | 0.966 | 0.948 | 1.000 | +0.00 |
| Parcae-770M | joint/shared | 1 | 1.309 | 1.303 | 1.332 | +0.00 |
| Parcae-770M | joint/shared | 766 | 0.976 | 0.985 | 1.002 | +0.00 |
| Inkling fixed | spec/full | 1 | 1.219 | 1.252 | 1.209 | -0.78 |
| Inkling fixed | spec/full | 416 | 0.900 | 0.897 | 0.885 | -1.56 |
| Inkling fixed | joint/shared | 1 | 1.107 | 1.108 | 1.099 | +0.78 |
| Inkling fixed | joint/shared | 483 | 0.912 | 0.907 | 0.913 | +0.78 |
| Inkling variable | spec/full | 1 | 1.359 | 1.315 | 1.285 | +3.12 |
| Inkling variable | spec/full | 287 | 0.961 | 0.965 | 0.956 | -1.56 |
| Inkling variable | joint/shared | 1 | 1.311 | 1.295 | 1.583 | +0.78 |
| Inkling variable | joint/shared | 360 | 0.947 | 0.956 | 0.948 | +0.00 |

## Measured crossover brackets

A bracket contains adjacent measured concurrencies where the median TPOT speedup crosses one. It does not locate an exact threshold or establish a repeat-stable change; no extrapolation fills the interval.

| Checkpoint | Comparison | Adjacent concurrent requests | Median TPOT speedups |
|---|---|---|---|
| Dory-4B | spec/full | 128–192 | 1.002 → 0.977 |
| Dory-4B | joint/shared | 96–128 | 1.017 → 0.987 |
| Parcae-770M | spec/full | 96–98 | 1.005 → 0.980 |
| Parcae-770M | spec/full | 98–128 | 0.980 → 1.016 |
| Parcae-770M | spec/full | 128–192 | 1.016 → 0.930 |
| Parcae-770M | joint/shared | 128–130 | 1.021 → 0.983 |
| Inkling fixed | spec/full | 32–48 | 1.018 → 0.975 |
| Inkling fixed | joint/shared | 32–48 | 1.021 → 0.997 |
| Inkling variable | spec/full | 64–96 | 1.065 → 0.994 |
| Inkling variable | joint/shared | 96–128 | 1.029 → 0.970 |

## Loads with simultaneous measured improvements

Each cell lists measured concurrent-request counts, not a continuous interval. Both the throughput ratio and the named latency speedup must exceed one. These descriptive comparisons do not impose a significance margin or normalize answer quality; consult the paired accuracy and output-length fields before interpreting them as useful serving gains.

| Checkpoint | Comparison | Higher throughput and lower median TPOT | Higher throughput and lower p95 request latency |
|---|---|---|---|
| Ouro-1.4B | spec/full | 1, 2, 4, 8, 16, 32, 48, 64, 96, 98, 128, 192, 222 | 1, 2, 4, 8, 16, 32, 48, 64, 96, 192, 222 |
| Ouro-1.4B | joint/shared | 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 134, 192, 256 | 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 134, 192, 256 |
| Ouro-2.6B | spec/full | 1, 2, 4, 8, 16, 32, 48, 64, 96, 108 | 1, 2, 4, 8, 16, 32, 48, 64, 96, 108 |
| Ouro-2.6B | joint/shared | 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 131, 149 | 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 131, 149 |
| Dory-4B | spec/full | 1, 2, 4, 8, 16, 32, 48, 64, 96, 128 | 1, 2, 4, 8, 16, 32, 48, 64, 96, 128 |
| Dory-4B | joint/shared | 1, 2, 4, 8, 16, 32, 48, 64, 96 | 1, 2, 4, 8, 16, 32, 48, 64, 96 |
| Huginn | spec/full | 1, 2, 4, 8, 16, 32, 48, 64, 66 | 1, 2, 4, 8, 16, 48, 64, 66 |
| Huginn | joint/shared | 1, 2, 4, 8, 16, 32, 48, 64, 96, 105, 106 | 1, 2, 4, 8, 16, 32, 48, 64, 96, 105, 106 |
| Parcae-770M | spec/full | 1, 2, 4, 8, 16, 32, 48, 64, 96, 128 | 1, 2, 4, 8, 16, 32, 48, 64, 96, 98, 128 |
| Parcae-770M | joint/shared | 1, 2, 4, 8, 16, 32, 48, 64, 96, 128 | 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 130, 192 |
| Inkling fixed | spec/full | 1, 2, 4, 8, 16, 32 | 1, 2, 4, 8, 32 |
| Inkling fixed | joint/shared | 1, 2, 4, 8, 16, 32 | 1, 2, 4, 8, 16, 32 |
| Inkling variable | spec/full | 1, 2, 4, 8, 16, 32, 48, 64 | 1, 2, 4, 8, 16, 32, 48, 64, 96 |
| Inkling variable | joint/shared | 1, 2, 4, 8, 16, 32, 48, 64, 96 | 1, 2, 4, 8, 16, 32, 48, 64 |

## Equal or higher throughput at a different load

First retain reference points for which no other reference load has both equal-or-higher throughput and equal-or-lower named latency, with at least one strict improvement. For each such point, select the speculative point with the lowest named latency among those reaching at least the reference throughput. The cells list retained reference concurrencies for which that candidate has strictly lower latency. Only measured points are compared, with no interpolation. A blank candidate in the CSV means the measured speculative curve did not reach that throughput. The CSV also retains dominated reference points, flagged as outside the frontier, and all output-length and accuracy changes; these comparisons do not establish service-level goodput.

| Checkpoint | Comparison | Reference loads with lower median TPOT available | Reference loads with lower p95 request latency available |
|---|---|---|---|
| Ouro-1.4B | spec/full | 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 222 | 1, 2, 4, 8, 16, 32, 48, 64, 96, 98, 128, 192, 222 |
| Ouro-1.4B | joint/shared | 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 308 | 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 308 |
| Ouro-2.6B | spec/full | 1, 4, 8, 16, 32, 48, 64, 96, 108 | 1, 4, 8, 16, 32, 48, 64, 96, 108 |
| Ouro-2.6B | joint/shared | 2, 4, 8, 16, 32, 48, 64, 96, 128, 131, 149 | 2, 4, 8, 16, 32, 48, 64, 96, 128, 131, 149 |
| Dory-4B | spec/full | 2, 4, 8, 16, 32, 48, 64, 96, 128 | 1, 2, 4, 8, 16, 32, 48, 64, 96, 128 |
| Dory-4B | joint/shared | 1, 4, 8, 16, 32, 48, 64, 96 | 1, 4, 8, 16, 32, 48, 64, 96 |
| Huginn | spec/full | 1, 2, 4, 8, 16, 32, 48, 64, 66 | 1, 2, 4, 8, 16, 48, 64, 66 |
| Huginn | joint/shared | 1, 2, 4, 8, 16, 32, 48, 64, 96, 105, 106 | 1, 2, 4, 8, 16, 32, 48, 64, 96, 105, 106 |
| Parcae-770M | spec/full | 2, 4, 8, 16, 32, 48, 64, 128 | 2, 4, 8, 16, 32, 48, 64, 98, 128 |
| Parcae-770M | joint/shared | 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 130 | 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 130, 192 |
| Inkling fixed | spec/full | 1, 2, 4, 8, 16, 32 | 1, 2, 4, 8, 32 |
| Inkling fixed | joint/shared | 1, 2, 4, 8, 16, 32 | 1, 2, 4, 8, 16, 32 |
| Inkling variable | spec/full | 1, 2, 4, 8, 16, 32, 48, 64 | 1, 2, 4, 8, 16, 32, 48, 64, 96 |
| Inkling variable | joint/shared | 1, 2, 4, 8, 16, 32, 48, 64, 96 | 1, 2, 4, 8, 16, 32, 48, 64 |

## Load coverage and throughput peaks

Largest concurrency is the largest completed feasible stream under the 120 GiB allowance. It is a measured memory boundary, not proof of compute saturation. Peak throughput is the largest observed token rate across the sampled loads. The final column shows whether continuing to the boundary preserved that peak.

| Checkpoint | Method | Largest concurrency | Peak throughput (token/s) | Concurrency at peak | Boundary / peak throughput |
|---|---|---:|---:|---:|---:|
| Ouro-1.4B | Baseline | 222 | 1343.56 | 222 | 1.000 |
| Ouro-1.4B | Spec decoding | 222 | 1386.97 | 222 | 1.000 |
| Ouro-1.4B | KV sharing | 308 | 1408.35 | 308 | 1.000 |
| Ouro-1.4B | Both | 308 | 1422.67 | 256 | 0.990 |
| Ouro-2.6B | Baseline | 108 | 620.28 | 108 | 1.000 |
| Ouro-2.6B | Spec decoding | 108 | 664.21 | 108 | 1.000 |
| Ouro-2.6B | KV sharing | 149 | 655.98 | 149 | 1.000 |
| Ouro-2.6B | Both | 149 | 693.08 | 131 | 0.986 |
| Dory-4B | Baseline | 722 | 1271.17 | 716 | 1.000 |
| Dory-4B | Spec decoding | 716 | 1197.23 | 512 | 0.995 |
| Dory-4B | KV sharing | 827 | 1287.85 | 827 | 1.000 |
| Dory-4B | Both | 822 | 1215.03 | 768 | 0.998 |
| Huginn | Baseline | 66 | 333.51 | 66 | 1.000 |
| Huginn | Spec decoding | 66 | 367.42 | 61 | 0.999 |
| Huginn | KV sharing | 106 | 379.87 | 106 | 1.000 |
| Huginn | Both | 106 | 399.03 | 105 | 1.000 |
| Parcae-770M | Baseline | 577 | 1878.06 | 512 | 0.999 |
| Parcae-770M | Spec decoding | 569 | 1824.81 | 512 | 0.992 |
| Parcae-770M | KV sharing | 766 | 1637.47 | 766 | 1.000 |
| Parcae-770M | Both | 766 | 1601.25 | 384 | 0.998 |
| Inkling fixed | Baseline | 483 | 549.36 | 483 | 1.000 |
| Inkling fixed | Spec decoding | 416 | 489.34 | 384 | 0.999 |
| Inkling fixed | KV sharing | 577 | 576.30 | 577 | 1.000 |
| Inkling fixed | Both | 483 | 521.94 | 483 | 1.000 |
| Inkling variable | Baseline | 327 | 454.89 | 327 | 1.000 |
| Inkling variable | Spec decoding | 287 | 436.99 | 287 | 1.000 |
| Inkling variable | KV sharing | 421 | 457.21 | 421 | 1.000 |
| Inkling variable | Both | 360 | 429.43 | 360 | 1.000 |

## Artifacts and reproduction

[Revised figure index, captions and LaTeX](figures_readable/README.md) · [Plot input/output hashes](figures_readable/render_manifest.json). Regenerate this presentation directly from audited CSVs with `/tmp/lr-supp/e1/bin/python study/plot_latency_readable.py`.

[Result interpretation](INTERPRETATION.md) · [All metrics](metrics.csv) · [Paired comparisons](paired.csv) · [Comparisons across loads](across_loads.csv) · [Request records](requests.csv) · [Protocol and frozen source hashes](protocol.json) · [Audit](audit.json)

Original overlay figures, retained for provenance: [Latency–throughput PDF](latency_throughput.pdf) · [Per-token latency PDF](decode_throughput.pdf) · [Load curves](load_curves.pdf) · [First-token latency](first_token_latency.pdf) · [Speculation benefits](spec_load_benefit.pdf)

These commands resume the saved snapshots on their recorded GPU assignments, then regenerate the report. Completed points are reused. Fixed-loop Inkling uses its amended snapshot and dedicated validation driver.

```sh
PYTHONPATH=study:vllm-rlt:/tmp/lr-supp/par /tmp/lr-supp/e1/bin/python study/check_latency_serving.py
PYTHONPATH=study:vllm-rlt:/tmp/lr-supp/par /tmp/lr-supp/e1/bin/python study/run_latency_serving.py --gpus 0,1,4,5,6,7 --models ouro-1.4b,ouro-2.6b,dory1.0-4b-bf16,huginn-0125,parcae-770m,tml-d24-varloop-research
PYTHONPATH=study:vllm-rlt:/tmp/lr-supp/par /tmp/lr-supp/e1/bin/python study/run_latency_recovery.py --out study/results/serving_latency/amendments/inkling_pack_i64 --gpu 5
PYTHONPATH=study /tmp/lr-supp/e1/bin/python study/score_latency_serving.py
```
