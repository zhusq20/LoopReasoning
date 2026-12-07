# Latency and throughput measurement in progress

Seven released models and four methods are measured from one concurrent request to the freshly checked memory limit. One model's entire sweep stays on the same physical GPU. The runtime source was frozen before launch in `source/`; existing GPU locks and sampled GPU ownership prevent competing jobs from contaminating timings.

| Model | GPU memory budget (GiB) |
|---|---:|
| ouro-1.4b | 55 |
| ouro-2.6b | 107 |
| dory1.0-4b-bf16 | 25 |
| huginn-0125 | 120 |
| parcae-770m | 23 |
| inkling-2-mini | 67 |
| tml-d24-varloop-research | 74 |

The load is the number of concurrent closed-loop clients, each issuing its next request immediately on completion. Every point uses a shared 512-question held-out permutation. Latency comes from the same first 128 new admissions, all followed to completion while other requests continue. The window also runs for at least 60 seconds and 128 scheduler ticks. Generated output is limited to 256 tokens, including any emitted stop token and excluding the prompt. A token is a piece of text processed by the model.

Per-request timestamps retain arrival, first token, every committed token and final token. Arrival includes waiting for other replacement prefills after a slot becomes free. Reported latency does not include a network or an external arrival queue. Per-request average time per output token excludes the first token. Throughput counts all actual output during the same window and excludes rejected guesses.

CPU checks cover synchronized batch delivery, serialized prefill waiting, repair ticks, single-token answers, and complete-cohort accounting. Four-question GPU smoke runs test every method at concurrency one and two before each model's formal sweep; smoke points are excluded from the report.

`metrics.csv`, figures, English captions and LaTeX snippets will be generated from formal records only. Partial reports, if generated, are explicitly marked partial. No old throughput observation is relabeled as a latency measurement.
