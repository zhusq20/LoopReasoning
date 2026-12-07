# Separated latency and throughput figures

This presentation revision uses the completed, audited 393 measurements and 186 matched comparisons. It changes only the presentation. Every original point remains visible. The original scoring snapshot, CSVs and audit are unchanged.

## How to read the figures

Use the method-separated plots to compare throughput and latency without four lines covering one another. Each row has common limits across all four methods. The logarithmic latency axis preserves low-load detail while retaining the capacity boundary. Separate single-checkpoint figures enlarge the tail-latency curves.

Use the percent-change plots to see the size and sign of speculation's effect at the same concurrent-request count. Full KV and shared KV occupy separate figures; each panel contains one curve. Above zero means improvement for both throughput and latency. Read the captions for the percentage denominators. Equal-concurrency gains do not replace a comparison at a target throughput.

Seven released checkpoints use a 120 GiB single-GPU memory allowance. Each point is one closed-loop concurrency measurement with immediate request replacement, a 256-output-token cap and the same 128 evaluation questions for latency, all followed to completion under continuing load. The variable-loop Inkling checkpoint runs a fixed five loops. A token is one piece of text processed by the model, sometimes a digit or part of a word. Output throughput counts all committed output in the timing window, including first and emitted stop tokens; it excludes prompts, rejected guesses and padding. Warm requests already active at the timer boundary contribute to throughput but not to the latency cohort. Request latency includes internal admission waiting and prefill. Per-request TPOT is (last-token time minus first-token time)/(output length minus one); single-token answers are excluded from TPOT. Output lengths and accuracy can differ, so these curves are not quality-normalized goodput. There are no repeated-run confidence intervals. See the [full protocol and measurement conditions](../README.md) and [interpretation](../INTERPRETATION.md).

## Method-separated overviews

| Metric | Preview | PDF | Caption | LaTeX |
|---|---|---|---|---|
| Median request latency | [PNG](latency_median.png) | [PDF](latency_median.pdf) | [MD](latency_median.md) | [TeX](latency_median.tex) |
| 95th-percentile request latency | [PNG](latency_p95.png) | [PDF](latency_p95.pdf) | [MD](latency_p95.md) | [TeX](latency_p95.tex) |
| Median per-request time per output token | [PNG](decode_median.png) | [PDF](decode_median.pdf) | [MD](decode_median.md) | [TeX](decode_median.tex) |

## Speculation gains at matched concurrency

Spec decoding versus Baseline: [PNG](spec_gains_full.png) · [PDF](spec_gains_full.pdf) · [Caption](spec_gains_full.md) · [LaTeX](spec_gains_full.tex)

Both versus KV sharing: [PNG](spec_gains_shared.png) · [PDF](spec_gains_shared.pdf) · [Caption](spec_gains_shared.md) · [LaTeX](spec_gains_shared.tex)

Percentage values are retained in [gains.csv](gains.csv).

## Enlarged tail-latency plots

- Ouro-1.4B: [PNG](ouro-1.4b_latency_p95.png) · [PDF](ouro-1.4b_latency_p95.pdf) · [Caption](ouro-1.4b_latency_p95.md) · [LaTeX](ouro-1.4b_latency_p95.tex)
- Ouro-2.6B: [PNG](ouro-2.6b_latency_p95.png) · [PDF](ouro-2.6b_latency_p95.pdf) · [Caption](ouro-2.6b_latency_p95.md) · [LaTeX](ouro-2.6b_latency_p95.tex)
- Dory-4B: [PNG](dory1.0-4b-bf16_latency_p95.png) · [PDF](dory1.0-4b-bf16_latency_p95.pdf) · [Caption](dory1.0-4b-bf16_latency_p95.md) · [LaTeX](dory1.0-4b-bf16_latency_p95.tex)
- Huginn: [PNG](huginn-0125_latency_p95.png) · [PDF](huginn-0125_latency_p95.pdf) · [Caption](huginn-0125_latency_p95.md) · [LaTeX](huginn-0125_latency_p95.tex)
- Parcae-770M: [PNG](parcae-770m_latency_p95.png) · [PDF](parcae-770m_latency_p95.pdf) · [Caption](parcae-770m_latency_p95.md) · [LaTeX](parcae-770m_latency_p95.tex)
- Inkling fixed: [PNG](inkling-2-mini_latency_p95.png) · [PDF](inkling-2-mini_latency_p95.pdf) · [Caption](inkling-2-mini_latency_p95.md) · [LaTeX](inkling-2-mini_latency_p95.tex)
- Inkling variable: [PNG](tml-d24-varloop-research_latency_p95.png) · [PDF](tml-d24-varloop-research_latency_p95.pdf) · [Caption](tml-d24-varloop-research_latency_p95.md) · [LaTeX](tml-d24-varloop-research_latency_p95.tex)

## Reproduction and provenance

```sh
/tmp/lr-supp/e1/bin/python study/plot_latency_readable.py
```

[Renderer snapshot](plot_latency_readable_snapshot.py) · [Input and output hashes](render_manifest.json). Every exported PDF is 6.75 inches wide; use it at text width to retain 9-point axis labels and 8.5-point ticks. The renderer checks figure bounds and independently verifies every percent change against both the original metrics and audited comparison ratios.
