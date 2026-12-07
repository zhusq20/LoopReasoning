# Latency and throughput from one request to capacity

Status: partial; some model sweeps are still running.

A token is one piece of text processed by the model, sometimes a digit or part of a word. Seven released checkpoints use their previous highest model-specific GPU memory budget. Four methods use the same GPU, frozen runtime, question order, greedy full-depth verification and 256-output-token cap. Prompts retain per-pass KV; shared methods reuse only generated-history KV. Concurrency is a closed-loop client count with zero think time. Arrival is when a replacement request becomes ready, before serialized replacement prefills; this is not an externally imposed arrival rate or a network service. TTFT includes that internal wait and prefill. Request latency ends when the final token is host-visible. TPOT for each request is (last-token time minus first-token time)/(output length minus one); single-token answers have no TPOT. Quantiles use linear interpolation over the same 128 newly admitted evaluation questions at every point. All 128 finish while replacements continue, so slow unfinished answers are not omitted. The workload cycles through a frozen permutation of 512 independent held-out GSM8K questions. The timed window lasts at least 60 seconds and 128 scheduler ticks and includes replacement prompt processing, drafting, verification, rejected-proposal repair and host stopping. Throughput counts all emitted output in that window, including first and emitted stop tokens, and excludes prompts, padding and rejected guesses. Loading, graph capture, warm-up, tokenization and retrospective answer scoring are outside timing. One measurement per point follows the existing reduced-repeat policy; small differences are not repeat-stable evidence. No p95 service-level capacity or online goodput is inferred from these closed-loop curves.

![Request latency and throughput](latency_throughput.png)

![Speculation benefits at matched concurrency](spec_load_benefit.png)

## Single-request versus highest matched concurrency

Every speedup is reference time / speculative time; throughput ratios are speculative / reference. These are observed points, not significance tests. Different output lengths and quality must be considered alongside end-to-end latency.

| Checkpoint | Comparison | Concurrent requests | Throughput ratio | Median TPOT speedup | P95 request latency speedup | Accuracy change (pp) |
|---|---|---:|---:|---:|---:|---:|

## Measured crossover brackets

A bracket contains adjacent measured concurrencies where the median TPOT speedup crosses one. It does not locate an exact threshold or establish a repeat-stable change; no extrapolation fills the interval.

| Checkpoint | Comparison | Adjacent concurrent requests | Median TPOT speedups |
|---|---|---|---|

## Artifacts and reproduction

[All metrics](metrics.csv) · [Paired comparisons](paired.csv) · [Request records](requests.csv) · [Protocol and frozen source hashes](protocol.json) · [Audit](audit.json)

[Latency–throughput PDF](latency_throughput.pdf) · [Per-token latency PDF](decode_throughput.pdf) · [Load curves](load_curves.pdf) · [First-token latency](first_token_latency.pdf) · [Speculation benefits](spec_load_benefit.pdf)

```sh
PYTHONPATH=study:vllm-rlt:/tmp/lr-supp/par /tmp/lr-supp/e1/bin/python study/check_latency_serving.py
PYTHONPATH=study:vllm-rlt:/tmp/lr-supp/par /tmp/lr-supp/e1/bin/python study/run_latency_serving.py
PYTHONPATH=study /tmp/lr-supp/e1/bin/python study/score_latency_serving.py
```
