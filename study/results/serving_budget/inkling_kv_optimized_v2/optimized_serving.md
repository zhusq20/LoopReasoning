# Sustained Inkling serving after temporary-buffer optimization

The upper row shows fixed-depth Inkling at three loops; the lower row shows variable-depth Inkling at five loops. Left: emitted output tokens per second. Right: concurrent requests selected on the calibration pool. Baseline keeps separate KV history for every loop; Spec decoding adds shallow guesses with full-depth verification; KV sharing uses the third loop's generated-history KV; Spec + KV sharing enables both. Prompt KV remains loop-specific in every method.

Each checkpoint uses its original three total GPU memory budgets, including weights, KV, CUDA Graph pools and workspaces. All four methods at a budget run on the same exclusive NVIDIA L20X. Concurrency is independently selected using 256 calibration questions. The always-full confirmation queue uses 512 independent GSM8K questions, at least 60 seconds and 128 ticks, and a 256-token output cap. The timed window includes replacement prompts; output counts include emitted stop tokens and exclude prompts, padding and rejected guesses. Each point is one confirmation window, so connecting lines do not represent statistical uncertainty.

## Observed ranking

- Inkling fixed, 56 GiB: KV sharing has the highest observed rate, 368.7 output tokens/s at 44 concurrent requests.
- Inkling fixed, 59 GiB: KV sharing has the highest observed rate, 400.1 output tokens/s at 63 concurrent requests.
- Inkling fixed, 67 GiB: KV sharing has the highest observed rate, 504.7 output tokens/s at 119 concurrent requests.
- Inkling variable, 56 GiB: Spec + KV sharing has the highest observed rate, 238.2 output tokens/s at 28 concurrent requests.
- Inkling variable, 61 GiB: Spec + KV sharing has the highest observed rate, 297.6 output tokens/s at 53 concurrent requests.
- Inkling variable, 74 GiB: KV sharing has the highest observed rate, 387.6 output tokens/s at 141 concurrent requests.

The figure is designed at seven inches wide for a full two-column figure. Axis labels are 9 pt and the legend is 8 pt at that size. [PDF](optimized_serving.pdf) · [PNG](optimized_serving.png) · [LaTeX](optimized_serving.tex) · [Measurements and limits](README.md)
