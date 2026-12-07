# Inkling serving time at matched concurrency

Inkling serving time per emitted output token at matched concurrency. Separate diagnostic runs partition prompt admission, decode and transfer, and host scheduling. These instrumented timings explain the independently measured uninstrumented throughput results.

All four methods are measured at eight concurrent requests. KV sharing and the combined method are additionally compared at 56 requests for fixed Inkling and 52 for variable Inkling. Each window runs for at least 20 seconds and 64 scheduler ticks after every initial request has completed. Waiting requests continually replenish the queue; fresh prompt processing is timed. The output cap is 256 tokens. A token is one piece of text handled by the model. Counts include emitted first and stop tokens and exclude prompts and rejected guesses. CUDA events additionally time the decode graph.

The separate operator traces use eight eager ticks at eight concurrent requests, starting from calibration prompts. They illustrate which stages execute; they do not attribute every cost at the larger concurrency or replace the graph-replay throughput denominator.

[Full conditions and results](README.md) · [Phase and memory measurements](inkling_diagnostics.csv) · [PDF](inkling_timing.pdf) · [LaTeX](inkling_timing.tex)
