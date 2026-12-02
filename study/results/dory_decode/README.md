# Why Dory accepts most drafts but saves little decode time

Dory's full model loops twice. Its one-loop draft already runs the 16 input sublayers, the 40 recurrent sublayers once and the 16 output sublayers. Verification runs the input and output stages again and runs the 40 recurrent sublayers twice. The seven-checkpoint runner uses a separate shallow cache. It recomputes the first loop in the verifier and executes the draft and verification calls sequentially. A hit lets this verifier produce two tokens in one call. Actual savings depend on what those two calls cost.

## Where the time goes

We replayed the original greedy decoding path and instrumented its three model stages on the first eight held-out problems of each benchmark. Each checkpoint reads the examples and the question and starts a solution. A token is a piece of text the model processes at once. Seconds for the prompt and its first prediction are excluded. Every timed model call ends after its predictions are available on the host. The GPU stage columns use CUDA events on the execution stream and include any gaps between kernel launches. They are elapsed intervals, so their sum can differ slightly from host wall time. Profiling ran separately from the uninstrumented comparisons below.

| Dataset | Call | Calls on 8 questions | Input (ms/call) | Recurrent (ms/call) | Output incl. readout (ms/call) | Wall time (ms/call) |
|---|---|---:|---:|---:|---:|---:|
| GSM8K | Full-depth, one token | 184 | 7.8 | 38.1 | 7.8 | 53.8 |
| GSM8K | One-loop draft | 91 | 8.8 | 21.4 | 8.8 | 39.1 |
| GSM8K | Two-loop verification, two positions | 91 | 8.9 | 43.5 | 8.9 | 61.6 |
| MATH-500 | Full-depth, one token | 184 | 7.3 | 35.8 | 7.4 | 50.6 |
| MATH-500 | One-loop draft | 90 | 8.4 | 20.4 | 8.4 | 37.4 |
| MATH-500 | Two-loop verification, two positions | 90 | 8.6 | 41.4 | 8.5 | 58.7 |

On MATH-500, a successful proposal uses roughly 96 ms for the draft and verification together. Two ordinary full-depth calls take roughly 101 ms. Rejections and the single-token tail consume part of that small margin. Input and output stages together occupy about 17 of the draft's 37 ms. The host-side operation that commits the cache position or rolls it back by one averaged about 0.002 ms per proposal. Attention reads and writes inside each forward are included in the model-stage columns. [Per-call and per-request measurements](stages.csv)

## What changing the runtime buys

Each row times batch-one greedy decoding on the same 32 questions per dataset, with 23 tokens timed after prefill. The depths stay at one and two. The table gives mean seconds per request. Speedup is the ratio of total autoregressive (AR) to total speculative decode time **within that row**. Intervals resample paired questions 5,000 times.

| Runtime | GSM8K AR / speculative (s) | GSM8K speedup (95% interval) | MATH-500 AR / speculative (s) | MATH-500 speedup (95% interval) |
|---|---:|---:|---:|---:|
| Original eager runner | 1.219 / 1.172 | 1.039× (1.030–1.050) | 1.161 / 1.123 | 1.034× (1.022–1.046) |
| Fixed-width attention, eager dispatch | 1.359 / 1.157 | 1.175× (1.163–1.185) | 1.284 / 1.103 | 1.164× (1.148–1.179) |
| Same fixed-width attention, whole-step CUDA Graph | 0.516 / 0.459 | 1.125× (1.117–1.133) | 0.554 / 0.515 | 1.075× (1.064–1.085) |

The full-step graph brought MATH-500 speculative time from 1.103 to 0.515 seconds with the same fixed-width operations, and ordinary decoding from 1.284 to 0.554 seconds. This isolates a substantial runtime dispatch cost in **both** paths. Graph replay actually reduced the relative advantage of speculation within the fixed-width implementation. The original eager run reproduced all archived outputs, with 347/365 drafts accepted on MATH-500 and 349/362 on GSM8K. Its measured speedups on this rerun were 1.034× and 1.039× respectively. The original seven-model figure uses the original paired measurements. [Uninstrumented timings and intervals](timing.csv)

The fixed-width implementation writes each new key and value at its device-side position, masks unused positions and captures a separate graph for each working depth and input width. Prompt processing and capture stay outside the decode timer. Fixed-width eager and graph replay agreed on **all 64 output sequences per decoding method**, as well as proposal counts, hits and sequential loop steps. Changing from the native attention shape to fixed width changed some BF16 paths. For MATH-500, fixed-width and native outputs matched on 27/32 AR requests and 28/32 speculative requests. On GSM8K they matched on 27/32 and 24/32. These short-window results measure latency and sequence agreement. Full-solution accuracy under the new implementation remains unmeasured. [Runtime and output checks](../../bench_dory_decode.py)

### An optimization that preserves the original attention and output sequences

An independent paired run captured only the position-independent MLP sublayers. Attention kernels, their sequence lengths, the KV cache and greedy control flow stayed native. Each of the 32 AR and 32 speculative outputs on each dataset reproduced its original sequence exactly, as did every request's acceptance and loop counters.

| Runtime in this paired control | GSM8K AR / speculative (s) | GSM8K speedup | MATH-500 AR / speculative (s) | MATH-500 speedup |
|---|---:|---:|---:|---:|
| Original eager runner | 1.195 / 1.166 | 1.025× | 1.201 / 1.173 | 1.024× |
| MLP-only CUDA Graph | 0.817 / 0.839 | 0.973× | 0.821 / 0.849 | 0.967× |

MLP replay makes both decoding methods finish sooner and benefits the one-token baseline more. Here the faster choice is ordinary decoding. Taken together, the controls identify both a removable dispatch cost and a limited margin for a serial one-loop draft. A production pipeline that overlaps draft and verifier would need its own measurement. [Paired control and intervals](mlp_control.csv)

## Reproduction

Archived prompt hashes, token IDs and counters are checked against the seven-model study. Each request's configurations run in rotated order on one NVIDIA L20X, with BF16 weights and the original full-depth verifier. Each dataset was split across four cards. The graph experiment and MLP control used independent timing runs. The geometry for masked KV covers the longest prompt and its output budget in each dataset. The entire workload fits the released sliding-attention window. [Model and runtime revisions](../convergence_infra/environment.json) · [GSM8K split](../draft_depth/protocol.json) · [MATH-500 prompts](../math_draft_transfer/protocol.json)

Run the following in the benchmark environment from the repository root. Replace the dataset with `gsm` to repeat the GSM8K arm. Add `--shards 4 --shard 0` through `--shard 3` for the four-card layout. The scorer reads the eight shards for each timing experiment from this directory.

~~~bash
python study/bench_dory_decode.py "$DORY_WEIGHTS" math
python study/bench_dory_decode.py "$DORY_WEIGHTS" math --mlp-control
python study/score_dory_decode.py
~~~
