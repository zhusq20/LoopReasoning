# Output throughput under a single-GPU memory budget

The Section 6.3 main result now uses three model-specific memory budgets per checkpoint, independently selected concurrency, and a continuously replenished queue. Each of the 84 primary method points uses one evaluation window and 512 complete answers for scoring. [Updated throughput and concurrency figure, data and Inkling diagnosis](model_budgets/README.md). This page retains the earlier Ouro scheduling controls; the [previous seven-checkpoint finite-queue comparison](continuous/README.md) is archived separately.

Each request reads three worked examples and a GSM8K question, then writes a solution. A token is one piece of text the model processes at a time, as short as a digit or part of a word. We compare how many output tokens a single L20X delivers per second when each method has the same memory allowance. Each pair of points at a given budget and model uses the same physical device. Different budgets use different L20X devices.

![End-to-end throughput on matched queues](held.png)

**Figure 1. Serving the same 64 requests under 10, 14 and 18 GiB budgets.** Each point divides the total number of delivered tokens by total elapsed time across three permutations of the same questions. The bars span the three individual rates. A fixed batch waits until every solution in its cohort has finished. Continuous batching admits the next waiting question as soon as a slot opens. All five curves use full-depth prompt processing and CUDA graph replay for decode. The accompanying CSV also includes fixed batches with drafting, sharing and both enabled. [PDF](held.pdf) · [LaTeX](held.tex) · [All eight configurations](throughput.csv)

![Output throughput with a continuously replenished queue](backlog.png)

**Figure 2. Output throughput with a persistent backlog.** Each model uses the same selected configuration as in Figure 1. Requests cycle through two permutations of the held-out questions. After all initial requests have finished, timing continues for at least 256 scheduler ticks and 16 completions per permutation, with every slot occupied at both boundaries. The count includes emitted tokens from requests in flight and the first tokens produced by replacement prefills. Points pool the two streams by elapsed time. Bars span their individual rates. These ranges describe repeat variation. [PDF](backlog.pdf) · [LaTeX](backlog.tex) · [Timings and completion rates](throughput.csv)

## Measured rates

All four columns use continuous batching. Rates are delivered output tokens per second.

### Identical finite queues

| Checkpoint | Budget (GiB) | Full KV | Full KV + drafting | Shared KV | Shared KV + drafting | Joint / full KV |
|---|---:|---:|---:|---:|---:|---:|
| ouro-1.4b | 10 | 474.9 | 589.8 | 531.5 | 715.3 | 1.51× |
| ouro-1.4b | 14 | 613.9 | 795.2 | 698.4 | 863.9 | 1.41× |
| ouro-1.4b | 18 | 664.3 | 811.8 | 693.6 | 879.0 | 1.32× |
| ouro-2.6b | 10 | 81.6 | 117.8 | 105.7 | 154.2 | 1.89× |
| ouro-2.6b | 14 | 181.0 | 245.5 | 204.4 | 275.7 | 1.52× |
| ouro-2.6b | 18 | 233.4 | 306.1 | 269.0 | 363.3 | 1.56× |

### Persistent backlog

| Checkpoint | Budget (GiB) | Full KV | Full KV + drafting | Shared KV | Shared KV + drafting | Joint / full KV |
|---|---:|---:|---:|---:|---:|---:|
| ouro-1.4b | 10 | 514.5 | 656.6 | 643.9 | 839.7 | 1.63× |
| ouro-1.4b | 14 | 781.9 | 972.1 | 881.7 | 1,076.4 | 1.38× |
| ouro-1.4b | 18 | 906.3 | 1,004.0 | 962.1 | 1,136.2 | 1.25× |
| ouro-2.6b | 10 | 80.1 | 118.8 | 107.7 | 154.3 | 1.93× |
| ouro-2.6b | 14 | 193.4 | 269.4 | 223.6 | 294.4 | 1.52× |
| ouro-2.6b | 18 | 264.7 | 361.6 | 317.1 | 417.5 | 1.58× |

## Configurations and admission

At every model and budget we cross three switches. The two Ouro checkpoints run four loops. The prompt always keeps per-loop keys and values (KV). For generated positions, full KV retains a history for each loop. Shared KV retains the second loop's history for later positions and each loop still uses its own current-position KV. With drafting enabled, loop 2 proposes its most likely next token. Loops 3 and 4 verify that proposal while loops 1 and 2 begin processing the guess in another row of the same forward pass. Each committed token is loop 4's most likely choice under that configuration's KV policy. A mismatch commits the verifier's choice and rebuilds its lower-loop state on the next tick. The acceptance denominator counts proposals that reached verification, including the final verified output. The first token from a prefill has no proposal. We fix the proposal depth at pass 2 and the lookahead at one token for the factorial comparison. A separate single-request experiment also tested an earlier draft and a longer pipeline. [Single-request draft-depth comparison](../supplement_pipeline/e2_arms.csv) All arms use the same BF16 weights and native model, segmented attention, serial prompt prefill and stop detector. [Decode implementation](../../ouro_serving.py) · [Queue and budget implementation](../../bench_serving_budget.py) · [Checkpoint revisions, physical devices and runtime](environment.json)

The horizontal axis is the total device allowance in GiB. We use an exclusive GPU and constrain the PyTorch caching allocator before loading the weights. After CUDA initialization, the allocator's limit is the budget less the observed device use and 0.5 GiB of external headroom. The recorded peak check adds peak allocator-reserved memory to the largest observed difference between device use and allocator-reserved memory. We sample on setup, after graph capture and after a longest-prompt prefill. The finite queue also samples on slot releases. The budget check includes the weight-loading peak. Graph pools, transient attention storage, verifier activations, weights, and prompt and generated KV all consume the allowance. External memory is sampled and the chips physically have more memory than the enforced budgets. The reported peaks are accounting estimates. Configurations that fail allocation or exceed the checked budget are ineligible. [Candidate sizes and failures](tuning.csv) · [Held-out peak estimates, GPU UUIDs and selected slot counts](trials.csv)

Each physical slot reserves 384 prompt positions and 128 output positions. The tokenizer and three-shot template are fixed, and every admission reads its own prompt on the GPU. Calibration uses 48 questions separate from the 64 held-out questions. For each treatment, a one-slot graph and a prefill of the longest prompt across the two manifests estimate the non-slot memory cost. Only calibration-queue timings enter the throughput ranking. We time batches near 50%, 75% and 100% of the estimated capacity, with the sizes rounded down and deduplicated. If the largest candidate fails, we bisect the gap above the largest feasible candidate and time the additional feasible sizes. We choose the highest measured end-to-end rate on the 48-question queue and freeze that concurrency for both figures. This search estimates a practical operating point on this implementation. The backlog panel reuses the finite-queue choice. [Candidate selection](../../bench_serving_budget.py) · [Calibration question manifest](../terminal_kv/gsm128/protocol.json) · [Held-out question IDs](../batch_kv/confirmation_ids.json)

In the CSV files, `full`, `spec`, `shared` and `joint` are the four continuous configurations in the order shown in the rate tables. Their fixed-batch counterparts are `static`, `static-spec`, `static-shared` and `static-joint`.

## Timing and answer scoring

For the matched queue all requests are available at time zero. The timer starts before the first real prefill and ends after the last request finishes and the GPU synchronizes. It includes initial admission, every subsequent prefill, drafting, verification and repair, stop detection, slot replacement and final drain. Tokenization, one-time model loading, graph capture and retrospective scoring occur outside the timer. Both figures count actual emitted output including first tokens and emitted stop tokens. Prompt tokens, padding computation and discarded guesses contribute no output. A solution ends at EOS, the solution delimiter or 128 emitted tokens. A denominator of 64 includes all capped and unparseable answers. The tables also report completed requests/s, mean output tokens per completed solution and, on the finite queue, correct answers/min and the number of capped answers in the first order. [Individual trials](trials.csv) · [Raw inputs, stops, emitted IDs and scores for one point](ouro-1.4b/14GiB/held-0-joint.json)

All treatments use the same question order within a repeat. Seeds 61201, 61202 and 61203 permute the same 64 questions. Within each measurement block the second repeat reverses the treatment order and the third rotates it. Static drafting and sharing variants run as a second block on the same card. The paired table uses individual questions from the first permutation for answer quality. It gives correct-to-wrong and wrong-to-correct counts and a conservative paired 95% interval. The three orders provide repeated timings of 64 distinct questions. All 64 are held out from concurrency calibration. Seven also appeared in the earlier KV-donor sweep. The summary separately scores the 57 questions outside both selection sets. For the larger 512-question quality comparison at a 256-token cap, see the single-request measurements. [Paired contrasts and ratio ranges](paired.csv) · [512-question results](../supplement_pipeline/e2_arms.csv)

## Numerical check and reproduction

The verifier check compares each committed top choice with sequential four-loop decoding under the same KV policy, matching BF16 matrix multiplication shapes. It forces wrong guesses, poisons unused KV storage and recycles slots at different ages. All 1,566 of 1,566 committed tokens matched across the two checkpoints and two layouts. The checks included 120 deliberately wrong proposals and 8 slot replacements at the output cap. The ordinary serving arms use each selected concurrency's native batch shape, which can change a close BF16 top choice. [Ouro-1.4B check](ouro-1.4b/14GiB/check.json) · [Ouro-2.6B check](ouro-2.6b/14GiB/check.json) · [Check implementation](../../check_serving_budget.py)

From the repository root, set MODEL to either Ouro checkpoint key, WEIGHTS to its local directory and BUDGET to 10, 14 or 18. Use a fresh OUT directory and an exclusive L20X. Keep the physical GPU fixed for each model-budget combination. Run the four commands below for each combination, with the numerical check needed only once per model at 14 GiB. Regenerate the figures after both models have completed every budget.

```sh
export PYTHONPATH=vllm-rlt OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python study/bench_serving_budget.py "$MODEL" "$WEIGHTS" 14 --out "$OUT" --check
python study/bench_serving_budget.py "$MODEL" "$WEIGHTS" "$BUDGET" --out "$OUT" --include-fixed-baseline
python study/bench_serving_budget.py "$MODEL" "$WEIGHTS" "$BUDGET" --out "$OUT" --backlog
python study/bench_serving_budget.py "$MODEL" "$WEIGHTS" "$BUDGET" --out "$OUT" --static-ablations
python study/score_serving_budget.py --out "$OUT"
```

## Archived operator traces

The 20 full Chrome operator traces in `model_budgets/`, `inkling_kv_optimized/` and `inkling_kv_optimized_v2/` are stored as adjacent `.trace.json.gz` files. Compression preserves every original byte. The [archive manifest](trace_archives.csv) records each original path, archive path, uncompressed and compressed byte counts, and the SHA-256 checksum of the original content. Every archive was decompressed and checked against its source before commit.

To restore one trace from the repository root while retaining its archive:

```sh
gzip -dk study/results/serving_budget/model_budgets/inkling-2-mini/59GiB/operators-full.trace.json.gz
```

The uncompressed traces are ignored by Git. The adjacent operator-summary JSON files remain directly readable without decompression.
