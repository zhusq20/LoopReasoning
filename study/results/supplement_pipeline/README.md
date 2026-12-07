# Pipeline decoding across seven recurrent checkpoints

The results report gives per-model timings, acceptance, step counts, exact token matches and paired accuracy changes. A separate timing study investigates the cases in which block verification outperforms the pipeline. [Results and tables](RESULTS.md) · [Pipeline cost analysis, Chinese](COST_ANALYSIS_zh.md)

## E1. A single shallow proposal with full per-loop KV

After reading the worked examples and the question, the full model chooses its most probable first token. A token is one piece of text processed by the model, sometimes a digit or part of a word. At each new position the draft loop chooses its most probable next token. While the full model finishes that position, the proposed token can begin its own loops. A match commits the proposal. On a mismatch the scheduler discards the speculative suffix and continues from the full model's choice. All measurements use greedy decoding, one request, and eager execution on an NVIDIA L20X. The target retains a separate attention history at every recurrent loop. Attention in the shallow output stage has its own history for Huginn, Parcae, Dory and Inkling. The implementation bounds concurrent positions by the ceiling of the full depth divided by the draft depth. [Scheduler](../../loop_wavefront.py) · [Dense model caches](../../wavefront_cache.py) · [Inkling caches](../../wavefront_inkling.py)

The packed normalization kernel reproduces the reference FP32 reduction order at each position, including Inkling attention heads. Both Inkling checkpoints run first-pass and later-pass positions together through the recurrent projections and experts. First-pass positions bypass message gating. One kernel writes convolution history and applies the short filter to all active rows, with separate arithmetic for fixed and input-dependent filters. Another applies the message gates to every eligible row. On rejection the replacement overwrites the abandoned state before it is read. The decoder keeps the single-vector FP32 router projection, the original inner-product shapes in residual attention and each position's true attention prefix. Parcae's query/key head normalization and narrow value-embedding gate also use the serial position shape. [Normalization](../../wavefront_norm.py) · [Inkling history](../../wavefront_inkling_cache.py) · [Inkling convolution and message operations](../../wavefront_inkling_ops.py) · [Numerical and rollback tests](batching_checks.json)

The standard replay feeds the first 16 tokens of eight reference solutions and compares the next-token choice to incremental serial decoding at all candidate depths. Both Inkling checkpoints also repeat the first four GSM8K short generations at loop 1 and compare the complete token IDs against a fresh incremental serial run. These four previously examined items include the observed discrepancy on question 224. All seven checkpoints must pass the standard replay and both Inkling checkpoints must pass the regression before timing this run. The model-specific engine source digest and GPU UUID in each paired record identify its execution. [Runner](../../bench_wavefront.py) · [Per-question records](e1/)

The reported pipeline depth is fixed at loop 4 for Huginn and loop 1 for both Inkling checkpoints, as specified for the final comparison. For Dory, Parcae and the two Ouro checkpoints, the depth minimizes total pure decode time on the original 16 GSM8K calibration problems. The empirical calibration winners are also recorded for all seven models. The non-pipelined arm uses its previously frozen depth. The hashed, sorted pairs of original question IDs and tokenized prompt checksums are preserved for independent verification. [Frozen prompt digests](e1_reference_prompts.json)

Each held-out question runs all three arms on the same GPU with cyclically rotated order. Each of 32 GSM8K and 32 MATH-500 questions contributes exactly 24 generated tokens, including the first prefill prediction, excluding the prompt and continuing through any stop symbol. Timing starts after prefill and covers the remaining 23 tokens. The first 16 held-out GSM8K questions are also decoded to the original stopping rule or a cap of 256 output tokens, counting the first token and any emitted stop symbol. [Reported depth policy](depth_policy.json) · [GSM8K protocol](../draft_depth/protocol.json) · [MATH-500 prompts and order](../math_draft_transfer/protocol.json)

**Figure 9c. Decode speedup from a pipelined shallow proposal.** Filled bars show the ratio of total serial to pipelined decode time. Open circles show the serial to non-pipelined ratio measured in the same run using the original frozen non-pipeline depth. Bars carry paired 95% bootstrap intervals over 5,000 resamples of whole questions within each benchmark. The gray tick gives the theoretical sequential-loop ceiling at the reported pipeline depth. Dory runs two full loops and drafts after the first, giving a ceiling of 2. The achieved time ratio also reflects attention, projection, readout and scheduling costs. [PDF](figure9c.pdf) · [PNG](figure9c.png) · [LaTeX figure environment](figure9c.tex) · [Plotting code](../../score_pipeline_supplement.py)

Acceptance divides the number of matching proposals by the number submitted to the full verifier. Discarded descendants that never reach verification are excluded. The loop ratio γ is the full depth times all emitted post-prefill tokens divided by all sequential recurrent steps, counting a step once when several positions advance together. The sequence match fraction compares entire token-ID lists. The position match fraction in the data compares post-prefill token IDs at equal indices, counting any unmatched tail in the denominator. The long-answer table also reports a throughput ratio to account for differences in output length. [All E1 metrics](e1.csv)

## E2. Separating cache sharing from pipelining

Each model reads the three original examples and a GSM8K question, then greedily writes a solution up to 256 generated tokens, including the first token and any stop token. All five arms use full per-loop prompt KV. Only the treatment of generated history changes. For Ouro-1.4B, A uses serial decoding and full KV, B uses serial decoding and shared pass-2 KV, C uses full KV and a pass-2 pipeline, D uses full KV and a pass-1 pipeline, and E uses shared pass-2 KV and a pass-2 pipeline. Ouro-2.6B runs A, B and E. All arms for a question run on the same GPU. Within each shard the starting arm rotates across questions. The 512 question IDs reproduce the original independent confirmation set. [Runner](../../bench_joint_loop.py) · [Original confirmation protocol](../loop_infra/protocol.json) · [Per-question output hashes and timings](e2/)

Decode speed compares total post-prefill wall time. The throughput comparison accounts for actual token counts; both exclude the first token from throughput. Accuracy uses the original numerical answer parser and includes all 512 questions. The paired accuracy interval combines simultaneous Clopper–Pearson bounds on corrections and newly wrong answers using the original conservative procedure. Sequence identity compares hashes of complete token-ID lists. The memory measurements are the allocated attention KV tensors, with the generated buffer sized for the 256-token cap. C versus D holds full KV constant when measuring the draft-depth cost. D versus E measures the net effect of changing both depth and history. [Arm totals](e2_arms.csv) · [Paired comparisons](e2_pairs.csv)

## E3. CUDA Graphs and concurrent requests

Ouro-1.4B reads the original 128 GSM8K prompts in fixed cohorts of 1, 4 or 16 requests, with all requests in a cohort submitted together. The serial arm runs four loops. The two pipeline arms draft after one or two loops and allow up to four or two live positions per request, respectively. Each arm uses the same native vllm-rlt stage scheduler, Triton paged attention, BF16, greedy selection, full-depth verification and CUDA Graphs. Every request emits exactly 24 tokens, including the first and any stop symbol, excluding the prompt. A synchronized barrier checks that every request has produced exactly its first token. Aggregate decode throughput divides the remaining 23 tokens per request by cohort decode time. End-to-end throughput includes prefill. Every measured cohort replays recurrent CUDA Graphs; one-time captures are warmed and excluded. Uncertainty resamples paired cohorts because concurrent requests share the same clock. Concurrency 16 has eight independent timing units. [Benchmark code](../../bench_graph_pipeline.py) · [Cohort outputs, timing and replay counters](e3/) · [E3 estimates](e3.csv)

## Reproduction

E1 and E3 use PyTorch 2.8.0+cu126, Transformers 5.24.1, Triton 3.4.0 and the pinned vllm-rlt submodule. Parcae uses the released implementation and tokenizer. E2 uses PyTorch 2.6.0+cu126, Transformers 4.56.2 and FlashLoop's packed projection weights. All seven weight files or shard sets were checked against their recorded SHA-256 hashes. E1 and E3 use the same L20X GPU type as E2. Inkling serial decoding, block verification and prefill use the released Transformers short convolutions. Packed pipeline decoding uses the fused single-token implementations described above. Each timing process owns its device. [GPU assignments and software versions](environment.json) · [Pinned checkpoint checksums](../convergence_infra/environment.json) · [E2 implementation revision](../loop_infra/protocol.json)

From the repository root, select the environment above for each command. Set `MODEL` to the protocol's model name, `WEIGHTS` to its checkpoint directory and `PYTHONPATH` to include the pinned vllm-rlt and Parcae source roots for E1/E3 or the FlashLoop source root for E2. Use a fresh output directory to obtain independent timings.

```bash
mkdir -p "$OUT"
python study/check_wavefront_batching.py --out "$OUT/batching_checks.json"
# Run the next command for every checkpoint before starting calibration.
python study/bench_wavefront.py "$MODEL" "$WEIGHTS" --out "$OUT/e1" --phases check regression
python study/bench_wavefront.py "$MODEL" "$WEIGHTS" --out "$OUT/e1" --phases calibration test math solutions
python study/bench_joint_loop.py --model "$OURO_14B" --confirm --count 512 \
  --arms full shared pipe2 pipe1 joint --out "$OUT/e2/ouro-1.4b-all.csv"
python study/bench_joint_loop.py --model "$OURO_26B" --confirm --count 512 \
  --arms full shared joint --out "$OUT/e2/ouro-2.6b-all.csv"
for b in 1 4 16; do
  for d in 0 1 2; do
    python study/bench_graph_pipeline.py "$OURO_14B" "$OUT/e3/b$b-d$d.jsonl" --batch "$b" --draft "$d"
  done
done
python study/score_pipeline_supplement.py --out "$OUT"
```

The historical E1 cost controls use the frozen pre-optimization engine and the corresponding serial samples. Their timings describe the earlier implementation. [Previous paired records](before_batching/e1/) · [Previous figure](before_batching/figure9c.pdf) They time both decoders on the first four GSM8K held-out prompts with identical serial-generated prefixes. The pipeline controls also replay all shallow proposals. A separate reference replay, stage-event run and three-live-position kernel trace examine numerical agreement and operation costs. Run the diagnostic once per model in the E1 environment, then summarize the collected records.

```bash
python study/diagnose_wavefront_cost.py "$MODEL" "$WEIGHTS" --results "$OUT"
# Re-run this command for the two Inkling checkpoints to partition recurrent and other costs.
python study/diagnose_wavefront_cost.py "$INKLING_MODEL" "$INKLING_WEIGHTS" --results "$OUT" --inkling-stages-only
python study/score_pipeline_supplement.py cost --out "$OUT"
# Run this on Huginn and both Inkling models to reproduce the before/after kernel counts.
python study/diagnose_wavefront_cost.py "$MODEL" "$WEIGHTS" --results "$OUT" --formal-kernels
```
