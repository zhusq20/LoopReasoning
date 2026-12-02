# Sharing attention history in the prompt and the answer

Each model reads three worked examples and one GSM8K test question. A token is a piece of text processed in one step, such as a digit or part of a word. Each model computes the entire prompt at its full decoding depth. Its highest-probability next token starts the answer. On each subsequent step it reads its last output token and chooses the highest-probability next token again. The four layouts differ in what each recurrent attention layer keeps after it finishes a position.

| Layout | Worked examples and question | Earlier tokens in the generated solution |
|---|---|---|
| Per-loop KV | Each loop keeps its own keys and values | Each loop keeps its own keys and values |
| Share output only | Each loop keeps its own keys and values | All loops read the final loop’s keys and values |
| Share prompt only | All loops read the final loop’s keys and values | Each loop keeps its own keys and values |
| Share both | All loops read the final loop’s keys and values | All loops read the final loop’s keys and values |

The current token always uses its own keys and values at the current loop. Sharing is within one physical attention layer, across its visits. Attention layers outside the loop retain their own history. Inkling convolution states stay separate for every visit. The 128 question IDs, three-shot template, tokenizers, stochastically initialized model states, full decoding depths, BF16 precision and batch size one match the archived endpoint comparison. The first output token matches across all four layouts on every question. [Question manifest](../gsm128/protocol.json) · [Template and stop conditions](../../kv_rounds/protocol.json) · [Model revisions and runtime](../../convergence_infra/environment.json)

Generation stops at EOS, a blank line, the start of a new question (`\nQ:` or `\nQuestion:`), or 256 output tokens. The output length includes all emitted tokens through the stop, including the delimiter or EOS when emitted, and excludes the prompt. The final emitted token is never fed back. A solution of length $L$ therefore occupies $L-1$ generated cache positions. Scoring uses the last explicit numerical answer introduced by “the answer is”, “the final answer is”, or `####`. The grader counts a missing answer as incorrect. At the length cap it also rejects a number that ends the output, where more digits could have followed. [Generation](../../../bench_partitioned_kv.py) · [Answer extraction](../../../kv_rounds.py)

## Measuring resident attention KV on the GPU

The allocator keeps prompt and output banks separately. It allocates each prompt bank at the exact prompt length and grows output storage in blocks of 16 positions. The checkpoint receives the complete attention history on every step. We sum `untyped_storage().nbytes()` over distinct CUDA storage addresses holding persistent keys and values. This includes attention outside the loop. Decoder weights, short-convolution states, allocator pool slack, temporary concatenation and activations are outside the reported KV footprint. Reading the prompt still uses full per-loop KV in all four conditions. These numbers describe storage during decoding, after that prompt pass.

For both new mixed layouts the free-generation run records the resident bank bytes at its own stop. For the two archived endpoint layouts we allocate the same GPU banks at the actual prompt and output lengths recorded for each question. We also reproduce both endpoints by free generation for one complete question on every checkpoint and verify the tokens, stops, scores and bytes. The 256-slot measurement exactly matches the original measured resident bytes for all endpoint requests. A second pass uses the prompt and output lengths of all four layouts to allocate only their persistent KV banks on the GPU. It takes the difference in `torch.cuda.memory_allocated()` relative to the same process immediately before allocation, then checks that releasing the banks restores the original reading. The tensor shapes and dtypes come from a real checkpoint prefill. The main figure uses these CUDA allocator deltas and averages $100(1-B_{i,\mathrm{layout}}/B_{i,\mathrm{per\ loop}})$ over questions, with both sizes taken at their own stops. An output that grows longer after sharing can reduce these savings. Paired resampling uses the same question indices for both sizes.

The [numeric table](../../infra_figures/kv_partitions.csv) gives the CUDA allocator delta (`cuda`) and four tensor-storage footprints and the corresponding mean paired savings. `live` uses the actual output lengths with 16-position allocation blocks. `exact` packs each layout’s own final cache to its exact occupied length. `matched` gives each layout exactly as many output slots as the per-loop solution actually consumed on that question. `reserve` allocates exactly 256 output slots for each layout. `*_mib` is the arithmetic mean of the per-request footprints in MiB. `*_saved_pct` is the arithmetic mean of the per-question percentage savings. At matched length let $P$ be the number of prompt positions, $G$ the number of occupied output positions, and $b_f$ and $b_s$ the measured per-position attention KV bytes with independent and shared loops. Output-only sharing then saves $(1-b_s/b_f)G/(P+G)$ of the tensor storage. The prompt still uses $b_fP$ bytes. An answer that takes few tokens can therefore show a small whole-request saving even when sharing substantially reduces the storage added by each output token. The memory byte counts and the paired accuracy changes can be recomputed from the raw JSONL shards. [Summary and figure preparation](../../../prepare_infra_figures.py)

## Implementation controls

An independent implementation keeps separate KV storage for every loop and explicitly copies the last loop’s KV into the designated slice. For each checkpoint and each mixed layout, we compare all vocabulary logits on 24 steps for each of two question prefixes. Both implementations read exactly the same tokens, cross the first 16-position reallocation, and must agree on the first token after prefill. All 672 post-prefill logit vectors match bit for bit. Each `check-*.json` file records these comparisons. The 256 complete mixed-layout Ouro 1.4B outputs also match the earlier independent-copy experiment token for token. [Independent-copy check](../../../check_partitioned_kv.py) · [Earlier Ouro and Parcae audit](../zero_audit/README.md)

## Reproduction

Run the measurement commands below once per checkpoint using the matching local weights and the [runner environment](../../convergence_infra/environment.json). The generator reads the two completed endpoint archives, `../gsm-*.jsonl` and `../gsm128/gsm-*.jsonl`. Use `--shards N --shard I` for disjoint GPU workers; each parallel worker resumes its own output file. Set `--out` on the measurement commands to write an independent run to a fresh directory. Then regenerate the tables and the native LaTeX figures from the repository root. [Figure files and build commands](../../infra_figures/README.md#rebuilding-the-figures)

```bash
python study/bench_partitioned_kv.py "$MODEL" "$WEIGHTS"
python study/check_partitioned_kv.py "$MODEL" "$WEIGHTS"
python study/check_partitioned_kv.py "$MODEL" "$WEIGHTS" --allocator
python study/prepare_infra_figures.py
```
