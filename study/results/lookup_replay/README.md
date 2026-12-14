# Reproducing the lookup replay

The [Chinese research note](../../LOOKUP_REPLAY_zh.md) covers interpretation. The [protocol](protocol.md) records the primary comparison and the supplementary checks. The original Think Fast question set is available by request according to [the authors](https://arxiv.org/html/2606.07157v4). These files contain our own questions.

## Recompute the statistics without a GPU

Run from the repository root. Analysis used Python 3.10.16, NumPy 1.23.5, Beautiful Soup 4.12.3, Matplotlib 3.10.9 and Requests. Inputs and predictions are already packaged.

```bash
python study/score_lookup_replay.py
python study/plot_lookup_replay.py
python study/verify_lookup_replay.py --chart
```

The last command checks the 50 point estimates and both endpoints against the live [TML chart](https://thinkingmachines.ai/news/inkling-2-mini/#mini-multi-hop-lookup). It also accepts `--html path/to/tml.html` for a saved copy. All score and plot calculations are offline.

## Generate the inputs

```bash
python study/build_lookup_replay.py
python study/build_lookup_replay.py --twelve
python study/build_lookup_sensitivity.py
```

The first command extracts the public instructions and question pattern from [Appendix D.25](https://arxiv.org/html/2606.07157v4#A4.SS25). An optional `--paper path/to/2606.07157v4.html` reads a saved page. The scripts check the reference path by parsing each rendered table, along with uniqueness, domain consistency and the gold letter. They will refuse to overwrite an existing input with different bytes. Use the packaged files for exact input hashes across Python and zlib versions.

| Input and run directory | Arm | Questions | Comparison |
|---|---|---:|---|
| paired | legacy | 1,000 | Rerun of the local 5-row generator with its original chat input |
| paired | layout | 1,000 | Same mappings, entities and choices with D.25-style instructions, question and table formatting |
| sensitivity | inline | 1,000 | Same as layout with inline arrow pairs inside each table |
| diagnosis | names | 300 | At hops 3, 4 and 6 rename each entity consistently in layout |
| diagnosis | expanded | 300 | Retain the five paths and interleave 45 unused rows per table in names |
| fresh | new | 5,000 | 500 independently drawn mappings per hop, 50 rows |
| twelve | new | 500 | [12-hop extension](twelve_protocol.md) for W2, with City and River added to avoid revisiting a domain. Six shards and the same eight pass counts as fresh. The original all-hop aggregates still cover 1–10 only |
| fresh | new100 | 1,000 | First 100 per hop from new, a subset with no additional inference |
| sensitivity | half | 1,000 | Keep 25 rows per table on new100, including all paths to the five choices |
| sensitivity | lead | 1,000 | Identical to half with an extra answer lead-in before generation |
| validation | half400 and lead400 | 800 | Two 25-row variants of the remaining 400 six-hop questions. half500 and lead500 include the original 100 |
| sanity | new | 3 | Separate forward checks, excluded from all statistics |

The `pair` field links variants to the old integer ID or new string ID. The original letters, option positions and paths are kept across width changes. Old and new datasets have no item-level correspondence.

## Repeat inference on eight GPUs

Use a clean copy of the repository for fresh inference. The destination for each suite should start without previous predictions or run manifests. Keep the seven input files ending in `.jsonl.gz` directly under this directory. The per-shard files are resumable. Use an environment with Python 3.12.16, PyTorch 2.8.0+cu128, Transformers 5.24.1, Accelerate 1.16.0 and Tokenizers 0.23.3. The original workers used NVIDIA L20X GPUs with native BF16 and grouped matrix multiplication. `WEIGHTS` points to the local release directory, not a model name. The download and verification steps below use the repository and file hashes from [the weight manifest](../inkling_moe/weights.json).

```bash
export WEIGHTS=/path/to/TML-d24-varloop-research
hf download thinkingmachines/TML-d24-varloop-research --revision 657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2 --local-dir "$WEIGHTS"
python study/verify_lookup_replay.py --weights "$WEIGHTS"
bash study/run_lookup_replay.sh "$WEIGHTS" /tmp/lookup-replay-logs
python study/verify_lookup_replay.py --logs /tmp/lookup-replay-logs
python study/score_lookup_replay.py
python study/plot_lookup_replay.py
```

The first forward processes the complete prompt at the maximum pass count. Earlier exits reuse the pre-loop and shared layers and run the native six post-loop layers with separate caches. Decoding clones the key, value and convolution state for each depth. The `--check` batches require exact equality of the first answer's entire logit vector against a separate model call at each pass count and identical greedy outputs through stopping. [verification.json](verification.json) lists those checks. Comparisons are made within the same batch, precision and implementation. Results can depend on batching and numerical kernels.

Transformers may issue a generic warning about ModelOpt. The special conversion for `inkling2_loop_text` in Transformers 5.24.1 uses `Inkling2LoopDequantizeExperts` for both expert projections. The loader requests BF16 and rejects any nonempty loading diagnostics. The checks establish agreement with this public implementation only.

## Outputs

Each suite's `predictions.jsonl.gz` stores all generated IDs, trimmed text, stop status, the decoded first piece, the five option logits and the full log normalizer by requested pass count. `length` counts the input pieces including the assistant header. At most six new pieces are generated, counting the stop and excluding the prompt. Each `run_00.json` records the SHA-256 of the input and inference source plus batch, device and library settings. Raw shards, if present, must agree with the archive.

- [accuracy.csv](accuracy.csv) includes full answer accuracy, Wilson intervals, first-piece accuracy, accuracy restricted to the five letters, format validity, stopping rate, gold probability over the vocabulary and gold probability conditional on the five letters.
- [gains.csv](gains.csv) and [contrasts.csv](contrasts.csv) report paired changes within an arm and between arms. The two counts give wrong-to-right and right-to-wrong transitions. Intervals use 20,000 resamples of the paired differences within each hop. All intervals are pointwise.
- [first_piece_gains.csv](first_piece_gains.csv) repeats the 5 to 10 comparison using only the first generated piece. It measures sensitivity to punctuation following the answer.
- [width_effect.csv](width_effect.csv) measures the change in 5-to-10 gains after reducing table width. Both widths and depths are resampled together within question.
- [gain_differences.csv](gain_differences.csv) gives the exploratory difference in improvements for hops 5–8 minus 1–4, with independent resampling across hops.
- [comparison.csv](comparison.csv) aligns all settings by hop and pass count. Blank cells were not tested. The old archive and TML values are external aggregates and never enter paired intervals.
- [letters.csv](letters.csv) and [balanced.csv](balanced.csv) show letter bias and mean accuracy giving all five correct letters equal weight, with paired resampling within gold letter.
- [horizon.csv](horizon.csv) gives the length of the consecutive prefix starting at one hop with accuracy at least 50%. [first50.csv](first50.csv) records the first measured pass count crossing that threshold, leaving unreached cells blank.

CSV rates and changes are fractions. The [TML source CSV](../khop/official_varloop.csv) uses percentages. Each figure in [figures](figures) has a PDF, PNG, independent English note and LaTeX snippet. Use the repository root as the LaTeX graphics root.
