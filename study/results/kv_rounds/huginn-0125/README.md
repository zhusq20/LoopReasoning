# Which of Huginn's 32 passes supplies useful generated KV?

Huginn reads the project's three worked examples and one GSM8K question. Every prompt and output position runs 32 recurrent passes. At each prediction it emits the most likely token from the final output head. A token is one piece of text the model processes at a time. Each model run can emit up to 256 tokens for its solution, excluding the question and including emitted stops.

The full-cache baseline lets each pass read its own history. Each of 32 treatments instead lets all passes read the generated-position keys and values from a designated pass. The prompt keeps per-pass KV, each visit uses its own current-position keys and values, and the prelude and coda maintain their native KV. We hold the 128 questions, their order, per-question initialization and four batches of 32 fixed across treatments. Finished requests stop contributing output immediately. We grade the final explicitly marked numeric answer with the same parser as the original round sweep, including unparseable and capped requests in the denominator. This experiment measures answer quality. [Original question IDs and prompt](../protocol.json) · [Huginn weights and runtime](../../batch_kv/environment.json)

Each raw file contains the 128 emitted sequences, stop reasons, parsed answers, scores, GPU UUID and an eight-position check against a separate single-request decoder under the same donor, with both decoders reading the same committed tokens. File 00 uses full KV. Files 01 through 32 identify the donor with one-based pass numbers. The summary reports per-question gains and losses relative to full KV and paired 95% intervals for each donor individually. The observed maximum over 32 candidates is descriptive. A second table selects the donor on the first 64 manifest questions, breaking ties toward the earlier pass, and then scores it and the terminal donor on the remaining 64. [All donor counts and paired intervals](../donor_accuracy.csv) · [Selection-half and held-out counts](../donor_selection.csv)

Per-loop KV scored 42/128, sharing pass 16 scored 44/128, and sharing pass 32 scored 42/128. Selecting on the first half picked pass 16. On the second half both donors scored 18/64 and full KV scored 19/64. Across the 264 numerical comparisons, 263 top choices agreed with the single-request reference, with maximum relative L2 logit error 1.35%. [Full KV outputs](source-00.json) · [Pass 16 outputs](source-16.json) · [Terminal-pass outputs](source-32.json)

Run from the repository root with the same pinned environment as the serving benchmark. The measurement uses a dedicated L20X. Disjoint source ranges can run on separate cards and write to the same directory.

```sh
export PYTHONPATH=vllm-rlt OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python study/huginn_kv_sources.py "$HUGINN_WEIGHTS" --sources $(seq 0 32)
python study/score_kv_donors.py
```
