# Reproducing the review experiments

See [the results and interpretation](../../REVIEW_RESULTS_zh.md). Run from the repository root. W1.2 uses the original Figure 2a questions from `data.lookup(3, 1000 + table, True)`. W1.3 uses the original Figure 3b entity-only intervention and held-out split. W2 uses the longer, independent 50-row questions. No question IDs are shared across these three experiments.

## Recompute from the archived predictions

The first two commands recompute W1.1, including the positive control on the exact same five choices. The second command verifies that the control reaches the correct entity at each of its first three passes. The remaining commands rebuild the W1.2 map, both intervention summaries and the W2 tables and figures. They need no model files. The layer analysis imports the model code and uses the Python environment below even in CPU mode.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python study/audit_review_evidence.py
CUDA_VISIBLE_DEVICES="" python study/review_changed_control.py
python study/score_review_layers.py
python study/score_review_edits.py
python study/plot_review_layers.py
python study/score_lookup_replay.py
python study/plot_lookup_replay.py
```

The [W2 instructions](../lookup_replay/README.md) include input reconstruction and checks against an independent forward for every pass count in the first batch of each 12-hop shard.

## Repeat inference and fitting

Use the local weights and environment from the [lookup replay](../lookup_replay/README.md), with Python 3.12.16, PyTorch 2.8.0+cu128, Transformers 5.24.1, Accelerate 1.16.0, PyArrow 26.0.1, NumPy 2.2.6 and pandas 3.1.2. The original plotting environment used Matplotlib 3.10.9. The bridge adapter imports the checked-out vllm-rlt package. Set WEIGHTS to the release directory. Use a fresh temporary directory for intermediate states (about 3.2 GiB). A single GPU can run the shards serially. The recorded runs used independent NVIDIA L20X devices with BF16 inference. The final answer is scored over the five letters only in W1.2 and W1.3.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CACHE=$(mktemp -d)
python study/verify_lookup_replay.py --weights "$WEIGHTS"
for s in 0 1; do
  python study/review_layers.py "$WEIGHTS" --cache "$CACHE" --shard "$s" --shards 2
done
python study/score_review_layers.py --cache "$CACHE"
for s in 0 1; do
  python study/edit_review_layers.py "$WEIGHTS" --cache "$CACHE" --shard "$s" --shards 2
done
for s in 0 1 2 3; do
  python study/restore_review_bridge.py "$WEIGHTS" --dest "$CACHE" --shard "$s" --shards 4
done
python study/score_review_edits.py --cache "$CACHE"
python study/plot_review_layers.py
```

## Reading the files

- [protocol.md](protocol.md) records both onset definitions and the choice of intervention sites. [selection.json](selection.json) records the code versions and development results. The scoring script checks the existing selection before evaluating the test predictions. [verification.json](verification.json) records a second extraction with four shards after renaming a local variable. All 375 batch files were byte-identical and the selection sites and scores were unchanged.
- [test_predictions.jsonl.gz](test_predictions.jsonl.gz) uses zero-based table IDs 2500–2999. The two lists of predictions each have 120 rows in execution order and three entity indices per row. The classifier labels index the five names in the corresponding domain. [grid.csv](grid.csv) gives accuracy fractions, pointwise 95% intervals, a simultaneous lower band and permuted-label accuracy. [onset.csv](onset.csv) lists the first crossings. [boundary_check.csv](boundary_check.csv) separately compares the earlier shared readout on both message blocks against its rerun. The two readout designs have different inputs.
- [cases.csv.gz](cases.csv.gz) stores both interventions for 1,000 queries. The columns probe, next and answer are the immediate classifier, the next-hop classifier at pass five and the pass-five answer letter index. Suffixes orig and cf give the original and paired targets. The answer margin is the paired logit minus the original logit. [effects.csv](effects.csv) compares the intervention with random noise of the same norm. Only the 500 test tables count toward these comparisons. The first batch retains eight development rows as padding context for the same execution shapes, with independent attention and no cross-table pairing.
- [The restoration protocol](../review_restore/protocol.md) identifies the restored positions. [Cases](../review_restore/cases.csv.gz) include both original question branches and restoration on the final-answer branch only. [Replay agreement](../review_restore/replay.csv) uses per-question letter predictions. [Switches](../review_restore/switches.csv) require a change to the target. [Effects](../review_restore/effects.csv) count all selections, including pre-existing ones. [Contrasts](../review_restore/contrasts.csv) subtract the effect with the reference restored from the specified comparison. [Transitions](../review_restore/transitions.csv) follow individual predictions.
- Both intervention summaries use paired percentile intervals over 10,000 bootstrap samples. Differences and interval endpoints marked pp are in percentage points. Only the simultaneous lower band in the probe grid adjusts for searching across positions.
