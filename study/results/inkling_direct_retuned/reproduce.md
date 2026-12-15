# Reproducing the Inkling three-pass serving experiment

Use the [published variable checkpoint and software versions](../inkling_direct/reproduce.md). Set `WEIGHTS` to the directory ending in `tml-d24-varloop-research`. Run from the repository root. The scorer needs Python 3.11, the project dependencies and Matplotlib for the imported scoring utilities.

## Verify the archive on CPU

The archive includes the per-device records, content-addressed source snapshots, all calibration decisions, timed completions and token IDs for the first permutation of the held-out set. Extract to an empty directory outside the repository.

```bash
export PYTHONPATH="$PWD/study:$PWD/vllm-rlt:$PYTHONPATH"
D=study/results/inkling_direct_retuned
OUT=$(mktemp -d)
cp "$D"/{protocol,measurement_policy,check512}.json "$OUT/"
tar -xJf "$D/raw.tar.xz" -C "$OUT"
python study/score_inkling_retuned.py "$WEIGHTS" --out "$OUT"
for name in measurements.csv windows.csv length_control.csv search.csv comparisons.csv lengths.csv audit.json; do
    cmp "$D/$name" "$OUT/$name" || exit 1
done
```

## Run the measurements on GPUs

Use two idle L20X devices per pair. The separate length comparison uses one device for all eight runs and seed 61203. The original comparison reused the second device of the 56 GiB pair once it finished. The original four searches ran in parallel. Replicates ran on different devices from their corresponding searches. Two replicates were rescheduled after device contention. These commands use the same pair sequentially. The first GPU runs the calibration search and first held-out order. The second GPU runs the same concurrency settings with the other orders. On a fresh run, numerical and timing variation can change the search decisions.

```bash
set -e
export PYTHONPATH="$PWD/study:$PWD/vllm-rlt:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
D=study/results/inkling_direct_retuned
OUT=$(mktemp -d)
cp "$D"/{protocol,measurement_policy}.json "$OUT/"
CUDA_VISIBLE_DEVICES=0 python - <<'PY' > "$OUT/check512.json"
import json, torch
from check_inkling_direct import check
torch.manual_seed(61207)
print(json.dumps([check(64, 448, 512, m) for m in ("independent", "shared", "suffix")], indent=2))
PY
for pair in 56-256 59-256 67-256 59-512; do
    budget=${pair%-*}
    cap=${pair#*-}
    CUDA_VISIBLE_DEVICES=0 python study/bench_peak_serving.py tml-d24-varloop-research "$WEIGHTS" "$budget" --cap "$cap" --ink-direct --out "$OUT"
    CUDA_VISIBLE_DEVICES=1 python study/repeat_inkling_peak.py "$WEIGHTS" "$budget" --cap "$cap" --out "$OUT"
done
CUDA_VISIBLE_DEVICES=2 python study/inkling_length_control.py "$WEIGHTS" --out "$OUT"
python study/score_inkling_retuned.py "$WEIGHTS" --out "$OUT"
```

The matched-device control ran the 256 full and spec points, all four 512 points in reverse order, then the 256 shared and joint points. Starting the separate 512 process with the full method at 45 requests hit an allocator limit before timing began. Starting with the joint method allowed the same 45-request setting to run within budget, as in the reverse-order replication. No concurrency or memory limits were changed.

The benchmark adds `inkling_attention=direct` to the frozen workload in memory for the primary protocol hash. Replicates store the original workload hash and a separate backend field. The scorer checks both formats, replays the calibration algorithm, validates all queue balances and rescoring, and checks for GPU contention and budget violations. It expects the original study design with all selected settings feasible and no confirmation fallback.
