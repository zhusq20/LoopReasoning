#!/usr/bin/env bash
# Run from any directory. The Python on PATH must have the GPU dependencies.
# Use a separate checkout/output tree for a new model or a different environment.
set -euo pipefail
cd "$(dirname "$0")/.."
weights=${1:?Pass the path to the pinned local TML-d24-varloop-research release}
logs=${2:-study/results/lookup_replay/logs}
mkdir -p "$logs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run_shards() {
    local name=$1 i pid failed=0 first=0 count=8
    local -a pids=()
    shift
    if [[ "$name" == validation ]]; then first=1; count=7; fi
    if [[ "$name" == twelve ]]; then count=6; fi
    for ((i=0; i<count; i++)); do
        CUDA_VISIBLE_DEVICES=$((first+i)) python -u study/lookup_replay.py "$name" --weights "$weights" \
          --shard "$i" --shards "$count" "$@" >"$logs/${name}_$i.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if (( failed )); then
        echo "A shard failed. Check $logs/${name}_*.log" >&2
        return 1
    fi
}
run_shards paired --tokens 8800 --batch 38
run_shards diagnosis --tokens 11900 --batch 36
run_shards fresh --tokens 11600 --batch 28 --depths 1 2 3 4 5 6 8 10 --check
run_shards sensitivity --tokens 11500 --batch 36 --check
CUDA_VISIBLE_DEVICES=0 python -u study/lookup_replay.py sanity --weights "$weights" \
    --tokens 11600 --batch 28 --depths 1 2 3 4 5 6 8 10 --check >"$logs/sanity_0.log" 2>&1
run_shards validation --tokens 11500 --batch 36
run_shards twelve --tokens 11600 --batch 28 --depths 1 2 3 4 5 6 8 10 --check
