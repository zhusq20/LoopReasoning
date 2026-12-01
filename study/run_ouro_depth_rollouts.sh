#!/usr/bin/env bash
# Native fixed-depth sampling, with the same tokenizer, scorer and sampler as the original RL runs.
set -euo pipefail
study_root=$(cd "$(dirname "$0")" && pwd)
repo_root=$(cd "$study_root/../../LoopRL" && pwd)
# shellcheck disable=SC1091
source "$repo_root/results/ouro14b-base-rl/early-exit/env.sh"
export CUDA_VISIBLE_DEVICES="$1"
checkpoint=$2
depth=$3
data=$4
output=$5
questions=$6
draws=$7
budget=$8
seed=$9
exec "$PY" "$repo_root/scripts/evaluate_native_2a.py" --checkpoint "$checkpoint" --depth "$depth" \
  --data "$data" --output "$output" --limit "$questions" --repeats "$draws" --max-new-tokens "$budget" \
  --seed "$seed" --seed-key question_id --dtype bfloat16 --attention-implementation bf16-fast \
  --cuda-graph --batch-size 128 --max-running-requests 32 --kv-tokens 65536 --mem-fraction 0.8 \
  --purpose 'Local update diagnosis on separate update and evaluation questions'
