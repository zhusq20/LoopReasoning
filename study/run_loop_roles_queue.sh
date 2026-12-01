#!/usr/bin/env bash
# Usage: run_loop_roles_queue.sh GPU MODEL [MODEL ...]
# Runs collection (experiments 1, 2, 4) and then steering (experiment 3) for each model in order.
set -u
cd "$(dirname "$0")"
GPU=$1; shift
PY=~/.venvs/loopexp/bin/python
LOG=results/loop_roles/logs
mkdir -p "$LOG"
for MODEL in "$@"; do
  case "$MODEL" in
    parcae-770m) PP=/tmp/lk_parcae/src; B=16 ;;
    tml-*|inkling-*) PP=/tmp/lk_transformers_527; B=8 ;;
    dory*) PP=/tmp/lk_transformers_527; B=8 ;;
    huginn-0125) PP=; B=16 ;;
    *) PP=; B=16 ;;
  esac
  echo "$(date) start $MODEL" >> "$LOG/queue_gpu$GPU.log"
  CUDA_VISIBLE_DEVICES=$GPU OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=$PP \
    $PY loop_roles.py "$MODEL" --batch $B --verify > "$LOG/$MODEL.collect.log" 2>&1
  echo "$(date) collected $MODEL exit=$?" >> "$LOG/queue_gpu$GPU.log"
  CUDA_VISIBLE_DEVICES=$GPU OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=$PP \
    $PY loop_steer.py "$MODEL" --batch $B > "$LOG/$MODEL.steer.log" 2>&1
  echo "$(date) steered $MODEL exit=$?" >> "$LOG/queue_gpu$GPU.log"
done
