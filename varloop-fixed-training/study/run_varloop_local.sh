#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHON="$PWD/../.venv-varloop/bin/python"
export MODEL_DIR="${MODEL_DIR:-$PWD/../../models/tml-d24-varloop-research}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,2,9}"
export INKLING_EXPERT_DEVICES=0,1,2
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export XDG_CACHE_HOME=/tmp/loop-varloop-cache
export HF_HOME=/tmp/loop-varloop-cache/huggingface
export MPLCONFIGDIR=/tmp/loop-varloop-cache/matplotlib
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
logs=study/results/inkling_schedule/variable_longer/logs
mkdir -p "$logs"
case "${1:-check}" in
  check) exec "$PYTHON" -u study/check_varloop_runtime.py ;;
  run)
    test -f study/results/inkling_schedule/variable_longer/runtime_check.json
    exec 9>"$logs/main_384.lock"
    flock -n 9 || { echo "The experiment is already running" >&2; exit 1; }
    date -Is > "$logs/main_384.started"
    set +e
    bash study/run_varloop_longer.sh all 384
    result=$?
    printf '%s\n' "$result" > "$logs/main_384.exitcode"
    date -Is > "$logs/main_384.finished"
    exit "$result"
    ;;
  start)
    test -f study/results/inkling_schedule/variable_longer/runtime_check.json
    nohup bash "$PWD/study/run_varloop_local.sh" run >> "$logs/main_384.log" 2>&1 < /dev/null &
    printf '%s\n' "$!" > "$logs/main_384.pid"
    echo "Started PID $!; log: $PWD/$logs/main_384.log"
    ;;
  help) exec "$PYTHON" study/inkling_varloop_longer.py --help ;;
  *) echo "Usage: $0 {check|run|start|help}" >&2; exit 2 ;;
esac
