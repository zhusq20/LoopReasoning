#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHON="$PWD/../.venv-varloop/bin/python"
export MODEL_DIR="${MODEL_DIR:-$PWD/../../models/tml-d24-varloop-research}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,3,4}"
export INKLING_EXPERT_DEVICES=0,1,2
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export XDG_CACHE_HOME=/tmp/loop-varloop-cache
export HF_HOME=/tmp/loop-varloop-cache/huggingface
export MPLCONFIGDIR=/tmp/loop-varloop-cache/matplotlib
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export VARLOOP_TRAIN_FIRST=1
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
    CUDA_VISIBLE_DEVICES=1,3,4 bash study/run_varloop_longer.sh three 384 >> "$logs/three_384.log" 2>&1 &
    fixed_pid=$!
    CUDA_VISIBLE_DEVICES=5,6,7 bash study/run_varloop_longer.sh mixed 384 >> "$logs/mixed_384.log" 2>&1 &
    mixed_pid=$!
    printf '%s\n' "$fixed_pid" > "$logs/three_384.pid"
    printf '%s\n' "$mixed_pid" > "$logs/mixed_384.pid"
    echo "Fixed PID $fixed_pid (GPUs 1,3,4); mixed PID $mixed_pid (GPUs 5,6,7)"
    wait "$fixed_pid"
    fixed_result=$?
    wait "$mixed_pid"
    mixed_result=$?
    printf '%s\n' "$fixed_result" > "$logs/three_384.exitcode"
    printf '%s\n' "$mixed_result" > "$logs/mixed_384.exitcode"
    result=1
    if [[ $fixed_result == 0 && $mixed_result == 0 ]]; then
      bash study/run_varloop_longer.sh score 384
      result=$?
    fi
    printf '%s\n' "$result" > "$logs/main_384.exitcode"
    date -Is > "$logs/main_384.finished"
    exit "$result"
    ;;
  start)
    test -f study/results/inkling_schedule/variable_longer/runtime_check.json
    nohup setsid bash "$PWD/study/run_varloop_local.sh" run >> "$logs/main_384.log" 2>&1 < /dev/null &
    printf '%s\n' "$!" > "$logs/main_384.pid"
    echo "Started PID $!; log: $PWD/$logs/main_384.log"
    ;;
  help) exec "$PYTHON" study/inkling_varloop_longer.py --help ;;
  *) echo "Usage: $0 {check|run|start|help}" >&2; exit 2 ;;
esac
