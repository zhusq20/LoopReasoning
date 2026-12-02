#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-all}
end=${2:-384}
py=${PYTHON:-python}
dest=study/results/inkling_schedule/variable_longer
case "$end" in 384|1536) ;; *) echo "Choose 384 or 1536 updates"; exit 2 ;; esac
case "$mode" in all|three|mixed|score) ;; *) echo "Use all, three, mixed or score"; exit 2 ;; esac
if [[ $mode != score ]]; then
  : "${MODEL_DIR:?Set MODEL_DIR to the local Hugging Face release directory}"
  steps=(192 384)
  if [[ $end == 1536 ]]; then steps+=(1536); fi
  # On the local multi-GPU host, finish the requested continuations before
  # running the long trajectory measurements. Inputs and checkpoints are identical.
  if [[ ${VARLOOP_TRAIN_FIRST:-0} == 1 ]]; then
    for arm in three mixed; do
      if [[ $mode != all && $mode != "$arm" ]]; then continue; fi
      for seed in 117; do
        if [[ ! -f "$dest/${arm}_${seed}_${end}.json" ]]; then
          "$py" study/inkling_varloop_longer.py train "$arm" --seed "$seed" --end "$end" --model-dir "$MODEL_DIR"
        fi
      done
    done
  fi
  for arm in three mixed; do
    if [[ $mode != all && $mode != "$arm" ]]; then continue; fi
    if [[ $arm == three && ! -f "$dest/fresh/baseline/.complete" ]]; then
      "$py" study/inkling_varloop_longer.py evaluate released --model-dir "$MODEL_DIR" --panel fresh
      touch "$dest/fresh/baseline/.complete"
    fi
    for seed in 117; do
      if [[ ! -f "$dest/${arm}_${seed}_${end}.json" ]]; then
        "$py" study/inkling_varloop_longer.py train "$arm" --seed "$seed" --end "$end" --model-dir "$MODEL_DIR"
      fi
      for step in "${steps[@]}"; do
        panels=(original)
        if [[ $step == "$end" ]]; then panels+=(fresh); fi
        for panel in "${panels[@]}"; do
          folder="$dest/$panel/${arm}_${seed}_${step}"
          if [[ ! -f "$folder/.complete" ]]; then
            "$py" study/inkling_varloop_longer.py evaluate "$arm" --seed "$seed" --step "$step" --panel "$panel" --model-dir "$MODEL_DIR"
            touch "$folder/.complete"
          fi
        done
      done
    done
  done
fi
if [[ $mode == all || $mode == score ]]; then "$py" study/score_varloop_longer.py --end "$end"; fi
