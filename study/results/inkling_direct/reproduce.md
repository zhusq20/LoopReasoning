# Inkling KV direct-read measurements

## Runtime and workload

The single-GPU tests used NVIDIA L20X, BF16, PyTorch 2.8.0+cu128, Triton 3.4.0, Transformers 5.24.1 and Python 3.11. The released quantized experts load into the project's existing BF16 runner. The model directories below are named after the identifiers on the left.

| Directory | Hugging Face repository | Revision |
|---|---|---|
| tml-d24-varloop-research | thinkingmachines/TML-d24-varloop-research | 657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2 |
| inkling-2-mini | thinkingmachines/Inkling-2-Mini | c9d028302cd0f035fdf8e7e91f089a4ce94d2195 |
| inkling-2-mini-base | thinkingmachines/Inkling-2-Mini-Base | b733a3f3232b24bf3f8015d80ca16705d972d40a |

Each request reads the three examples and a GSM8K question from the [frozen workload](../varloop3/serving_budget/protocol.json). All three models use three passes. Each step emits the highest-scoring token after the third pass. A token is a piece of text handled by the model, sometimes a digit or part of a word. The speculative scheduler also guesses one position ahead from the second pass. Prompt caches remain pass-specific. Both tested policies use third-pass KV for the generated history of the recurrent block.

Each method warms up on the same permutation of 512 held-out requests. New requests immediately replace finished ones. Timing starts after all initial requests have finished and includes replacement prompt processing, rejection repair and host stopping. The primary measurement uses at least 60 seconds, 128 scheduler ticks and one batch worth of completions. Throughput counts emitted output including first tokens and emitted stops, excluding prompts, padding and rejected guesses. The output cap is 256 tokens. The 512-question quality replays are separate and continue past the timed window. Each reported peak includes loading and the observed memory outside the PyTorch allocator. The reported GPU process checks sample every 250 ms.

## Commands

Run in the project root with the dependencies above. Set WEIGHTS to the parent of the three directories, RUN to a fresh output directory, and CUDA_VISIBLE_DEVICES to one idle GPU. Each comparison uses the same device for both implementations. Different budgets and checkpoints may be run on separate GPUs. The original benchmark used separate processes for the packed and direct groups on the variable checkpoint. Use repeat 1 on a second device to reproduce the reverse-order check with a second request permutation.

```bash
export PYTHONPATH="$PWD/study:$PWD/vllm-rlt:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
V=$WEIGHTS/tml-d24-varloop-research
B=study/bench_inkling_direct.py
python "$B" "$V" 56 packed-joint-37 packed-shared-44 --out "$RUN/raw"
python "$B" "$V" 56 direct-joint-37 direct-joint-44 direct-shared-44 --out "$RUN/raw"
python "$B" "$V" 56 direct-shared-37 --out "$RUN/raw"
python "$B" "$V" 59 packed-joint-55 packed-shared-69 --out "$RUN/raw"
python "$B" "$V" 59 direct-joint-55 direct-joint-69 direct-shared-69 --out "$RUN/raw"
python "$B" "$V" 59 direct-shared-55 --out "$RUN/raw"
python "$B" "$V" 67 packed-joint-113 packed-shared-119 --out "$RUN/raw"
python "$B" "$V" 67 direct-joint-113 direct-joint-119 direct-shared-119 --out "$RUN/raw"
python "$B" "$V" 120 packed-joint-64 packed-shared-64 --out "$RUN/raw"
python "$B" "$V" 120 direct-joint-64 direct-shared-64 --out "$RUN/raw"
python "$B" "$V" 120 direct-shared-64 direct-joint-64 packed-joint-64 --repeat 1 --out "$RUN/raw"
for name in inkling-2-mini inkling-2-mini-base; do
  python "$B" "$WEIGHTS/$name" 59 packed-joint-58 direct-joint-58 direct-joint-64 direct-shared-64 --out "$RUN/raw"
done
```

The three budget pairs use the original calibrated concurrency of the combined policy and the original calibrated concurrency of the sharing-only policy. If the latter does not fit the direct combined policy, the runner records the failed allocation and decreases concurrency by two until the build succeeds. This is a capacity check. There was no new global search for peak throughput.

## Correctness and auditing

```bash
mkdir -p "$RUN/checks"
python study/check_inkling_direct.py > "$RUN/checks/attention.json"
python study/check_inkling_buffers.py --out "$RUN/checks/legacy.json"
for name in tml-d24-varloop-research inkling-2-mini inkling-2-mini-base; do
  old="$RUN/checks/$name-old.json"
  new="$RUN/checks/$name-new.json"
  if [ "$name" = tml-d24-varloop-research ]; then
    old="$RUN/checks/check-old.json"
    new="$RUN/checks/recheck.json"
  fi
  python study/check_inkling_buffers.py --model "$name" --weights "$WEIGHTS/$name" --out "$old"
  python study/check_inkling_buffers.py --model "$name" --weights "$WEIGHTS/$name" --direct --compare "$old" --out "$new"
done
python study/bench_peak_serving.py tml-d24-varloop-research "$V" 120 --ink-direct --pilot --out "$RUN/pilot"
cp "$RUN/pilot/tml-d24-varloop-research/verifier_check.json" "$RUN/checks/"
for point in direct-joint-55 direct-shared-69; do
  python "$B" "$V" 59 "$point" --answers --out "$RUN/quality"
done
cp "$RUN"/quality/tml-d24-varloop-research/59GiB/*.json "$RUN/checks/"
python study/score_inkling_direct.py --results "$RUN"
```

Run `python study/score_inkling_direct.py` without arguments to audit the stored files. The direct backend is opt-in for the existing peak benchmark. Use a fresh output directory. Keeping packed attention as the default preserves historical runs.
