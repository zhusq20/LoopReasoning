# Distance to the pass-128 state

![Distance to the pass-128 state at all 128 passes for seven looped language models](loop128_distance.png)

The seven models read the same 16 prompts, eight ARC science questions with their answer choices and eight GSM8K math problems. At the answer cue, the text stays fixed while the model runs for 128 passes. Each curve shows how far the model still is from the state it will reach on pass 128. A value of 0.5 means half the distance measured on pass 1. A value above 1 means the model has moved farther away from its eventual endpoint.

## Reading the curves

- **Dory, Parcae, and Huginn approach the endpoint early.** Parcae's median falls below 1% of its starting distance and stays below that level through pass 127 from pass 14 onward. Dory reaches the same threshold at pass 15 and Huginn at pass 37.
- **Both Ouro models initially move farther from the endpoint.** Their median distances peak at 1.21 times the starting distance for Ouro 1.4B and 1.10 times for Ouro 2.6B. Halfway through the run, they still retain 91% and 94% of their respective starting distances.
- **The two Inkling models repeatedly approach and move away.** Near the end of the run, the fixed-loop checkpoint traces a pronounced three-pass pattern. Its median distance at passes 125, 126, and 127 is 0.164, 1.120, and 0.814. The variable-loop checkpoint stays closer, at 0.204, 0.149, and 0.205 on those same passes. The traces describe a finite run and do not establish an exact cycle or an infinite-time limit.

## What is measured

Let $H_{q,k}$ be the full state carried out of the recurrent block after pass $k$ for prompt $q$. It includes every mutable coordinate at every position in the prompt. In Inkling it includes the full bank of messages passed between loops. Fixed input features and bookkeeping flags are excluded. The measurement is made at the same boundary on every pass.

$$
d_{q,k}=\|H_{q,k}-H_{q,128}\|_F,\qquad
r_{q,k}=\frac{d_{q,k}}{d_{q,1}},\qquad k=1,\ldots,128.
$$

The Frobenius norm here is the Euclidean length after stacking all positions into one vector. Each prompt uses its own pass-1 denominator. At each pass, the line is the median of the 16 resulting ratios and the band spans their 25th to 75th percentiles. Every prompt has equal weight. All 128 observations enter each curve, with straight lines connecting consecutive observations. The panel scales are identical and linear.

Every curve starts at 1 and ends at 0 by construction. The evidence about stabilization comes from the intervening passes. A state can pass close to the endpoint several times and move away again. The calculation uses the released checkpoint weights with FP32 recurrent arithmetic, TF32 disabled and FP64 subtraction and norms. Distances near the FP32 precision floor have limited numerical resolution.

The endpoint convention also appears in Figure 3 of Blayney et al. Here each trace follows the complete state passed between loops. The shared slides supplied the wording for the distance relative to pass 1. Their public viewer stopped at browser verification, so the slides' exact aggregation could not be checked. [Blayney et al., *A Mechanistic Analysis of Looped Reasoning Language Models*](https://arxiv.org/abs/2604.11791) · [Looped Fixed Points slides](https://claude.ai/artifact/Xseg37RCq5bEcHMh7EdwJq?sk=77_0RJOH6fIDmEAJ36Rjjg)

## Figure and data

- [Vector PDF](loop128_distance.pdf) and [PNG preview](loop128_distance.png)
- [LaTeX manuscript figure and English caption](figure.tex). The snippet uses the PDF and assumes the manuscript is compiled from the repository root.
- [Standalone PGFPlots source](loop128_distance.tex). It draws the curves directly from the [128-row table](curves.csv).
- [Per-prompt measurements and checkpoint revisions](prompts/). Each prompt CSV contains the raw distance, normalized distance, state norm, and consecutive-pass distance. The first pass has no previous measured pass.

## Reproduction

The following commands use the project's experiment environment and checkpoint paths. Run from the repository root. The two Inkling checkpoints use the project's Transformers environment. The other five use the dense recurrent implementations.

~~~bash
PY="$HOME/.venvs/loopexp/bin/python"
for model in dory1.0-4b-bf16 parcae-770m huginn-0125 ouro-1.4b ouro-2.6b; do
  PYTHONPATH=/tmp/lk_parcae/src "$PY" study/measure_loop128_distance.py "$model"
done
for model in inkling-2-mini tml-d24-varloop-research; do
  PYTHONPATH=/tmp/lk_transformers_527 "$PY" study/measure_loop128_distance.py "$model"
done
"$PY" study/summarize_loop128_distance.py
cd study/results/loop128_distance
tectonic loop128_distance.tex
pdftoppm -r 220 -png -singlefile loop128_distance.pdf loop128_distance
~~~

The [measurement script](../../measure_loop128_distance.py) uses the [same prompts](../../real_loop_paths.py) as the Jacobian comparison. The [aggregation script](../../summarize_loop128_distance.py) checks the pass sequence, normalization, and the equality between the pass-127 endpoint distance and the final consecutive-pass distance on all 112 trajectories.
