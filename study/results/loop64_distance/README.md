# Distance to the pass-64 state

![Seven language models on a shared axis, with every loop pass from 1 to 64](loop64_distance.png)

The seven models read the same eight ARC science questions and eight GSM8K math problems. Each model stops at the answer cue and repeatedly updates its hidden state while the text stays fixed. The state includes all mutable coordinates at all prompt positions. For Inkling, this includes the complete set of messages carried between passes.

For prompt $q$, the value at pass $k$ is

$$
r_{q,k}=\frac{\lVert H_{q,k}-H_{q,64}\rVert_F}
                {\lVert H_{q,1}-H_{q,64}\rVert_F},
\qquad k=1,\ldots,64 .
$$

Each line is the median across the 16 prompts at each of the 64 passes. The seven lines share linear axes. The different markers are staggered to keep the curves distinguishable near zero. A value above 1 means that the state has moved farther from its eventual pass-64 state than it was on pass 1. The final value is zero by construction. The model updates use FP32 and the distances use FP64. For all 112 plotted trajectories, the state norms at passes 1–64 and every consecutive step length matched the archived 128-pass run exactly. The endpoint distances were recomputed from the pass-64 state.

## Where each model would normally stop

The [fixed-point figure](../loop64_fixed_point/README.md) measures how much the state moves on the next pass, including the move from pass 64 to pass 65. It also checks whether small updates persist on individual prompts through pass 128.

The large dot on each curve marks how many times the released checkpoint runs its recurrent block to predict the next token (a piece of text) with its default settings. The legend gives this count beside each model name. To the right of the dot, the experiment keeps the same prompt and continues the same trajectory beyond that default.

| Model | Default inference passes per token | Checkpoint setting |
|---|---:|---|
| Dory 4B | 2 | `n_recurrent_loops = 2`. [NVIDIA release](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) |
| Inkling (fixed) | 3 | `loop_config.num_passes = 3` with fixed depth. [Released configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json) |
| Inkling (variable) | 3 | `loop_config.num_passes = 3` when the user leaves the depth at its default. [Released configuration](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/blob/main/config.json) |
| Ouro 1.4B | 4 | `total_ut_steps = 4`. The default exit threshold of 1.0 uses all four passes. [Model card](https://huggingface.co/ByteDance/Ouro-1.4B) |
| Ouro 2.6B | 4 | The 2.6B checkpoint has the same four-pass setting and exit threshold. [Model card](https://huggingface.co/ByteDance/Ouro-2.6B) |
| Parcae 770M | 8 | Evaluation uses `mean_recurrence = 8` whenever the caller omits the pass count. [Checkpoint configuration](https://huggingface.co/SandyResearch/parcae-770m/blob/main/config.json) · [Evaluation code](https://github.com/SandyResearch/parcae/blob/4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062/parcae_lm/models/parcae/parcae.py#L674-L681) |
| Huginn-0125 | 32 | Evaluation uses `mean_recurrence = 32` when the caller omits the pass count. [Checkpoint configuration](https://huggingface.co/tomg-group-umd/huginn-0125/blob/main/config.json) · [Evaluation code](https://huggingface.co/tomg-group-umd/huginn-0125/blob/main/raven_modeling_minimal.py) |

Training schedules give additional context for interpreting the dots.

- Dory trained with one through four passes. Fixed-depth Inkling uses three. Variable-depth Inkling sampled one through five during later midtraining and used three in post-training. Its dot falls at three even though training included five. [Dory training report, §3.2](https://arxiv.org/html/2611.03998v1#S3.SS2) · [Inkling release](https://thinkingmachines.ai/news/inkling-2-mini/) · [Variable-depth model card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)
- Both released Ouro models default to four. The shared 24-layer model ran for eight passes in early pretraining, then training switched to four. The 48-layer model was created at that switch and trained at four. [Ouro training report, §4.3.1](https://arxiv.org/html/2510.25741v1)
- Parcae and Huginn sample depths during training. Their published samplers allow draws above their configured means of eight and 32, respectively. Crossing either model's dot therefore shows extra inference computation relative to its default. [Parcae sampler](https://github.com/SandyResearch/parcae/blob/4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062/parcae_lm/models/parcae/parcae.py#L721-L736) · [Huginn training report](https://arxiv.org/html/2502.05171v1)

## Why the fixed-loop Inkling curve oscillates

On the plotted 16 prompts, the fixed-loop median at passes 58, 59, and 60 is **0.231, 0.824, and 1.209**. At passes 61, 62, and 63 it is **0.221, 0.820, and 1.204**. Passes 58 and 61 are both a multiple of three steps from pass 64. The recurrent module applies the same update on every pass after the first. There is no three-pass reset in this evaluation. [Recurrent update](../../inkling_jacobian.py)

If the state at pass $t+3$ comes close to the state at pass $t$, their distances to a fixed reference $R$ must also be close. The reverse triangle inequality gives

$$
\left|\,\lVert H_{t+3}-R\rVert_F-\lVert H_t-R\rVert_F\,\right|
\leq \lVert H_{t+3}-H_t\rVert_F .
$$

This predicts three-pass spacing in the endpoint curve whenever the intermediate states remain separated. It also gives a direct test on an individual question. Compare the state with its own state one, two, or three passes earlier, before taking any median across questions.

| Checkpoint and prompts | Distance to the state three passes ago / distance to the previous state | Questions where three passes gave the closest return among lags 1–5 | Questions where troughs followed all three tested endpoints |
|---|---:|---:|---:|
| Fixed, original 16 | 0.205 (0.174–0.233) | 15/16 | 15/16 |
| Fixed, new 48 | 0.174 (0.155–0.190) | 45/48 | 45/48 |
| Variable, original 16 | 0.980 (0.956–1.037) | 2/16 | 1/16 |

The ratios are medians across questions. Parentheses give 95% percentile intervals from 10,000 bootstrap draws of whole questions, resampled separately within ARC and GSM8K. For the closest-return count, we ranked the five lags by their within-question median distance divided by the current state norm.

**The sawtooth recurs on individual questions and on a separate sample.** Three passes gave the closest return on 21 of the 24 new science questions and all 24 new math problems. On the new sample, the median curve at passes 61–63 reads **0.212, 0.843, 1.295**, compared with **0.221, 0.820, 1.204** on the original sample. Sample composition affects the peak height. The three-pass spacing survives the change of sample. Moving the reference from pass 64 to 63 or 62 also moves the troughs to the corresponding phase on 45 of the 48 new questions.

**The states travel appreciable distances between returns.** On the new questions, the fixed checkpoint's median one-pass move is **73.1%** of the current state norm and its three-pass move is **11.6%**. Changes in direction account for **99.7%** of the squared one-pass displacement. The measured states therefore revisit a nearby region every third pass while moving far away on intervening passes. The nonzero return distance leaves room for drift or irregular motion within each phase. This finite-run result supports an approximate three-pass oscillation.

## Checks on prompts, endpoints, and expert selection

- **New questions.** The plotted lines all use dataset indices 0–7 from each task. For fixed-loop Inkling alone, we also ran indices 8–31 from each task, giving 24 further ARC and 24 further GSM8K questions. The new questions are disjoint from the figure sample. Each question counts once in the summaries.
- **Distances between states.** On passes 34–63 we measured the distances to the previous six states. Within a prompt, the three-pass return ratio is the median of $\lVert H_t-H_{t-3}\rVert_F/\lVert H_t-H_{t-1}\rVert_F$. A ratio of 0.1 means the state is typically ten times closer to where it was three passes ago than where it was one pass ago.
- **Change in direction.** For adjacent states $x,y$, the squared step splits into a change in length and a change in direction, $\lVert x-y\rVert^2=(\lVert x\rVert-\lVert y\rVert)^2+2\lVert x\rVert\lVert y\rVert(1-\cos\theta)$. We computed the directional term as a fraction of the squared step at passes 34–63 and took its median within each question.
- **Alternative endpoints.** We compared passes 34–60 against each of passes 62, 63, and 64. We grouped the 27 earlier passes by their remainder after division by three, giving nine observations per group. For each endpoint, we checked whether the group in phase with it had the smallest median distance. All three endpoints lie outside the comparison window.
- **Frozen expert choices.** On the original 16 prompts, the fixed model branched from its normal pass-33 state. One branch ran normally. The other reused the expert identities selected on the pass-33 to pass-34 update at every position and recurrent layer for the rest of the run. Expert mixing weights still depended on the current state. Both branches produced exactly the same pass-34 state. We compared their one- and three-pass distances at passes 49–63, dividing by the current state norm in the same branch.

In the normal branch, consecutive states differed by **68.3%** of the current state norm, while states three passes apart differed by **12.3%**. With expert identities held fixed, the corresponding medians were **58.1%** and **0.6%**. These are medians first over passes 49–63, then over the 16 prompts. In 15 of the 16 frozen runs, consecutive states still differed by more than 25% while the three-pass return became closer relative to the one-pass move. Thus switching expert identities can modify the trajectory, but a large three-pass oscillation can persist with a constant set of experts. The mixing weights and the carried messages remain active in this intervention.

The released fixed model uses three passes in normal operation. The variable checkpoint was trained with depths from one through five, with greater exposure to three. Sixty-four passes probes behavior beyond those depths. These checkpoints allow a comparison of their learned dynamics. [Thinking Machines Lab model description](https://thinkingmachines.ai/news/inkling-2-mini/)

A subsequent matched continuation experiment trained two copies of each released checkpoint on the same text with equal total passes. Starting from the fixed model, the three-pass return remained the closest of five tested lags on 29/32 and 27/32 questions after fixed-depth continuation, and on 1/32 questions in each repeat after variable-depth continuation. [Experiment, answer predictions, and per-question results](../inkling_schedule/README.md)

## Figure, data, and reproduction

The manuscript figure spans both columns. At its native width of 173 mm, the axis labels are 15 pt and the ticks and legend are 12 pt. Color, line patterns, and staggered symbols identify the seven models. Where Dory, Parcae, and Huginn approach zero, their open squares, crosses, and open circles mark the corresponding traces.

- [Vector PDF](loop64_distance.pdf) and [PNG preview](loop64_distance.png)
- [LaTeX manuscript figure with English caption](figure.tex) and [standalone PGFPlots source](loop64_distance.tex)
- [All 64 plotted medians and prompt quartiles](curves.csv), [original prompt measurements](prompts/), and [48 additional fixed-loop runs](replication/)
- [Per-prompt oscillation measurements](inkling_by_prompt.csv), [cohort summaries](inkling_summary.csv), [median curves for 16, 48, and 64 fixed-loop prompts](inkling_sample_curves.csv), and [paired expert-selection results](routing_by_prompt.csv)

Run from the repository root. The fixed-loop command also produces the additional prompts and the paired expert-selection runs. The [measurement](../../measure_loop128_distance.py), [plot summary](../../summarize_loop128_distance.py), and [within-prompt analysis](../../score_inkling_three_pass.py) use the project's checkpoint paths.

~~~bash
PY="$HOME/.venvs/loopexp/bin/python"
for model in dory1.0-4b-bf16 parcae-770m huginn-0125 ouro-1.4b ouro-2.6b; do
  PYTHONPATH=/tmp/lk_parcae/src "$PY" study/measure_loop128_distance.py "$model" --passes 64
done
for model in inkling-2-mini tml-d24-varloop-research; do
  PYTHONPATH=/tmp/lk_transformers_527 "$PY" study/measure_loop128_distance.py "$model" --passes 64
done
"$PY" study/summarize_loop128_distance.py --passes 64
"$PY" study/score_inkling_three_pass.py
cd study/results/loop64_distance
tectonic loop64_distance.tex
pdftoppm -r 220 -png -singlefile loop64_distance.pdf loop64_distance
~~~
