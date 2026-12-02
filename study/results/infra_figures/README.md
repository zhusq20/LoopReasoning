# What does the last loop change during decoding?

Both figures keep the same checkpoint order and colors. Each Ouro checkpoint sits next to the other Ouro checkpoint. Thinking Machines Lab calls its fixed three-pass model **Inkling 2 Mini** and its variable-depth research counterpart **TML-d24-varloop-research**. We place them on adjacent rows and use five passes for the research checkpoint. They share early training and have different later training stages. Comparisons of cache layouts within each checkpoint control for those training differences. [Inkling 2 Mini model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [TML-d24-varloop-research model card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)

## Shallow prediction on two mathematics benchmarks

![Mean last-loop update during decoding, draft acceptance, loop-normalized output length and decode speedup for seven checkpoints.](speculation.png)

**Figure 1.** Each model reads a math problem and begins writing a solution. A token is one piece of text the model processes at a time, sometimes a digit or part of a word. At each ordinary decoding position, the model keeps the text fixed, runs the full decoding depth used in this benchmark and selects the highest-probability next token. The first panel measures how far its hidden state moves in that final loop. The other panels measure what happens when a shallow pass proposes a token and the full-depth model verifies it. Parentheses give the draft and verification depths. The dark bars show GSM8K and the light bars show MATH-500. [Vector figure](speculation.pdf) · [Editable LaTeX](speculation.tex) · [GSM8K values](spec_gsm.csv) · [MATH-500 values](spec_math.csv)

For a checkpoint that decodes at depth $T$, we compare the state at the current output position immediately before and after its last recurrent update. Dory uses loops 1 and 2, Ouro uses 3 and 4, Huginn uses 31 and 32, Parcae uses 7 and 8, fixed-depth Inkling uses 2 and 3, and variable-depth Inkling uses 4 and 5. We set variable-depth Inkling to five loops for these runs. We replay the full-depth baseline with its original incremental cache and check every greedy token against the stored output. For each position we compute $100\lVert h_T-h_{T-1}\rVert_2/\lVert h_{T-1}\rVert_2$ before the vocabulary readout. For Huginn, Dory and Parcae we measure the recurrent state that changes between loops. For Inkling we concatenate the two vectors passed on as messages. Hidden states come from BF16 inference and norms use FP32. A value above 100% means the update vector is longer than the preceding state. This metric describes one local update at the operating depth. Long-run convergence requires a separate trajectory measurement.

GSM8K uses three worked examples and MATH-500 uses four. Each question contributes the 23 output decisions following prefill. The 24 output tokens exclude the prompt and include the first token selected during prefill. We average the 23 relative changes within each question, then average equally over the 32 questions in each dataset. Axis ticks give the actual percentages. Plotting $\log(1+x)$ gives small movements more room, while preserving a zero baseline. Whiskers throughout Figure 1 resample whole questions 5,000 times on each benchmark. [Incremental measurement code](../../measure_decode_last_loop.py) · [Per-position observations](decode_states/)

**Draft acceptance** is the percentage of proposed tokens the verifier keeps. **Loop-normalized output length** is $\gamma=T\sum_i n_i/\sum_i K_i$, where $n_i$ counts post-prefill output tokens and $K_i$ counts all sequential draft and verification loops on question $i$. **Decode speedup** divides the mean elapsed time for ordinary decoding by the mean for speculation, starting after prefill in both cases. The last two axes start at the ordinary decoding baseline of one. Timing uses batch size one and a synchronized wall clock on an NVIDIA L20X. Draft depth was chosen once per checkpoint using post-prefill time on 16 separate GSM8K calibration questions and then frozen for both test sets. [Depth selection and timing records](../draft_depth/README.md) · [MATH-500 transfer](../math_draft_transfer/)

| Checkpoint | Draft / verify | Mean final update (%), GSM8K / MATH | Draft acceptance (%), GSM8K / MATH | γ, GSM8K / MATH | Decode speedup, GSM8K / MATH |
|---|---:|---:|---:|---:|---:|
| Parcae 770M | 1/8 | 0.97 / 0.99 | 79.6 / 85.1 | 1.58 / 1.61 | 1.27× / 1.30× |
| Huginn | 4/32 | 2.55 / 1.55 | 72.6 / 77.7 | 1.51 / 1.56 | 1.38× / 1.41× |
| Dory 4B | 1/2 | 3.17 / 2.80 | 96.4 / 95.1 | 1.30 / 1.29 | 1.04× / 1.02× |
| Ouro 1.4B | 1/4 | 21.44 / 22.54 | 83.9 / 87.3 | 1.46 / 1.47 | 1.38× / 1.39× |
| Ouro 2.6B | 1/4 | 17.45 / 16.41 | 91.2 / 81.0 | 1.51 / 1.43 | 1.43× / 1.36× |
| Inkling 2 Mini | 1/3 | 109.02 / 105.80 | 74.2 / 80.6 | 1.30 / 1.34 | 1.19× / 1.23× |
| TML-d24-varloop-research | 1/5 | 20.91 / 20.71 | 91.2 / 94.6 | 1.57 / 1.59 | 1.45× / 1.48× |

Across these seven checkpoints, Spearman’s correlation between smaller final updates and draft acceptance is -0.04 on GSM8K and -0.04 on MATH-500. For measured decode speedup the correlations are -0.04 and -0.04. The rankings describe seven checkpoints from five families. Checkpoints within each family share architectural and training choices.

Dory accepts 95.1% of MATH-500 drafts and gains 1.02× in the original timing. TML-d24-varloop-research accepts 94.6% and gains 1.48×. Dory uses only two loops for an ordinary token. On its MATH path, the one-loop proposal and two-position verification together cost about 96 ms, compared with about 101 ms for two ordinary tokens. [Dory stage timings and optimized-engine controls](../dory_decode/README.md)

The short-window experiment measures the cost of starting a solution. BF16 kernel shapes can affect greedy choices. The separate speculative full-answer pilot and its quality checks are in the benchmark archive. The 128-question accuracy experiment below changes only the KV layout. [Full-solution checks](../draft_depth/summary.csv)

## Terminal KV sharing

![GSM8K final-answer accuracy and resident attention KV savings for seven checkpoints, with separate bars for the four prompt and output sharing policies.](terminal_kv.png)

**Figure 2.** Each checkpoint reads three worked examples and a question. All four configurations use the full decoding depth and choose the same first answer token. In a shared region each recurrent attention layer keeps the final loop’s keys and values for earlier positions. At the current position each loop uses its own keys and values. The left panel shows the percentage of correct final numerical answers on the same 128 GSM8K questions. Whiskers give 95% Wilson intervals. The right panel shows the mean percentage of resident attention KV saved at the length where each solution actually stopped, relative to the per-loop run on the same question. Whiskers resample whole questions 10,000 times. Output storage grows in blocks of 16 positions. [Vector figure](terminal_kv.pdf) · [Editable LaTeX](terminal_kv.tex) · [All means and intervals](kv_partitions.csv) · [Per-question measurements](../terminal_kv/partitioned/README.md)

**GSM8K final-answer accuracy (%).** Every configuration generates its own solution, up to 256 output tokens. The grader extracts the final explicitly marked number and compares it with the reference answer. An absent answer scores zero. [Prompts and question selection](../terminal_kv/gsm128/protocol.json) · [Stopping and scoring](../terminal_kv/partitioned/README.md)

| Checkpoint | Per-loop KV | Share output only | Share prompt only | Share both |
|---|---:|---:|---:|---:|
| Parcae 770M | 0.0 | 0.8 | 0.8 | 0.0 |
| Huginn | 35.2 | 35.9 | 32.8 | 32.0 |
| Dory 4B | 84.4 | 83.6 | 82.8 | 82.8 |
| Ouro 1.4B | 75.0 | 74.2 | 4.7 | 0.0 |
| Ouro 2.6B | 83.6 | 84.4 | 78.9 | 62.5 |
| Inkling 2 Mini | 89.8 | 90.6 | 76.6 | 56.2 |
| TML-d24-varloop-research | 79.7 | 82.8 | 89.8 | 84.4 |

**Does retaining the prompt protect accuracy?** Sharing only the generated history saves 9.7–29.7% of resident attention KV at observed stopping lengths. Among the six checkpoints with nonzero baseline accuracy, the observed change ranges from -0.8 pp (Dory 4B) to +3.1 pp (TML-d24-varloop-research). Five of these checkpoints have a net change of one question in either direction. TML-d24-varloop-research gains four. For Ouro 1.4B the interval extends to a 7.0-point loss, so a guarantee of preserved accuracy would require greater precision. The table pairs the two outcomes on each question. “Corrected” counts questions solved only with shared output history, and “lost” counts questions solved only with ordinary KV, each divided by 128. The percentile intervals resample these pairs 10,000 times. Parcae's ordinary cache produces 71 extractable answers, all incorrect. Output-only and prompt-only sharing give 0.8% and 0.8% accuracy. On question 1084 both mixed layouts receive credit for the correct final answer, 20 feet. Their explanations include the incorrect equalities $40-60=20$ and $40-40=20$, respectively. The metric grades the final answer. Such a low baseline gives little information about preservation of reasoning quality. [Original zero-score audit](../terminal_kv/zero_audit/README.md) · [Question 1084 output tokens](../terminal_kv/partitioned/parcae-770m-2.jsonl)

| Checkpoint | Accuracy change (pp) | Paired 95% interval (pp) | Corrected / lost (%) |
|---|---:|---:|---:|
| Parcae 770M | +0.8 | [+0.0, +2.3] | 0.8 / 0.0 |
| Huginn | +0.8 | [-3.1, +4.7] | 3.1 / 2.3 |
| Dory 4B | -0.8 | [-3.9, +1.6] | 0.8 / 1.6 |
| Ouro 1.4B | -0.8 | [-7.0, +5.5] | 6.2 / 7.0 |
| Ouro 2.6B | +0.8 | [-3.9, +6.2] | 4.7 / 3.9 |
| Inkling 2 Mini | +0.8 | [-4.7, +6.2] | 5.5 / 4.7 |
| TML-d24-varloop-research | +3.1 | [-3.9, +10.2] | 9.4 / 6.2 |

**Resident attention KV at each layout's own stop (mean MiB per question).** For all 3,584 model–question–layout combinations we allocate the banks on the GPU with the measured prompt length, the observed output length and the checkpoint's actual KV tensor shapes. We read the increase in `torch.cuda.memory_allocated()` while only the persistent KV banks are added. The byte-level records also count distinct tensor storage during both new mixed-layout runs. These measurements cover attention inside and outside the loop. Model weights, convolution states, temporary attention buffers and the prefill peak are outside this comparison. [GPU allocation replay](../../check_partitioned_kv.py) · [Raw allocation records](../terminal_kv/partitioned/)

| Checkpoint | Per-loop KV (MiB) | Share output only (MiB) | Share prompt only (MiB) | Share both (MiB) |
|---|---:|---:|---:|---:|
| Parcae 770M | 121.3 | 97.6 | 62.5 | 48.5 |
| Huginn | 1047.5 | 778.1 | 332.6 | 65.4 |
| Dory 4B | 93.2 | 83.8 | 69.1 | 60.0 |
| Ouro 1.4B | 331.9 | 271.2 | 211.7 | 111.0 |
| Ouro 2.6B | 657.6 | 541.3 | 292.3 | 181.1 |
| Inkling 2 Mini | 85.9 | 71.3 | 63.3 | 46.4 |
| TML-d24-varloop-research | 151.3 | 105.5 | 93.7 | 49.6 |

**Mean KV savings at observed / matched lengths (%).** The first value compares CUDA allocations at each layout's own stop. The second allocates the exact number of occupied output slots in that question’s per-loop solution for every layout, so an early stop or a repetitive answer cannot change the comparison. In each case we compute the saving relative to per-loop KV within each question before averaging. The CSV also gives exact-fit measurements at each layout's own stop and measurements with 256 output slots reserved. [Absolute MiB, savings and intervals](kv_partitions.csv)

| Checkpoint | Output only | Prompt only | Both |
|---|---:|---:|---:|
| Parcae 770M | 17.2 / 16.9 | 47.7 / 53.1 | 58.2 / 70.0 |
| Huginn | 24.7 / 23.2 | 69.2 / 70.8 | 93.7 / 93.9 |
| Dory 4B | 9.7 / 9.3 | 26.1 / 26.4 | 35.6 / 35.7 |
| Ouro 1.4B | 17.8 / 17.6 | 35.8 / 57.4 | 66.2 / 75.0 |
| Ouro 2.6B | 17.2 / 17.1 | 55.7 / 57.9 | 72.3 / 75.0 |
| Inkling 2 Mini | 15.5 / 15.7 | 25.2 / 34.3 | 44.4 / 50.0 |
| TML-d24-varloop-research | 29.7 / 28.7 | 38.0 / 38.0 | 67.1 / 66.7 |

Sharing both regions gives the largest compression at matched length. Its quality cost depends on which history the checkpoint uses. For Ouro 1.4B, retaining independent prompt KV gives 74.2% accuracy, compared with 4.7% when retaining only independent output KV. Sharing both reduces accuracy to zero. The adjacent Thinking Machines checkpoints illustrate a different ordering. For Inkling 2 Mini, output-only and prompt-only sharing give 90.6% and 76.6%. For TML-d24-varloop-research, the same pair gives 82.8% and 89.8%. The prompt treatment changes all three demonstrations and the current question together. The separate WikiText-103 reference-continuation comparison and its next-token agreement metric are retained in the measurement archive. [WikiText-103 results](kv.csv) · [Ouro generation examples](../terminal_kv/zero_audit/README.md)

### Supplementary WikiText-103 comparison

Both endpoint layouts read the same 1,024-token prefix and then receive 511 reference continuation tokens, one at a time, on each of four passages. Agreement is the fraction of positions at which both choose the same highest-probability next token. This gives 98.5% for Huginn, 97.0% for Dory, 23.9% for Ouro 1.4B and 24.4% for Ouro 2.6B. Reference top-1 accuracy separately compares each choice with the next token in the article. For instance, after “received gold” both Ouro 1.4B layouts choose “certification”, while the article continues with “certifications”. This counts as agreement and as a reference miss for each layout. Across these seven checkpoints, the rank correlation between smaller mean final-loop updates on GSM8K and WikiText agreement is +0.36. [All seven checkpoints and reference top-1 accuracies](kv.csv) · [Reference-continuation protocol](../terminal_kv/README.md)

## Figure design and reproduction

Both plots use horizontal bars with model-specific hues, direct row labels and a second encoding of condition through lightness and vertical position. The PDF draws the axes, bars, whiskers and text as vectors. The design follows the previously used scientific-visualization skill. LoopSpec Table 1 reports both $\gamma$ and time. FlashLoop Figure 4 separates cache capacity from runtime. Our WikiText experiment uses the matched-continuation evaluation described in Appendix D of Huang et al. [LoopSpec](https://arxiv.org/html/2609.17184#S6.T1) · [FlashLoop](https://arxiv.org/html/2609.29812#S5.F4) · [Huang et al.](https://arxiv.org/pdf/2610.06833) · [Scientific Agent Skills](https://arxiv.org/abs/2609.00065)

## Evidence behind the checkpoint coverage

The seven-checkpoint speculation results use the same single-proposal policy with a full-depth verifier. The separate pipelined implementation supports Huginn and the two Ouro checkpoints. Those engine-specific numbers and the FlashLoop reproduction are reported separately. [Pipeline results](../draft_depth/README.md) · [FlashLoop reproduction](../../LOOP_INFRA_zh.md)

## Rebuilding the figures

Rebuild the CSVs and figures from the saved observations as follows. To repeat the additional measurements, set model and weight paths for each checkpoint and use the same runner environment as the original experiments. [Environment](../convergence_infra/environment.json) · [Figure preparation](../../prepare_infra_figures.py) · [Shared style](axes.tex) · [Paper insertion code and captions](paper_figures.tex)

~~~bash
# Optional GPU regeneration for one checkpoint
python study/measure_decode_last_loop.py "$MODEL" "$WEIGHTS"
python study/bench_partitioned_kv.py "$MODEL" "$WEIGHTS"
python study/check_partitioned_kv.py "$MODEL" "$WEIGHTS"
python study/check_partitioned_kv.py "$MODEL" "$WEIGHTS" --allocator

# From saved records under study/results
python study/prepare_infra_figures.py
cd study/results/infra_figures
tectonic speculation.tex
tectonic terminal_kv.tex
~~~

~~~latex
% In the preamble
\usepackage{graphicx}
% In the body, from the repository root
\input{study/results/infra_figures/paper_figures.tex}
~~~
