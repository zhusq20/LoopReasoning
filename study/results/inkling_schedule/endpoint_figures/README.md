# State changes across 64 loop passes before and after continuation training

The evaluation model reads a question up to the answer cue and repeats its loop on that fixed text 64 times. No answer is appended, sampled, or selected. After every pass we record the internal values the loop carries forward at every input position. The distance measures how much these values differ from those at the reference pass.

## Reading the charts

One chart starts from the **fixed-depth release** (`inkling-2-mini`), the other from the **variable-depth release** (`tml-d24-varloop-research`). Each chart overlays the same three conditions. The dashed gray line shows the released model before further training. The solid blue line shows the result of training that release further with exactly three passes per example. The orange dash-dot line shows the result of letting the number of passes vary from one to five. Each line joins all 64 measurements. Markers appear at staggered intervals so closely spaced lines are easier to follow. The inset in the variable-depth chart enlarges passes 48–63, marked by a box on the main axes.

| Reference | Fixed-depth starting model | Variable-depth starting model | Shared numerical data |
|---|---|---|---|
| Pass 64 | [PNG](fixed_ref64.png) · [PDF](fixed_ref64.pdf) | [PNG](variable_ref64.png) · [PDF](variable_ref64.pdf) | [CSV](reference_64.csv) |
| Pass 1 | [PNG](fixed_ref1.png) · [PDF](fixed_ref1.pdf) | [PNG](variable_ref1.png) · [PDF](variable_ref1.pdf) | [CSV](reference_1.csv) |

**Distance to pass 64** measures how close the model is to its state at the end of the observed run. A trough every third pass means the state repeatedly approaches that endpoint. At pass 64 the distance is zero by construction. **Distance to pass 1** measures how far the model has moved from its state after its first pass. This curve starts at zero. The two percentages at a given pass can sum to more than 100% because they measure distances to different points.

For each question and checkpoint, the distance between its own pass-1 and pass-64 states sets the 100% unit. Formally, at pass $t$ with reference $r$, the plotted per-question value is $100\lVert H_t-H_r\rVert_F/\lVert H_1-H_{64}\rVert_F$. A value of 120% means that the current state is 1.2 times that unit away from its reference. At each pass the released-model line shows the median over 32 questions. For each continuation schedule, we take this median separately for each of two training repeats, then average the two medians. Each curve has its own checkpoint-specific reference and scale. To see the distance *between* two checkpoints' states would require a separate measurement.

In the pass-64 chart, the released fixed-depth model already has deep troughs every three passes. Continued fixed-depth training preserves their timing and lowers the peaks. Continued variable-depth training substantially flattens the late curve. Starting from the variable-depth release, neither short continuation produces comparable three-pass swings. The measurements extend far beyond the one through five passes used in these continuation runs.

For example, on passes 61, 62 and 63 the released fixed-depth model is 22.5%, 83.6% and 119.1% of its reference distance away from pass 64. After three-pass training the values are 20.9%, 70.2% and 93.9%. After one-to-five-pass training they stay between 17.1% and 18.9%. The zero shared by all three lines at pass 64 comes from the choice of reference.

In the variable-depth pass-64 chart, both continuations start from the same variable-depth release. After 96 training updates both still show the small alternating peaks and troughs visible in the release. Their separation is small on the 0–150% scale shared with the fixed-depth chart. The bars directly below the curves show the orange value minus the blue value at each pass, in percentage points. At pass 49, for example, the orange value is 22.8% and the blue value is 18.1%, a gap of 4.7 points. At pass 50 the gap is 1.2 points. Over passes 48–63 the mean gap is 2.3 points. The two training repeats separately give mean gaps of 1.2 and 3.5 points over those passes. A positive bar means that the one-to-five-pass continuation is relatively farther from its own endpoint at that pass.

Using pass 1 as the reference also shows the effect on the fixed-depth release. At pass 63 the three curves reach 165.2%, 146.9% and 100.0%, respectively. For the variable-depth release, all three curves stay within half a percentage point of 100% throughout passes 48–63. These states can be about equally far from pass 1 while still differing from one another.

## Training data and evaluation data

**Every curve uses the same 32 held-out test questions.** Sixteen are ARC-Challenge science questions from its test split, identified by the first sixteen ARC rows in the project's seeded pilot file. The other sixteen are questions 0 through 15 in the GSM8K test split. For science questions the model sees the question and the four choices. For math questions it sees the question. Both end with the cue `Answer:`. The gold choice and worked solution do not enter the state measurement. [Prompt construction](../../../real_loop_paths.py) · [ARC pilot selection](../../../data.py) · [GSM8K test split](../../../data/gsm8k_test.jsonl)

Our continuation training sampled **192 distinct GSM8K training questions per run**, using a short excerpt from each question and solution pair. Training at fixed and variable depth used the same training windows and order within each repeat. The sampler excluded any training question whose stripped text matched a GSM8K test question. We also checked the actual saved training indices against all 32 plotted question texts, including the ARC question stems. **Zero of the 32 matched in any of the eight continuation runs** (two starting models, two schedules, two repeats). This verifies the split for our continuation experiment. Exposure of the released checkpoints during their earlier training is unknown. [Training and exclusion code](../../../inkling_schedule_training.py) · [Fixed-start manifests](../inkling-2-mini/) · [Variable-start manifests](../tml-d24-varloop-research/)

## Figure files and LaTeX

[Paper inclusion code](paper_figures.tex) contains the two figure environments, with captions and labels. Use `graphicx` in the manuscript preamble. The paths in the snippet assume the repository root as the manuscript working directory.

To draw the charts from the CSV files, compile the individual LaTeX sources from this directory with the [shared PGFPlots code](trajectory_chart.tex). Each linked source produces one of the four charts.

| Starting model | Reference at pass 64 | Reference at pass 1 |
|---|---|---|
| Fixed depth | [fixed_ref64.tex](fixed_ref64.tex) | [fixed_ref1.tex](fixed_ref1.tex) |
| Variable depth | [variable_ref64.tex](variable_ref64.tex) | [variable_ref1.tex](variable_ref1.tex) |

```bash
for chart in fixed_ref64 variable_ref64 fixed_ref1 variable_ref1; do
  tectonic "$chart.tex"
  pdftoppm -r 220 -png -singlefile "$chart.pdf" "$chart"
done
```

For a single page containing both starting models, compile [reference_64.tex](reference_64.tex) or [reference_1.tex](reference_1.tex) after building the individual PDFs. [Combined pass-64 PDF](reference_64.pdf) · [Combined pass-1 PDF](reference_1.pdf)

In each CSV, `pass` is the horizontal coordinate. The six plotted columns are `fixed_baseline`, `variable_baseline`, `fixed_three`, `variable_three`, `fixed_mixed`, and `variable_mixed`. Additional columns with suffixes `117` and `519` hold the two seed-specific medians. All distance columns are percentages.

The [pass-1 measurements for individual questions](questions_ref1.npz) preserve the values before aggregation. In NumPy, `np.load("questions_ref1.npz")["inkling-2-mini/three_117"]` gives the 32 questions by 64 passes for the fixed-depth release after three-pass training with seed 117. The `question_ids` array gives the row order.

The [measurement and numerical export script](../../../inkling_endpoint_curves.py) reads the archived 64-pass trajectories for the pass-64 figure. For the pass-1 figure it replays the released and saved continuation weights. It checks the replay against the archived pass-64 curve at every pass and against the archived distances to pass 1 for passes 2 through 6. States are updated in FP32 and distances are measured in FP64. To reproduce the data from the repository root, use the Inkling environment and saved continuation weights specified in the [training report](../README.md).

```bash
export PYTHONPATH=/tmp/lk_transformers_527
PY="$HOME/.venvs/loopexp/bin/python"
work=$(mktemp -d)
for origin in fixed variable; do
  for part in 0 1; do
    "$PY" study/inkling_endpoint_curves.py measure "$origin" --part "$part" --work "$work"
  done
done
"$PY" study/inkling_endpoint_curves.py export 1 --work "$work"
"$PY" study/inkling_endpoint_curves.py export 64
```
