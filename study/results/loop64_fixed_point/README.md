# How much does one more loop change the hidden state?

![One-pass changes in the full hidden state across 64 passes for seven models. Dory and Parcae fall to the bottom of the logarithmic axis.](loop64_fixed_point.png)

Each model reads the same eight ARC science questions and eight GSM8K math problems up to the answer cue. The text then stays fixed as the model repeatedly updates the state it carries to the next pass. The figure asks how much the state changes when the model runs one more loop. For fixed-depth Inkling, the median change from pass 64 to pass 65 is 50.26% of the pass-64 state norm.

## Reading the figure

For prompt $q$, let $H_{q,t}$ contain every mutable coordinate passed between loops at every prompt position, including Inkling's full set of recurrent messages. The plotted percentage for that prompt is

$$
s_{q,t}=100\,\frac{\lVert H_{q,t+1}-H_{q,t}\rVert_F}{\lVert H_{q,t}\rVert_F},
\qquad t=1,\ldots,64.
$$

The norm is the Euclidean length after stacking all coordinates into one vector. Each curve is the median of the 16 prompt percentages at each pass. A large dot marks the update **after** the model's default inference depth. For Dory, the dot at 2 therefore measures the move from pass 2 to pass 3. Equal vertical intervals on the logarithmic axis represent tenfold changes between successive labeled ticks. All 448 plotted medians are positive and plotted at their measured values. [Measurement code](../../measure_loop128_distance.py) · [Checkpoint defaults](../loop64_distance/README.md#where-each-model-would-normally-stop)

A fixed point for a given prompt is a state that the same loop update maps back to itself. Its one-pass change is exactly zero. A small measured change is evidence of approximate stationarity at that pass. The gray dashed line gives a descriptive 1% threshold. With FP32 recurrent computation, the very small residuals at the bottom of the figure have limited numerical resolution.

## Does the small change persist?

The median stays below 1% through pass 64 starting at pass 2 for Dory, pass 5 for Parcae, and pass 31 for Huginn. To check persistence on individual prompts, we followed all 64 updates from $64\to65$ through $127\to128$. The last column counts a prompt only if **every** update in that window is below 1% of the preceding state norm. The net displacement compares the two endpoints directly, using the pass-64 norm as its denominator.

| Model | One more pass at 64 (% of pass-64 norm, median) | Net movement from 64 to 128 (% of pass-64 norm, median) | Prompts with every update below 1% from 64 to 128 |
|---|---:|---:|---:|
| Dory 4B | 0.0000302 | 0.0000327 | 16/16 |
| Parcae 770M | 0.00000814 | 0.00000776 | 16/16 |
| Huginn-0125 | 0.185 | 0.112 | 13/16 |
| Inkling (variable) | 8.29 | 5.83 | 0/16 |
| Ouro 2.6B | 11.44 | 110.06 | 0/16 |
| Ouro 1.4B | 17.44 | 103.07 | 0/16 |
| Inkling (fixed) | 50.26 | 50.25 | 0/16 |

Dory and Parcae show sustained numerical stability on all 16 prompts. Huginn's median also falls below the guide, although three prompts exceed it on at least one later update. Both Ouro checkpoints continue moving, accumulating net displacements comparable to the entire pass-64 state norm. Fixed-depth Inkling continues taking large steps even when it revisits a state near an earlier one every third pass. The companion endpoint-distance figure shows those returns. The one-pass residual and the finite follow-up support conclusions about the observed trajectories. Establishing convergence to an exact fixed point would require control over all future updates. [Endpoint-distance figure and three-pass checks](../loop64_distance/README.md) · [Full-precision follow-up table](persistence.csv)

## Figure and reproduction

The [vector PDF](loop64_fixed_point.pdf) spans both manuscript columns. The [LaTeX insertion snippet](figure.tex) includes the English caption. The [standalone PGFPlots source](loop64_fixed_point.tex) draws all 64 points per model from the [plotted percentages](curves.csv).

The summary uses the [archived 128-pass measurements](../loop128_distance/prompts/) for all 112 model–prompt pairs. State updates used FP32 recurrent arithmetic and distances were computed in FP64. From the repository root, rebuild the data and figure with the commands below.

~~~bash
python study/summarize_fixed_point_residual.py
cd study/results/loop64_fixed_point
tectonic loop64_fixed_point.tex
pdftoppm -r 220 -png -singlefile loop64_fixed_point.pdf loop64_fixed_point
~~~
