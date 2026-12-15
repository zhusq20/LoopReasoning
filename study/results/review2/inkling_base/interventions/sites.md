# When does a swap change the answer in a three-loop model?

![Swapping the name, options and cue, or answer site in Inkling 2 Mini](sites.png)

**Caption.** Both fixed-depth Inkling 2 Mini checkpoints read three mapping tables, a question and five options, then choose the highest-scoring answer letter after loop three. Each pair shares the tables and options but starts from a different name. The horizontal axis gives the loop after which the specified states are swapped once. The vertical axis counts choices of the paired answer under the swap minus those under an equally large orthogonal perturbation on the same 1,000 questions. Bars show pointwise 95% intervals from 10,000 bootstrap draws of 500 whole tables. Markers are offset horizontally for readability.

**Conditions.** The two plain-text conditions use identical token IDs. A token is a piece of text processed in one step. The chat condition uses the post-trained model's own template. Each swap changes both the fixed inputs and the recurrent messages within one checkpoint. The fixed inputs are reset after the next loop, if any. A swap after loop three acts directly on the final readout layers. The middle panel includes the five options and the subsequent answer cue except for the last position. The right panel isolates that last position. The [complete table](tables.md) also reports the intervening question words.

**Interpretation.** A name swap still affects choices after loop two. The largest answer-site effect occurs after loop three. With the post-trained checkpoint, swapping the options and cue has a much larger effect in plain text than in chat. An [exploratory split](additional.md) finds that swapping only the five options yields 483 extra paired choices in plain text and 13 in chat. The size and location of the effects depend on how the model is prompted. These data do not identify the first loop in which an intermediate fact was computed.

[Vector PDF](sites.pdf) · [LaTeX](sites.tex) · [Data](sites_summary.csv) · [Plotting code](../../../../plot_review2_inkling_sites.py)
