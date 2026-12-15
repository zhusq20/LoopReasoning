# Figure 10b. GSM8K accuracy versus inference FLOPs

**Caption.** Accuracy on the same 128 GSM8K questions versus mean inference FLOPs per question. Each curve follows CoT limits of 0, 32, 96 and 192 tokens and natural completion, in order. The horizontal axis is logarithmic.

**Conditions and interpretation.** This one-column export uses the same 15 data points as the [compact panel](figure10b.md). At about 1.871 TFLOPs per question, one loop with natural completion solves 120 questions and five loops with a 32-token CoT solve 67. At 0.938 TFLOPs, three loops with no CoT outperform all tested one-loop settings within budget. See [source data](summary.csv) and [LaTeX](figure10b_column.tex).
