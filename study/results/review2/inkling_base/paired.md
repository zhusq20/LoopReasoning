# Correct number probability and greedy accuracy before and after post-training

![Two fixed-depth checkpoints under the same plain-text prompt](paired.png)

**Caption.** Both checkpoints see identical plain-text prompts on 519 GSM8K and 195 SVAMP questions. The left panel averages the probability assigned to the complete correct number, including the probability of ending the number. The right panel shows the fraction of questions answered correctly under greedy decoding. Error bars show pointwise 95% bootstrap intervals from 5,000 draws of whole questions. Markers are offset horizontally for readability.

**Method.** Each model reads the question, a request to give only the final number, and the answer cue. A token is a fragment of text processed in one step. We run the indicated loop count at every position. To score an answer we multiply the probabilities along its standard tokenization and the probability that the next token does not start with a digit. All 714 answers are scored independently of candidate rank. For greedy accuracy we take the highest-probability token at each step. Missing and unfinished numbers count as errors. The [base checkpoint](https://thinkingmachines.ai/news/inkling-2-mini-base/) and its post-trained descendant both normally run three loops. The first two points use the native output layers at earlier exits.

**Interpretation.** For the base checkpoint, mean probability rises from 3.58% to 46.74% with three loops. Greedy accuracy rises from 3.92% to 66.25%. Both measures also rise after post-training. The comparison holds the input fixed. The assistant checkpoint normally uses a chat template, and its third-loop mean probability reaches 55.41% with that template in the previous run. The difference between the two curves is specific to the plain-text prompt. The [formatting check](format_protocol.md) examines how often greedy decoding first produces whitespace or a currency symbol.

[Vector PDF](paired.pdf) · [LaTeX figure](paired.tex) · [Source data](depth.csv) · [Plotting code](../../../plot_review2_inkling.py)
