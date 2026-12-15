# Probability of the complete correct number across loops

![Per-model probability trajectories with bootstrap intervals](depth_probability.png)

**Caption.** Each point is the mean probability of the complete correct number across the same 714 questions, including answers outside the first loop’s top five. The bands show pointwise 95% bootstrap intervals over questions. Each curve ends at the model’s default loop count. The panels use different horizontal and vertical scales.

**Measurement.** The model reads a math question and a direct answer cue. A token is a piece of text the model processes at once and can be as short as one digit. At each position, we supply the preceding reference tokens and read the probability of the next one. We multiply these probabilities along the standard tokenization and include the probability that the next token does not start with a digit. All positions run the indicated number of loops. This calculation uses the full output vocabulary and does not rescale scores over candidates. Each of the 5,000 bootstrap draws uses the same question indices across depths within a model.

**Reading the figure.** Ouro-2.6B rises from 1.67% to 17.37% in the first three loops and reaches 19.20% at four loops. Fixed Inkling rises most between its second and third loops. Huginn levels off near 2.2%. At the first loop, the points for Ouro-1.4B (3.07%) and fixed Inkling (2.96%) nearly coincide. Similar early probabilities can precede different changes over subsequent loops.

[Vector PDF](depth_probability.pdf) · [LaTeX figure](depth_probability.tex) · [Source data](depth_trajectories.csv) · [Plotting code](../../../plot_review2_probability.py)
