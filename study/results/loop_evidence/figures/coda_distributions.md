# Recurrent and post-coda states at the answer position

Variable-depth Inkling reads each arithmetic question and its direct-answer prompt up to the position immediately before the first numerical answer token. A token is a unit of text processed by the model. All panels use the same 714 questions with single-token numerical answers (519 GSM8K and 195 SVAMP). At each loop depth, the recurrent vector contains the two mutable messages (4,608 coordinates). The post-coda vector contains the final normalized state passed to the vocabulary projection (2,304 coordinates).

**Upper left.** Linear centered kernel alignment (CKA) compares which pairs of questions have similar representations in each space. Filled markers show alignment for the same questions. Open markers show the median over 199 permutations of question identities within the four dataset and reference-step groups. Gram matrices omit self-pairs and use U-centering. At readout loop *t*, the green series compares the update from *t* − 1 to *t* in each space. Full-state alignment ranges from 0.45 to 0.50. Update alignment falls from 0.24 for loops 1–2 to 0.09 for loops 4–5.

**Upper right.** For each transition, Spearman correlations compare the relative sizes of a question's loop and post-coda steps, or the post-coda step and the signed change in log probability of the correct answer token. A step measures the Euclidean norm of the update divided by the previous norm in its own space. Whiskers show pointwise 95% percentile intervals from 3,000 paired question bootstrap samples within the same four groups (seed 119).

| Transition | Loop step vs. post-coda step, ρ [95% CI] | Post-coda step vs. change in correct-token log probability, ρ [95% CI] |
|---|---:|---:|
| 1 to 2 | 0.265 [0.194, 0.332] | 0.164 [0.088, 0.239] |
| 2 to 3 | 0.510 [0.451, 0.563] | 0.242 [0.165, 0.319] |
| 3 to 4 | 0.485 [0.423, 0.542] | 0.090 [0.007, 0.170] |
| 4 to 5 | 0.540 [0.480, 0.593] | −0.028 [−0.112, 0.053] |

**Lower panels.** The empirical cumulative curves show the percentage of all questions whose relative step is at or below a given value from loop four to loop five. Each point in the scatter plot is one of the same questions, with its loop step on the horizontal axis and its post-coda step on the vertical axis. The dotted diagonal marks equal relative changes. The median changes are 11.84% and 11.52%. Across questions, larger final loop steps tend to accompany larger post-coda steps. The size of the post-coda step has little association with whether the correct token gains probability in this transition.

Designed for a two-column span of 6.85 inches. [Figure PDF](coda_distributions.pdf) · [LaTeX figure](coda_distributions.tex)
