# Reasoning or Refinement? Revisiting the Inductive Bias of Pretrained Looped Language Models

The current paper framing and evidence are in [预训练循环语言模型的归纳偏置与逐轮计算](ICML2027_THESIS_zh.md). The plan below records the original experiment design of November 27.

**ICML 2027 | Research and experimental plan (v3)**  
**Date:** 2026-11-27  
**Status:** Proposed study; no new empirical results.  
**Scope:** Frozen, large-scale pretrained Looped LMs, with base and post-trained checkpoints distinguished.  
**Revision:** Supersedes v2. Intermediate-state probing is the central experiment. The independent-hop reliability/refinement null model is removed. No toy-model training, RL, or new architecture is required.

## 1. Motivation and research question

Looped language models offer an attractive way to increase latent computation by repeatedly applying shared Transformer layers. Two influential computational perspectives motivate this architecture:

1. **Progressive reasoning:** additional recurrent depth permits additional reasoning operations, potentially allowing the model to solve problems with longer compositional dependencies. Saunshi et al. [1] establish the expressive power of recurrence for iterative algorithms and latent counterparts of CoT. Geiping et al. [2] demonstrate reasoning performance gains from recurrent depth in a large-scale pretrained language model. More recently, Thinking Machines Lab [5] report that Inkling's variable-loop research model improves on N-Hop Lookup even beyond its maximum mid-training depth.
2. **Iterative refinement:** additional recurrent depth improves an existing solution or its latent representation, potentially approaching a fixed point. Yang et al. [3] study stable recurrent dynamics as a route to reliable test-time scaling. Blayney et al. [4] identify approximate layer-specific fixed points in several pretrained Looped LMs and recurring patterns of computation across loops.

Both perspectives are plausible, but the evidence for them is not directly comparable. Expressivity on task-trained models does not establish the computation learned during language pretraining. Better multi-hop accuracy does not by itself identify the internal sequence of operations. Likewise, an eventually stable latent trajectory does not tell us whether new reasoning steps were executed *before* convergence.

**Research question:** When additional loops improve a pretrained Looped LM's answer, do they construct new task-relevant intermediate results and use them to make further reasoning progress, or primarily improve a solution that has already been represented?

**Central thesis to test:** More recurrent computation is not necessarily more reasoning steps. The distinction should be established by tracking the emergence and causal use of intermediate computational results across loop depth, rather than inferred from output accuracy or hidden-state convergence alone.

This is an empirical question, not a pre-registered conclusion that all pretrained models are refiners. The two mechanisms can coexist: a model may execute several reasoning operations and then refine the result, or refine partial results while continuing the computation. We study the mechanism underlying a particular depth-dependent gain, not assign a permanent label to a model family.

### Evidence that must be respected

| Evidence | Consequence for our experiments |
|---|---|
| [1] Demonstrates algorithmic expressivity, including multi-hop tasks; [2] shows performance scaling in a pretrained LM. | Do not equate architectural capability or accuracy scaling with a particular learned algorithm. Do not impose one hop per loop; multiple operations may be parallelized or executed inside one recurrent block. |
| [4] Finds fixed-point-like dynamics in several models, but Ouro exhibits different behavior. | Do not assume all pretrained models converge. Measure semantic progress before, during, and after the observed convergence interval. |
| User-supplied Inkling reproduction [A] reports persistent motion after an initial contraction, over 128 passes. | Treat this as a finite-horizon observation of partial activations, not a proof of non-convergence or evidence of useful reasoning. Replicate on complete recurrent messages where possible. |
| [5] reports Inkling varloop N-Hop Lookup gains through 10 passes; it was exposed to 1–5 passes during mid-training and RL-trained at 3 passes. | Replicate this positive evidence rather than select tasks that favor refinement. The fixed-pass Inkling checkpoint in [A] is not the variable-pass checkpoint in [5]. |
| [7] studies the role of historical KV computation in depth gains. | Keep query-local computation and context computation separate where feasible. A deeper context can itself perform reasoning or refinement. |
| [8] studies latent states and output behavior in carry/re-read loop families. | Our contribution must go beyond logit stability or generic perturbation analysis: use known task-defined intermediate results and test their causal role. |

The paper should investigate the two perspectives rather than claim that prior authors constitute mutually exclusive camps. Observational differences across checkpoints alone cannot establish that a particular architectural feature caused the learned behavior.

## 2. Model suite and experimental scope

All language-model weights remain frozen. Only diagnostic probes are trained. A synthetic **evaluation dataset** is appropriate; a newly trained synthetic **toy model** is not a primary experimental subject.

| Checkpoint | Reason to include | Proposed depth grid |
|---|---|---|
| `thinkingmachines/TML-d24-varloop-research` | Direct positive reference for reported multi-hop depth extrapolation | 1, 2, 3, 5, 10 (official comparison); 4, 8, 16 if valid |
| Inkling-2-Mini, fixed-pass checkpoint | Same checkpoint family as [A]; compare dynamics against varloop | Native 3; forced 1, 2, 5, 10, 16 only after validating implementation |
| Ouro-1.4B Base | Carry recurrence and drift reference | 1, 2, 3, 4, 6, 8, 12, 16 |
| Huginn-0125 / 3.5B | Input-anchored recurrence and approximate fixed-point reference | 1, 2, 4, 8, 16, 32, 64 |
| Parcae-770M | Explicitly stability-oriented reference | Native training range, plus validated extrapolation depths |
| Ouro-2.6B Base, Dory-4B, retrofitted Llama | Optional scale/family and KV-localization robustness | Checkpoint-specific |

**P0 pilot:** Inkling varloop, Ouro-1.4B and Huginn. Then add the fixed-pass Inkling checkpoint, Parcae, and optional models. Do not omit an accessible checkpoint because its result contradicts the working hypothesis. Separate base models from post-trained models in results; where available, compare paired base/post-trained versions of the same family.

Depth counts are model-specific compute units, not a matched FLOP budget. Report recurrent block size, actual layer applications, precision, checkpoint revisions, and native versus forced-depth settings. Cross-family conclusions should be descriptive; a controlled pretraining study would be needed to isolate a training or architectural cause.

## 3. Dataset: N-Hop Lookup on pretrained language models

### 3.1 Reproduce the published setting

Use the N-Hop Lookup task from *Think Fast* [6, Appendix D.25], as evaluated by Thinking Machines [5]. A problem contains a chain of lookup tables linking fictional entities. All required knowledge is supplied in the prompt. The benchmark has 1,000 problems (100 per hop count, 1–10), freshly randomized tables, five answer choices, and letter exact-match scoring (20% chance).

The original data are available upon request rather than publicly released. Request the data from the authors and use their exact prompts/scoring when available. Until then, call our version a **reimplementation**, not an exact reproduction. The generator should be public if the project permits, and all newly generated test instances should have recorded seeds.

For Inkling varloop, first reproduce the official 1/2/3/5/10-pass no-CoT setup, including response prefilling. For other models, use comparable direct-answer evaluation with their appropriate templates. For mechanistic comparisons use one fixed prefix per instance and read the answer logits before any generated reasoning token. Report native free-generation direct-answer accuracy separately from constrained candidate accuracy; do not silently substitute one for the other.

### 3.2 Build a probing-friendly extension

For a k-hop task, construct maps f_1, ..., f_k over typed fictional entity pools and sample a start entity z_0. Store the entire gold trajectory:

$$
z_j=f_j(z_{j-1}),\quad j=1,\ldots,k,\qquad y=z_k.
$$

Example (illustrative, not copied from the original dataset):

```text
Name -> Color          Color -> Mineral        Mineral -> City
Neral -> Vesk          Vesk -> Kor             Kor -> Falen
Tovin -> Luma          Luma -> Dax             Dax -> Taren
Karel -> Zeth          Zeth -> Mir             Mir -> Olin

Question: Which city is associated with Neral?
A. Taren  B. Olin  C. Falen  D. Virel  E. Soren
Answer:

Gold intermediate states: [Vesk, Kor, Falen]
Gold final option: C
```

Use random bijective maps as the primary controlled extension: with uniform start entities, every candidate at a given stage is marginally equally plausible absent the query-to-table computation. Resample tables and shuffle their row order, distractors and final-option order. Record table size, token count, tokenizer segmentation, entity surface forms, and positions. Use a symbolic solver to verify every target, and keep all intermediate identities for analysis only. This extension is our proposed design, not a claim that the original benchmark uses bijections or these exact controls.

**Crucially, the primary probing experiment feeds the full, unchanged k-hop question to the model at every depth.** Do not ask it to answer hop 1, then hop 2, etc. That would change the task and could not reveal what the model computes while answering the original question. Separate prefix queries are permitted only as diagnostic controls.

### 3.3 Controls built into the generator

- **Same tables, different start entity:** produce matched questions in which every table and candidate set is unchanged, but the query's start entity and gold chain differ. This tests whether a probe extracts query-conditioned information rather than entity presence or positional shortcuts. Keep such groups together in the data split.
- **Fixed context budget:** include conditions holding total table/row count and approximate token count constant while varying the number of relevant dependency steps. Keep extraneous tables from creating alternate paths. In the original-format sweep, report length as a confound rather than pretend it is constant.
- **Same depth, different retrieval load:** vary rows and distractors at fixed hop count. Include difficult 1-hop lookup and easier multi-hop lookup as controls. These are diagnostic task manipulations, **not** a model that predicts multi-hop accuracy from single-hop accuracy.
- **Entity and formatting robustness:** randomize entity labels and answer options; use matched entity token lengths or length-aware scoring. Test held-out tables, prompt templates, and, where feasible, novel entity pools.
- **Options leakage:** use an additional no-options answer prefix for probing, with the same question and tables. Report closed-set behavior separately; intermediate probe candidates must not be appended to the model's original input. This prevents a probe from treating final MCQ option tokens as evidence of completed reasoning.

Original-format reproduction and controlled extension should have separate reported results. Use the original 1–10 hop range, then select 3–6 hops for intensive intervention pilots based on pre-specified dynamic-range criteria (not the desired direction of results).

### 3.4 Natural-language robustness (secondary)

If the core study succeeds, add a genuine parametric-knowledge composition benchmark, e.g. SOCRATES [9]. Evaluate component-fact knowledge and avoid interpreting unknown facts as failed reasoning. Its task distribution differs from lookup; do not pool results to make universal claims. This is optional, not a prerequisite to the main N-Hop Lookup study.

## 4. Experiment 1 — Behavioral foundation: More loops, more hops?

**Purpose:** establish where additional loop depth helps or hurts the same frozen model, and identify the regimes that the mechanistic experiment must explain. This is not the main mechanism-identification experiment.

For model M, evaluate each instance at all valid depths r and compute:

$$
A_M(r,k)=\Pr(\hat y_r=y\mid k\text{-hop problem}).
$$

Report accuracy, correct-answer log probability or option margin, shallow-wrong/deep-correct transitions, shallow-correct/deep-wrong transitions, and the complete depth-by-hop matrix. Use paired confidence intervals since every depth uses the same question. If useful, summarize the largest contiguous reliably solvable hop count at pre-specified accuracy thresholds, but do not treat that summary as evidence for additional operations.

**Primary figure:** accuracy versus hop count, one curve per loop budget, following [5]; one panel per model. Show chance level and each model's training/native depth range. Plot depth-related changes as a secondary heatmap.

**Interpretation:** an expanding performance frontier motivates the mechanism question but does not settle it. A model may improve a previously formed, noisy multi-hop solution without executing additional hops. Conversely, poor performance can reflect prompt mismatch or task difficulty; it is not evidence that the model is a refiner. No independent-hop error model, product of single-hop accuracies, or fitted residual 'composition gain' is used.

## 5. Experiment 2 — Core: Intermediate-state probing across recurrent depth

**Question:** When answering the same k-hop question, at which recurrence depths do individual intermediate results become accessible, and do later loops exhibit evidence of new compositional progress rather than merely strengthening earlier representations?

This is the primary contribution and should receive most experimental effort.

### 5.1 Extract comparable activations

Let h_(r,t) be the hidden representation at token position t after recurrent pass r. Save activations from a single fixed-prefix trajectory, with no generated CoT. Collect the prelude/initial state (r=0, when defined), the end of each loop, and selected internal layers for a robustness check. Use the native coda/readout at each stopping depth when measuring next-token predictions. Check that any depth-dependent terminal logic makes a saved intermediate readout equivalent to a true run at that depth; otherwise perform separate native runs.

Primary positions: the final query/answer-prefix token and the final substantive query token. Secondary positions: start-entity mention, table-row positions, and a small pre-specified set of answer-prefix tokens. This reduces the risk of concluding that a result is absent simply because it resides elsewhere. Positions are chosen on pilot data, not the held-out test set.

For Inkling, capture both cross-pass block messages and appropriate attention-residual states; these are not automatically interchangeable with the residual streams of Ouro and Huginn. Use the recurrent boundary of each architecture consistently. Log the exact tensors, pass indices, and code revisions used.

### 5.2 Probe individual intermediate entities

For each original question x, let C_j(x) be the candidate entity set of the j-th target domain, including all possible table outputs for that step (or a fixed-size, uniformly sampled distractor set when necessary). Probe the identity of z_j, for every j=1,...,k, from the same hidden state h_(r,t).

Use a low-capacity entity-conditioned linear readout as the primary probe:

$$
\begin{aligned}
s_{r,j,t}(v\mid x) &= e(v)^\top W_j\,\widetilde h_{r,t},\\
q_{r,j,t}(v\mid x) &= \operatorname{softmax}_{v\in C_j(x)}s_{r,j,t}(v\mid x).
\end{aligned}
$$

Here e(v) is a fixed candidate representation (e.g., native token embedding for single-token fictional entities, or pre-specified mean pooling of constituent embeddings for multi-token names); W_j is a learned linear map, optionally low-rank, and hidden-state normalization is fitted only on probe-training data. If using a fixed candidate vocabulary, a simple multinomial linear classifier is an alternative. Candidate embeddings must not encode the correct chain or use contextual representations that already reveal the answer.

Train and test on disjoint table/query groups. For held-out entity experiments use the entity-conditioned scoring probe, not an output classifier with unseen classes. Fix probe capacity, optimization budget, label count, and split policy across compared depths. If separate targets or models require different dimensions, disclose those choices.

We should use three complementary readouts:

| Readout | What it tests | Limitation |
|---|---|---|
| Native logit lens / native coda on loop states | Whether intermediate entities are directly accessible to the output head | The head was trained to output the final answer, not arbitrary intermediate results; a null is weak evidence. |
| **Depth-shared linear probe** | A common decoding rule for the same intermediate identity across loops | May miss information encoded differently at different depths. |
| Depth-specific linear probe | Information accessible after accounting for depth-dependent representational geometry | A better-trained or better-aligned decoder can look like computation progress. |

Use a shared probe per target hop (or a fixed hop-conditioned parameterization), trained on balanced depth samples. Supplement it with a train-depth × test-depth generalization matrix to identify whether later states contain new accessible information or merely a different encoding. Treat higher-capacity MLP probes only as a sensitivity analysis; they may learn to solve the task themselves. Do not fine-tune the LM.

### 5.3 Primary measurement: the semantic progress matrix

For each model and fixed task length k, define

$$
P_M(r,j\mid k)=\Pr\left[\arg\max_{v\in C_j(x)}q_{r,j,t}(v\mid x)=z_j\right],
\qquad j=1,\dots,k.
$$

Make a heatmap with **x-axis = recurrent depth r**, **y-axis = target intermediate hop j**, and color = held-out probe accuracy or chance-normalized accuracy. For variable candidate-set sizes, use per-instance chance and report raw scores too. Do not confuse the number of task hops with the number of loops.

Illustrative, not observed:

```text
Progressive computation candidate            Refinement candidate
             Recurrent depth                              Recurrent depth
Hop       1   2   3   4   5   6              Hop       1   2   3   4   5   6
z1        H   H   H   H   H   H              z1        M   H   H   H   H   H
z2        L   H   H   H   H   H              z2        M   H   H   H   H   H
z3        L   L   H   H   H   H              z3        M   M   H   H   H   H
z4        L   L   L   H   H   H              z4        M   M   H   H   H   H
z5        L   L   L   L   H   H              z5        M   M   H   H   H   H

H = high accessibility; M = medium; L = low. These are schematic hypotheses,
not expected numerical results or a rule that one loop must equal one hop.
```

Under progressive computation, later intermediate results may become accessible later, with earlier dependency results available first. Under refinement, several results may already be accessible at shallow depth and improve together, or final-answer evidence may strengthen without any detected new dependency-resolving computation. Both patterns may be nonmonotonic, and parallel computation or changes in representation geometry may yield other patterns.

Supplement the heatmap with:

- Correct entity rank, true-versus-distractor margin, and probe cross-entropy, to separate discrete accuracy from gradual improvements in accessibility.
- First reliable accessibility depth T_j, defined using a pre-specified chance-adjusted threshold and persistence window, with right-censoring for never-accessible entities. Report threshold sensitivity; this is an *accessibility* time, not a proven computation time.
- Paired depth-induced changes for shallow-wrong/deep-correct examples, shallow-correct/deep-correct examples, and persistently incorrect examples. Always report the unconditional full set first; conditional groups are descriptive, not randomly assigned.
- Across-depth transfer, and selected within-loop layers to determine whether multiple hops already become accessible inside one recurrent block.

### 5.4 Essential probe controls — without toy models

1. **Query selectivity:** same tables, different start entity. A valid probe should track the correct chain for each query; merely decoding which entities occur in the prompt is insufficient.
2. **Input-only baselines:** candidate frequency, row/position heuristics, shuffled query, and the r=0/prelude representation when available. A high-capacity probe that can derive the gold chain from these controls is not suitable as evidence of newly computed information.
3. **Random-label baseline and held-out splits:** random targets matched in type, size, and marginal frequency; disjoint table groups; held-out templates/labels where possible. Keep the same randomization for depths. Report train/test probe performance to expose memorization.
4. **Positive accessibility check in the same frozen LM:** construct a matched prompt that directly supplies the target entity, or asks for a shortened j-hop prefix using the same tables. Establish that the probe family can recover information when the LM successfully represents or produces that entity. These are separate control prompts, not replacements for the original full-chain task. This tests sensitivity, not proof of an internal state in the full task.
5. **Depth geometry:** compare shared and depth-specific probes, and cross-depth transfer; match sample counts, preprocessing, candidate difficulty, and probe capacity. A failed early-depth probe alone cannot prove the entity was not computed.
6. **Output-choice/position controls:** compare no-options prompts, option permutations, candidate distractor matching, and multiple pre-specified token locations.

### 5.5 What probing can and cannot show

A consistent depth-dependent emergence of z_j is evidence about **when task-defined information becomes decodable**. It is more directly relevant than final-answer accuracy or generic hidden-state similarity. However, it is not by itself a causal proof that later loops executed hop j or used z_(j-1). A model may encode a result before our linear probe can recover it, or a probe may exploit accessible information without the LM using that representation.

The key follow-up is therefore a targeted causal intervention in the *same pretrained model*.

## 6. Experiment 3 — Causal validation: Does a later loop use the earlier result?

This experiment validates the interpretation of Experiment 2. Prioritize a small number of high-quality intervention conditions rather than broad, unvalidated patching across all models.

### 6.1 Construct counterfactual recipient and donor trajectories

For a recipient graph, suppose the original path is:

```text
Recipient:    A -> B -> D -> F
                    C -> E -> G   (alternative valid continuation)
Donor graph:  X -> C -> H -> J
```

The donor and recipient share entity types, comparable positions and formatting, but their suffix maps differ. Replacing the recipient's intermediate B by C should make the recipient's own remaining maps yield G. Require G to differ from the original answer F and donor answer J. Generate such pairs by construction and verify with the symbolic solver.

Match donor and recipient on target hop j, task length, prompt structure and candidate sets; select a pass r and token location with a validated intermediate-state probe. Avoid copying an entire donor prefix/cache, which would alter the recipient's rules. For a simpler donor control, use a shortened j-hop query that stops at C; do not present the recipient counterfactual final answer G to the donor.

### 6.2 Intervention protocol

1. Collect clean recipient and donor states at the same recurrence boundary. Fit the semantic projection or alignment on the probe-training split, then freeze it.
2. Replace or steer the identified intermediate representation in the recipient toward C (e.g., subspace interchange or a norm-matched activation patch). Start with a small pre-specified patch-strength sweep on development data. Keep the recipient's input, other states and suffix rules fixed. For Inkling, intervene on the appropriate messages and record the exact state components changed.
3. Verify **immediate intervention efficacy**: an independently trained diagnostic probe indicates C rather than B at the intervention site, without simply installing the final answer G. Record the full state/activation perturbation magnitude. Probe evidence here is a check, not a guarantee of semantic validity.
4. Resume the recipient recurrence for m additional passes (m=0,1,2,... within the model's valid range). Use the native coda to score the final answer at every stop. Check downstream z_(j+1), z_(j+2), ... using the frozen probes from Experiment 2.
5. Compare the change in probability and rank of G against F, J, and other matched options. Count success only when the predicted answer is consistent with the recipient's remaining lookup rules, not merely copied from the donor.

$$
C(r,j,m)=\Pr[\hat y_{r+m}=G\mid \text{intervene on }z_j\text{ at pass }r].
$$

Report the unconditional intervention success rate and a separately labeled rate conditional on the pre-registered efficacy check. Conditioning is diagnostic and can introduce selection bias. The key signature is a specific, rule-consistent downstream change that depends on later computation, ideally accompanied by successive changes in intermediate entities. Compare m=0 and m>0 explicitly: an immediate answer change could reflect a readout shift, rather than a newly executed recurrent operation.

### 6.3 Controls and interpretation

Use identity/no-op patches, same-intermediate donors, matched wrong-intermediate donors, random or orthogonal norm-matched directions, direct final-answer steering, and donor-final-answer leakage checks. A change to another valid intermediate should produce its own recipient-consistent continuation. Use a separate perturbation protocol that ablates/corrupts the original intermediate representation, followed by a clean restoration where feasible, to test necessity and rescue as complementary evidence.

Positive controls must use the same real pretrained checkpoint. For example, use short chains the model already solves and test whether replacing an accessible intermediate alters a subsequent lookup; also verify a direct readout/steering manipulation on a simple answer task. A control prompt that explicitly supplies the new start entity can establish the model's ability to compute the expected suffix, but does not establish that our latent patch worked. If a robust causal assay cannot be validated, report the mechanism as unresolved; do not interpret intervention failure as confirmation of refinement.

Successful recomposition is evidence that the model can use the manipulated intermediate representation for additional computation. To strengthen a claim about *natural*, unperturbed recurrence, require agreement with unperturbed probe trajectories and selective ablation/rescue, rather than relying on steering alone. A sufficiently strong artificial intervention can elicit computation not normally used by the model.

**Primary mechanistic figure:** semantic progress heatmap (E2) beside counterfactual answer/intermediate trajectories across remaining passes (E3). We should not claim that each pass corresponds to exactly one hop, even if a heatmap looks diagonal.

## 7. Experiment 4 — Semantic progress versus recurrent dynamics

Use the **same N-Hop Lookup examples and checkpoints** from Experiments 1–3. This links the multi-hop evidence in [5] to the fixed-point evidence in [4] rather than comparing unrelated tasks or different versions of Inkling.

Let s_r be the complete loop-to-loop state, including cross-pass messages, cache or pass-dependent conditioning as applicable. A simple residual measure is

$$
d_r=\frac{\|s_{r+1}-s_r\|_2}{\|s_r\|_2+\epsilon}.
$$

Report per-component measures when concatenation or normalization is not comparable. Add cosine similarity, state norm, pairwise recurrence distances, distances to the late state (not sufficient alone because they vanish at the endpoint), native output JS divergence, and accuracy/NLL. Separate the performance-relevant depth range from the long-horizon stress test (e.g., up to 128 passes when supported). Use a persistence window and threshold-sensitivity analysis for a finite-horizon approximate convergence time; right-censor rather than assume convergence beyond observation.

Overlay semantic accessibility and causal evidence from E2/E3 with these dynamics. Ask:

- Does an approximately convergent model already exhibit progressive computation before settling?
- Does an apparently non-convergent model continue to show useful semantic progress, or only latent motion after behavior saturates?
- On higher-hop examples, do intermediate states become accessible later, and does the observed convergence time change? Does this persist under matched retrieval and context controls?
- Within **Inkling varloop itself**, are the reported 5–10-pass behavioral gains associated with new accessible/causally used intermediate results? Does its recurrent state resemble the fixed-pass checkpoint in [A]?

Repeat the attachment's GSM8K diagnostic as a separate replication if feasible. For the fixed-pass Inkling extension, capture full messages and distinguish the first/last-pass logic from the recurring transition; check the lag-3 echo, precision, and hooks. The attachment tested 256 examples and reports continued motion in partial states over 128 passes, not a mathematical proof of an infinite-horizon property. Do not attribute its result to the varloop checkpoint without measurement.

A fixed point is a dynamical property. Progressive reasoning and eventual convergence are compatible. Persistent hidden-state motion is neither sufficient evidence of progress nor necessary for it. Refinement may also change the answer and need not converge in the observed window.

## 8. Confound check — Where does computation occur?

Historical-context computation may account for gains that are mistakenly attributed to current-token latent reasoning [7]. On a pre-specified subset, compare shallow/deep context and shallow/deep query-token processing in a 2×2 design. Preserve the native attention/cache semantics when possible, and validate the diagonal configurations against ordinary inference. For current-token depth comparisons, hold the historical context states fixed. If an architecture cannot support valid decoupling, state the limitation rather than force a mismatched cache.

Repeat the intermediate-state probe at selected context and query positions. A context computation that constructs a multi-hop intermediate result is still progressive reasoning; location is independent of mechanism. A fixed-depth context condition is especially important when claiming that extra *current-token* loops execute further operations. Mixed-depth cache substitution is an intervention and may introduce distribution shift.

Treat this as a targeted robustness check rather than a second main paper. Expand only if it materially changes the central interpretation.

## 9. Analysis and interpretation plan

### 9.1 Primary and secondary endpoints

- Primary: E2 held-out intermediate-state accessibility matrix and cross-depth probe transfer; E3 specificity of recipient-consistent recomposition and its dependence on remaining passes.
- Supporting: E1 paired depth-dependent accuracy changes; E4 correspondence between semantic evidence and finite-horizon recurrent dynamics; cache/query localization.
- Report results per model, task length, and depth. Compare within-model effects first. Use paired/cluster bootstrap over independent table groups; do not count tokens, layers, or repeated passes as independent examples. Use multiple probe seeds (e.g., three) and quantify uncertainty. Freeze primary positions, candidate sets, metrics and comparisons after the pilot. Reserve an untouched final evaluation split.

Pilot targets: original-style 100 instances per hop, plus a separate probing dataset; for probes, initially 2,000–5,000 independent table groups for training across selected hop lengths, 500–1,000 development/test groups each, subject to profiling and learning curves. For a confirmatory behavior sweep, target 300–1,000 fresh instances per informative hop stratum. For causal intervention, begin with 50–100 matched pairs, then target 200–500 independent pairs for each principal comparison where feasible. These are planning targets, not measured compute requirements. Choose final sizes based on pilot variance, statistical power, and actual resource use. Retain floor/ceiling cases in descriptive summaries even when they are unsuitable for intensive interventions.

### 9.2 Pre-specified interpretation matrix

| Observed pattern | Supported interpretation | Not supported |
|---|---|---|
| Multi-hop accuracy improves with depth, but only E1 is available | Behavioral depth benefit | More reasoning operations have been identified |
| Intermediate entities become accessible in a dependency-consistent order; strong selectivity controls pass | Evidence consistent with progressive semantic computation | Proof of causal use or exactly one hop per loop |
| E2 progression plus validated, specific recomposition requiring later loops, and natural-path ablation/rescue | Strong evidence of progressive computation in the tested model/task | All Looped LMs implement that algorithm |
| Several task-relevant results are accessible early, later answer/representation quality improves, and validated interventions find no further composition | Evidence consistent with refinement in the observed regime | Proof that internal reasoning is absent, or that all tasks are refinements |
| Early progression followed by refinement/saturation | Coexistence of both mechanisms | A contradiction of either prior perspective |
| Non-convergent dynamics plus validated progressive computation | Approximate convergence over the tested interval is not necessary for the observed progress | Proof the trajectory never converges |
| Non-convergent dynamics but no detected semantic progress | Continued state motion alone does not demonstrate reasoning | Proof of useless computation in every task |
| Inconclusive probe, floor/ceiling performance, invalid intervention, or missing checkpoint | Unresolved or limited evidence | A default classification as refinement |

An empirically meaningful paper may find one mechanism predominates within the tested suite, or establish a robust conditional coexistence. Do not make universal prevalence claims from a purposively selected set of models. Do not infer the causal effect of pretraining or an architectural bias from heterogeneous model comparisons alone.

## 10. Implementation roadmap

| Stage | Work | Exit criterion |
|---|---|---|
| P0-A | Implement N-Hop generator, symbolic verifier, frozen-model adapters and direct-answer scoring. Run Inkling varloop and request original data. | Native logits match reference implementation; official-style behavioral curve is reproduced within uncertainty or discrepancies documented. |
| P0-B | Collect fixed-prefix loop trajectories from Inkling varloop, Ouro and Huginn. Build shared/specific linear probes and matched-query controls. | Held-out probe results, chance/input-only baselines and sensitivity checks are available. |
| P0-C | Generate semantic progress heatmaps and cross-depth transfer. Add fixed-pass Inkling and Parcae when feasible. | Identify informative depth ranges and report both positive and null patterns across checkpoints. |
| P1-A | Develop recipient/donor counterfactual pairs; validate intervention on the same pretrained checkpoints. | Rule-consistent recomposition, efficacy, specificity and null controls, or explicit inconclusive outcome. |
| P1-B | Measure same-example dynamics and context/query localization; replicate [A] on complete state where possible. | Connect behavior, semantic progress and dynamics without mixing checkpoint evidence. |
| P2 | Optional natural-language benchmark and additional models; finalize uncertainty, limitations and paper figures. | Robustness and writing, no new RL or toy-model training as a dependency. |

Suggested initial repository organization:

```text
loop_reasoning/
  configs/                 # model revisions, loop grids, split seeds
  data/
    generate_lookup.py     # original-style + controlled extension
    validate_lookup.py     # symbolic path and counterfactual validation
  models/                  # checkpoint-specific adapters and hooks
  experiments/
    behavior.py            # E1
    extract_states.py      # fixed-prefix trajectory extraction
    train_probes.py        # E2; shared and depth-specific
    eval_probes.py         # selectivity, transfer, heatmaps
    intervene.py          # E3; patching/ablation/rescue
    dynamics.py           # E4; finite-horizon diagnostics
    localize_compute.py    # context/query confound check
  analysis/                # paired bootstrap, plotting, paper tables
  results/                 # manifest, per-instance scores and metadata
```

Minimum saved metadata: instance/table-group ID, seed, complete gold chain, candidate sets, tokenized prompt and answer position, checkpoint revision, precision, pass configuration, probe split/seed, activation tensor names, native option logits and intervention settings. Stream or shard activations for long-depth models; initially save only required positions/loop boundaries, with full-context capture for targeted checks. Validate memory and kernel feasibility before scaling experiments.

## 11. ICML 2027 paper narrative

**Working title:** *Reasoning or Refinement? Revisiting the Inductive Bias of Pretrained Looped Language Models*

**Introduction draft (before results):**

> Looped language models have emerged as a promising architecture for scaling latent computation through repeated applications of shared Transformer layers. Two influential perspectives motivate recurrence: it can execute additional steps of an iterative reasoning algorithm, enabling increasingly complex compositional computations [1, 2], or progressively refine latent solutions, potentially approaching stable fixed points [3, 4]. Recent evidence on pretrained models supports both perspectives: additional recurrent passes improve multi-hop task performance [5], while several looped models exhibit convergent latent dynamics [4]. These observations, however, do not establish what computation successive recurrences perform. We investigate this question by tracing task-defined intermediate results in frozen pretrained models, testing their causal use by subsequent loops, and relating semantic progress to recurrent dynamics.

**Proposed main figures:**

| Figure | Main message |
|---|---|
| Fig. 1 | Reproduce and extend N-Hop Lookup across models: more loops can improve performance, but the mechanism is undetermined. |
| **Fig. 2 (core)** | Loop × intermediate-hop heatmaps and cross-depth probe transfer reveal when query-conditioned semantic results become accessible. |
| **Fig. 3 (core)** | Counterfactual intermediate-state interventions test whether subsequent loops use these results to recompute the answer. |
| Fig. 4 | Same-example analysis relates evidence of semantic progress to convergence, drift, and persistent motion. |
| Appendix / compact table | Probe controls, input formatting, task length, model variants, context/query depth and other robustness checks. |

The core contribution is a mechanistically grounded answer to the two-perspective question, not a new benchmark score, a catalog of dynamics, or a proposed training algorithm. The final abstract and headline must be determined by the data. If causal validation fails, narrow the paper to intermediate-state accessibility and qualify the mechanism claims rather than asserting refinement by elimination.

## 12. References

[1] Saunshi et al. (2025). *Reasoning with Latent Thoughts: On the Power of Looped Transformers.* ICLR 2025. https://arxiv.org/abs/2502.17416

[2] Geiping et al. (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach.* https://arxiv.org/abs/2502.05171

[3] Yang et al. (2026). *Stabilizing Recurrent Dynamics for Test-Time Scalable Latent Reasoning in Looped Language Models.* ICML 2026. https://proceedings.mlr.press/v306/yang26t.html

[4] Blayney et al. (2026). *A Mechanistic Analysis of Looped Reasoning Language Models.* NeurIPS 2026, arXiv v2. https://arxiv.org/abs/2604.11791v2

[5] Thinking Machines Lab (2026-11-20). *Introducing Inkling 2 Mini*, official technical report, No-CoT capabilities section. https://thinkingmachines.ai/news/inkling-2-mini/ ; varloop model card: https://huggingface.co/thinkingmachines/TML-d24-varloop-research

[6] Ward et al. (2026). *Think Fast: Estimating No-CoT Task-Completion Time Horizons of Frontier AI Models.* Appendix D.25 (N-Hop lookup) and A.16. https://arxiv.org/html/2606.07157v4

[7] *Loop Behind: Rethinking Where Extra Loops Pay Off in Looped Language Models.* Community report (2026-11-24). https://huggingface.co/blog/XijieGong/loop-behind-rethinking-where-extra-loops-pay-off-i

[8] Olszowiec et al. (2026). *Monitoring latent reasoning in looped language models.* Preprint. https://arxiv.org/abs/2610.18127

[9] *Do Large Language Models Perform Latent Multi-Hop Reasoning without Exploiting Shortcuts?* SOCRATES benchmark and code: https://github.com/google-deepmind/latent-multi-hop-reasoning

[A] User-supplied `Looped Fixed Points (Copy).md`: reproduction of [4] and extension to fixed-pass Inkling-2-Mini. Raw curves, logs and code have not been independently executed for this plan.

**Limitations and decisions:** The motivating publications and official N-Hop setup were checked against the cited sources; exact original task data have not been obtained. The controlled generator, probe architecture, causal intervention procedure, sample sizes and checkpoint depth grids are proposed designs, not verified empirical results. Inkling fixed-depth extrapolation and full-state hooks need validation. This revision deliberately removes the refinement null model based on multiplying single-hop success probabilities and excludes toy-model training, while retaining genuine multi-hop task evaluation on frozen language-model weights. Literature novelty and the final ICML 2027 submission requirements should be checked before submission.
