# Loop roles at the direct-answer position — implementation plan

> Executed natively in this session (the user asked to start immediately). Steps use checkbox syntax.

**Goal:** Run experiments 1–4 of `LOOP_ROLES_PROTOCOL_zh.md` on seven frozen looped LMs and write the report.

**Architecture:** One data module (714 items, prompts, answer tokenization), one engine module that runs any model to K loops over a batch of token sequences and yields per-loop logits at requested positions plus the answer-position state (with optional steering and an exit-gradient helper), one collection script per experiment family, one scoring script, one plotting script, one report.

**Tech stack:** `~/.venvs/loopexp` (torch 2.8). Inkling and Dory with `PYTHONPATH=/tmp/lk_transformers_527`, Parcae with `PYTHONPATH=/tmp/lk_parcae/src`. RLT native executor from `vllm-rlt` for Ouro, Huginn and Parcae. GPUs 3, 6, 8.

**Spec:** `study/LOOP_ROLES_PROTOCOL_zh.md`

## Global constraints

- Items: 264 two-step GSM8K (`coda_trajectory.items`, GSM8K only), 255 GSM8K 3–6 step and 195 SVAMP two-step (`coda_more_math.load_items`). The same 714 for every model.
- Prompt: `token_positions.prompt_text(question, "direct", name, tk)`.
- R/K: ouro-1.4b 4/16, ouro-2.6b 4/16, huginn-0125 32/128, parcae-770m 8/32, dory1.0-4b-bf16 2/8, tml-d24-varloop-research 5/20, inkling-2-mini 3/12.
- Huginn and Parcae random initial states are seeded per item (seed = 1301 + item index), identical across all sequences of the same item.
- An answer ends at the first generated token whose text does not start with a digit, capped at 6 tokens.
- α grid {0.25, 0.5, 1, 2}. Dev split = items whose sha256(key) puts them in the first 20%.
- No commits unless the user asks.

## Review focus

1. Huginn merges the space and digits into one token. The answer span must be located by character offsets, and the prompt prefix must be identical across all candidates of an item (assert).
2. BOS offsets for Huginn and Parcae: logits row j predicts token j+1 of `[BOS]+ids`.
3. A random initial state that differs between two batch compositions would make the greedy tree inconsistent. Check that the same item in two different batches gives identical answer-position logits.
4. Steering with α = 0 must reproduce the unsteered answer exactly.
5. The exit gradient must point the right way: a small step along d raises log p(a′) − log p(a) at the same loop.

---

### Task 1: Data module

**Files:** create `study/loop_roles_data.py` and `study/test_loop_roles_data.py`.

**Produces:**
- `load_items() -> list[dict]` with keys `key` (str, e.g. `"GSM8K:23"`), `dataset`, `id`, `steps` (int), `question`, `values` (list[str], intermediates then final), `exprs` (list[str]), `numbers` (problem integers ≤ 999 as str), `dev` (bool).
- `replacement(item) -> tuple[str, str] | None`, giving (a′, f(a′)) per the protocol (first-token constraint checked later by the model script).
- `answer_tokens(backend, prompt, s) -> tuple[list[int], list[int]]`, giving prefix ids and answer ids from character offsets.

- [ ] Tests: `len(load_items()) == 714`. Step counts are 459 two-step, 162 three-step, 93 with four to six steps. Every `values[-1]` equals the dataset answer. For GSM8K test item 0, `values == ["9", "18"]`. `replacement` returns f(a′) equal to `eval(exprs[-1] with a→a′)`, an integer in [0, 999], not in `{a, values[-1]} ∪ numbers`. The `dev` share is between 15% and 25%.
- [ ] Implement, run `pytest study/test_loop_roles_data.py`, expect PASS.

### Task 2: Engine

**Files:** create `study/loop_roles_engine.py`.

**Produces:**
- `load(name) -> Engine`. Attributes: `name`, `tk`, `backend`, `R`, `K`, `bos` (bool), `digit_start` (bool tensor [V]).
- `Engine.run(seqs, K, read, seeds, steer=None)` yields, for k = 1..K, `(logits: list[Tensor[n_read_i, V]], state: Tensor[B, d])`. `read[i]` lists positions in `seqs[i]`, where position p means "predict token p+1". `steer` maps k to a list of `(i, vector)`, added to the last position's state after loop k.
- `Engine.exit_grad(seq, k, seed, tok_a, tok_b) -> Tensor[d]`, giving ∂(log p(tok_b) − log p(tok_a))/∂h_k at the last position.
- Families: RLT (Ouro, Huginn, Parcae, following `coda_trajectory.rlt_steps`), Inkling (`PackedPrompt`, following `ink_steps`), Dory (HF hooks, following `latent_positions.dory_steps`).

- [ ] Check A: at loop R on the 264 two-step prompts, top-1 at the answer position agrees with `results/token_positions/<model>.jsonl.gz` (`mode == "direct"`, `top[R-1]`) on ≥ 99% of items. Huginn and Parcae may differ only through the initial state, so report the rate.
- [ ] Check B: for Huginn and Parcae, the same item in two different batches gives identical logits.
- [ ] Check C: `steer` with a zero vector gives identical logits. `exit_grad` passes the finite-difference sign check on 8 items.

### Task 3: Collection for experiments 1, 2 and 4

**Files:** create `study/loop_roles.py MODEL`, writing to `study/results/loop_roles/<model>/`.

- [ ] Pass A, prompt only, all positions. At the answer position, record top-10 ids and log-probabilities, entropy, KL(p_k‖p_{k−1}), total variation, state step, and the full-vocabulary rank of each candidate's first token. At question positions, record arrays over [positions, K]: top-1, log p(true next), entropy, KL to the previous loop, and whether top-1 was in the previous loop's top-5. Save to `answer.jsonl.gz` and `question.npz`.
- [ ] Pass B, greedy tree. For every k ≤ K, record the answer written with k loops (`greedy[k]`, a string, plus the truncation flag).
- [ ] Pass C, candidates. Record P_k(c) for c in `values ∪ numbers`.
- [ ] Pass D, states. Save the answer-position state for every k ≤ K to `states.npy` (bf16 bits). Save number representations for 0–999 (`The number is w.`, last token of w, loop R) to `numreps.npy`.
- [ ] Verify: `greedy[R]` for 16 items equals a plain sequential greedy decode at R loops.

### Task 4: Experiment 3 (steering)

**Files:** create `study/loop_steer.py MODEL`, writing `steer.jsonl.gz`.

- [ ] Eligible items: `greedy[R] == final`, a valid `replacement`, and a first token of a′ that differs from a's.
- [ ] Choose α on the dev split by the protocol rule and save it to `alpha.json` before any test-split run.
- [ ] Test split: for each k in the protocol grid and each direction (exit gradient, word, random), record the R-loop answer category (used, copied, unaffected, other). Also run all four α values.

### Task 5: Scoring, probes, figures and report

**Files:** create `study/score_loop_roles.py`, `study/plot_loop_roles.py` and `study/LOOP_ROLES_zh.md`.

- [ ] Experiment 1 tables: t_dec, the Learning from Recurrence and Olszowiec analogues, three-way changes by loop, fixes against breaks against state step, and the question-position baseline.
- [ ] Experiment 2: candidate-rank order with stratified permutation, plus per-loop ridge probes (5-fold, grouped by value, among same-kind candidates) for intermediates and finals.
- [ ] Experiment 3 table by k and direction. Experiment 4 by step group.
- [ ] Report in Chinese following AGENTS.md wording rules. Bootstrap 2,000 resamples over items.
