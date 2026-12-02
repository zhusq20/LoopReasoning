# Why did two GSM8K conditions score zero?

Each checkpoint read the same three worked examples and one of the same 128 held-out problems. A token is a piece of text processed in one step. Every step chose the highest-probability token. Ouro used four loops per position and Parcae used eight. We decoded all 512 archived responses for these two checkpoints, replayed the stopping rule on every output prefix, and checked the extracted answer against the number following the gold GSM8K delimiter. [All questions, decoded responses, stop markers and grades](decoded.jsonl) · [Output counts](outputs.csv) · [Sampling manifest](../gsm128/protocol.json)

## Ouro 1.4B loses the ability to sustain a solution when the prompt cache is replaced

| Keys and values retained for the prompt | Keys and values retained for generated history | Correct final answers | Extractable answers | Fixed / harmed vs ordinary KV |
|---|---|---:|---:|---:|
| Per loop | Per loop | 96/128 (75.0%) | 126 | 0 / 0 |
| Per loop | Terminal loop | 95/128 (74.2%) | 126 | 8 / 9 |
| Terminal loop | Per loop | 6/128 (4.7%) | 16 | 0 / 90 |
| Terminal loop | Terminal loop | 0/128 (0.0%) | 0 | 0 / 96 |

The two mixed conditions were generated afresh on all 128 questions. Each condition uses the same ordinary full-depth prefill, which also produces the first output token. The prompt intervention replaces each recurrent layer's historical keys and values for the demonstrations and the question with that layer's fourth-loop entries. The generated-history intervention does this only for completed output positions. At the position currently being evaluated, each loop computes and attends to its own current key and value. The mixed conditions perform explicit copies between independent per-loop banks. A fixed or harmed question switches numerical correctness relative to per-loop KV throughout. [Paired control counts](controls.csv) · [Cache implementation and controls](../../../check_terminal_kv_zeros.py)

Changing the prompt cache alone reduced accuracy to 6/128 (4.7%). With the prompt left intact and only generated history shared, accuracy was 95/128 (74.2%). The dominant loss comes from replacing the cached representations of the text the model has just read. The intervention treats the demonstrations and the question together, so it does not localize the loss to a particular sentence, layer or attention head.

For question 224, the gold price is $180 ($30 per hour for three hours plus $18 per hour for five). Ordinary Ouro wrote “he pays 3 * $30 = $90” and ultimately “The answer is $180.” With terminal KV throughout, it began “Carlos paid  $30 an hour for” and then repeated “a” and “A” up to the 256-token cap. On this same problem the generated-history-only condition still answered $180, while the prompt-only condition reached the cap with no extractable answer. On question 58 the ordinary answer was $57.00. The shared-cache run produced only ` The final:\n\n` before the blank-line stop. Allowing it to continue produced more copies of “The final:” and blank lines through token 512.

With terminal KV throughout, 102 responses reached the cap, 23 stopped at a blank line, and three started the next question. A four-token sequence already seen earlier in the same response accounted for at least half the overlapping four-token windows on 109/128 responses, versus 0/128 with per-loop KV. Both layouts always produced the same first token. Their first different token was the fourth at the median, and 119/128 pairs diverged by token eight (numbering starts at one).

**Storage check.** Ouro has 24 physical recurrent layers. The compact code aliases the four loop banks *within each layer*. We independently kept all 96 layer/loop banks physically distinct and copied only completed terminal entries. We checked every initialized prompt bank after replacement and compared the entire BF16 vocabulary logit vector at every position through the original stopping point on the first eight manifest questions. All 1,797 vectors were bitwise equal under copying and aliasing. Both produced the archived token sequences. This checks the implementation on these eight rollouts. The 128-question intervention above tests which cache region changes accuracy. [Production layout](../../../bench_terminal_kv.py) · [Per-step equality check](../../../check_terminal_kv_zeros.py)

## Parcae 770M is already at the score floor with independent per-loop caches

With per-loop KV, 71/128 responses gave an extractable number. All 71 numbers were wrong. The other 57 comprised 20 responses that started the next question without an explicit numeric answer and 37 that reached the cap. In total 91 responses stopped at `\nQ:`; zero stopped on a blank line or an EOS token. In question 224 Parcae wrote “So Carlos will pay $30 + $18 = $36. The answer is $36.” On question 356 it wrote “Dean has $28 - $10 = $20. The answer is $20.” The gold answer there is $21. Both wrong numbers were extracted as written.

We passed the same archived prefixes to the publisher's full forward pass **with no KV cache**, using the same weights, eight loops, BOS and position-specific initial state. On the 128 ordinary trajectories it selected the archived next token at 14,428/14,483 positions (99.62%), including the first prediction on all 128 questions. BF16 full-prefix and single-position execution have different matrix shapes. We also let the publisher's forward generate its own answers from scratch on the first 16 questions, recomputing the entire prefix each step. It scored 0/16 (0.0%); 8/16 whole output sequences exactly matched the cached run. A previous paged-cache experiment on a disjoint 128-question sample with the same three demonstrations and eight loops recorded 1/128 correct with per-loop KV. Parcae 770M is a base checkpoint. These results describe this greedy three-shot setting. [Publisher's model implementation](https://github.com/sandyresearch/parcae/blob/4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062/parcae_lm/models/parcae/parcae.py) · [Checkpoint description](https://github.com/sandyresearch/parcae/blob/4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062/README.md#pretrained-models) · [Disjoint sample, per-question scores](../../kv_rounds/parcae-770m/item_scores.csv)

With terminal KV throughout, Parcae also scored zero, but all 128 shared-cache outputs reached the cap without an extractable answer. With both math scores at zero, the math scores alone cannot show whether sharing preserves Parcae's predictions.

## Could the delimiter or the grader conceal a correct answer?

The registered rule accepts the last explicit numeral after “the answer is”, “the final answer is” or `####`, allowing the supported currency signs. The extractor receives only generated text. A number from the prompt enters the extractor only if the model writes it again. We confirmed the first stop on every stored trajectory, verified the same score after removing the stop marker, and found no candidate suppressed by the truncated-number-at-cap guard in any of the four conditions. EOS was ID 0 for Ouro and ID 1 for Parcae. No archived run in these four conditions stopped on EOS. Ouro’s separate chat marker `<|im_end|>` appeared once in the original shared-cache outputs (question 1067). Stopping at that marker would still leave no answer on that question.

We also compared the **last numeral anywhere** with the gold answer. This yielded one apparent match for shared-cache Ouro and two for ordinary Parcae. In Ouro question 555, “$2 per hour” repeats the hourly wage given in the question. The requested answer is the number of weeks needed to save $80. In Parcae questions 435 and 1106, the model reproduced a question containing the number 5 and never supplied its own final answer. A numeric mention is insufficient evidence for a correct solution. For Ouro question 604 the alternate wording “The answer: $16.” does evade the strict marker, but the gold answer is $12.

Finally we let the model continue across blank lines and raised the cap from 256 to 512 output tokens, retaining EOS and next-question stops to avoid grading a different problem. All 128 shared-cache Ouro runs reproduced every stored token up to the original stop. Their extended accuracy was 0/128 (0.0%), with 2 extractable answers. Those two runs produced 10 instead of 5 (question 733) and 100 instead of 4,000 (question 750). For ordinary Parcae the 91 next-question stops still apply under this rule. We extended all 37 capped responses and verified their original prefixes. Across all 128 questions accuracy under the relaxed rule was 0/128 (0.0%); 0/37 of the continued responses were correct. The 256-token results above remain the registered benchmark. [Stop and extraction code](../../../kv_rounds.py) · [Control outcomes](controls.csv)

## Reproduction

Run the original benchmarking environment from the repository root. The audit checks the ordered IDs against the 128-question manifest and verifies prompt token hashes for every GPU replay. For parallel execution each command accepts a shard count and index, except the final output summarizer. The two Ouro stop-audit jobs cover complementary request IDs and use identical decoding and scoring.

~~~bash
python study/check_terminal_kv_zeros.py ouro-1.4b "$OURO_WEIGHTS" factorial
python study/check_terminal_kv_zeros.py ouro-1.4b "$OURO_WEIGHTS" mirror
python study/check_terminal_kv_zeros.py ouro-1.4b "$OURO_WEIGHTS" relax
python study/check_terminal_kv_zeros.py ouro-1.4b "$OURO_WEIGHTS" relax_cap_tail
python study/check_terminal_kv_zeros.py parcae-770m "$PARCAE_WEIGHTS" official
python study/check_terminal_kv_zeros.py parcae-770m "$PARCAE_WEIGHTS" official_free
python study/check_terminal_kv_zeros.py parcae-770m "$PARCAE_WEIGHTS" relax
python study/audit_terminal_kv_outputs.py "$OURO_WEIGHTS" "$PARCAE_WEIGHTS" --controls
~~~
