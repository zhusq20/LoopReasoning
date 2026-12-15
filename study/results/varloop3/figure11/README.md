# Figure 11 · Inkling-V at three loops

The [three-loop run](../figure11_status.json) is complete. The [audit](audit.json) verified all 63 latency points and 12 budget conditions against the recorded loop counts, GPU ownership and question order. The original five-loop benchmark is excluded.

| Panel | Data file | Quantity |
| --- | --- | --- |
| a | [a.csv](a.csv) | Expected acceptance of a loop-1 draft, computed as 100 times the overlap of the loop-1 and loop-3 next-token distributions. |
| b | [b.csv](b.csv) | Percentage change in median time per output token at matched concurrency, 100 × (speculative / full − 1). Negative values mean lower latency. |
| c | [c.csv](c.csv) | Accuracy difference in percentage points on 128 questions relative to separate caches for all loops, coded as source 0. |
| d | [df_tokens_per_second.csv](df_tokens_per_second.csv) | Percentage change in throughput with loop-3 cache sharing relative to full caching at the same memory budget. |
| e | [e_accuracy_delta_pp.csv](e_accuracy_delta_pp.csv) | Mean, minimum and maximum accuracy differences in percentage points relative to full caching, across three memory budgets. Each method uses the same 512 held-out questions. |
| f | [df_tokens_per_second.csv](df_tokens_per_second.csv) | Percentage throughput change with both methods relative to the faster single method at each budget. |

Panel a compares distributions at a fixed prefix. In panels b and d–f, the serving engine drafts at loop 2 and verifies at loop 3. A token is a text unit processed by the model, sometimes a digit or part of a word. Output counts include emitted stop tokens and exclude prompt tokens and rejected proposals.

## Results

Among 14 [matched concurrency levels](../serving_latency/paired.csv), speculative decoding reduced median time per output token at all measured levels from 1 through 48 and increased it at all measured levels from 64 through 416. At concurrency 1, the median fell from 26.87 to 23.22 ms. Each point used the same 128 requests under a 120 GiB budget.

At 56, 59 and 67 GiB, sharing the third loop's cache alone delivered the highest throughput, with gains of 8.97%, 10.13% and 2.32% over full caching. Combining both methods reduced throughput by 5.91%, 5.57% and 5.36% relative to sharing alone. The [512-question evaluation](../serving_budget/summary.csv) yielded 10, 6 and 0 additional correct answers with sharing. Panel c uses a separate 128-question evaluation where sharing loop 3 instead cost four correct answers. Each method in panels d–f used its own calibrated concurrency and one confirmation run per budget.

The [independent decoder check](../serving_budget/tml-d24-varloop-research/verifier_check.json) matched 90 of 90 positions for speculative decoding alone and 89 of 90 with sharing. The verifier had a tie at the differing position. All answers were scored as emitted.
