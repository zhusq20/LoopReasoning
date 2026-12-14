# Extra passes and lookup accuracy

Change in direct-answer accuracy from five to ten loop passes for Inkling-V. Whiskers show pointwise 95% paired bootstrap intervals for reconstructed questions. The published chart provides no paired intervals for the change.

## Conditions

Each point is ten-pass accuracy minus five-pass accuracy. The 25-row variant uses the first 100 questions per hop of the 50-row reconstruction, preserving all options and their paths. Questions in the [TML chart](https://thinkingmachines.ai/news/inkling-2-mini/#mini-multi-hop-lookup) are separate. The two reconstructions overlap. Local intervals use 20,000 resamples within hop. Positions at each hop are offset for readability. Data are in [gains.csv](../gains.csv) and [comparison.csv](../comparison.csv).

## Interpretation

At six hops, TML reports a change of +11.3 percentage points. The 50-row and 25-row estimates are +2.8 and +5.0 points, respectively. The table widths are reconstruction choices. The published 50-entry figure describes the approximate size of each vocabulary pool.
