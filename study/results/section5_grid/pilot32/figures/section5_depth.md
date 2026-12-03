# Write direction and causal effects along executed depth

Residual write direction and effects of skipping one layer execution on reference-text predictions. The middle row skips only predictor positions in the prefix. The bottom row skips only predictor positions in the suffix. Both rows score the same suffix. Relative depth includes layers before and after the recurrent block. The timing pilot contains the same 32 texts for every checkpoint.

Each dataset uses its frozen text boundary. Positions that predict the first suffix token belong to the suffix. Loss increases are measured in nats per clean unit. The upper row averages over all predictor positions.
