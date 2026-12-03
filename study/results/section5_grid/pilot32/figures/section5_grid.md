# Layer and loop contributions across checkpoints

Layer and loop contributions to attention concentration, relative residual update, and the increase in reference-text loss after skipping a single layer execution. Heatmaps share a color scale within each measurement. Bars show fractions of the variation across the grid of mean cell values. Plain models are split into four consecutive segments. The timing pilot contains the same 32 texts for every checkpoint.

Each text is weighted equally within the relevant measurement. Entropy excludes rows with one possible key. Update values are on the natural-log scale. Skips are measured in nats per clean scored unit. The heatmaps include only recurring layers or plain-model segments.
