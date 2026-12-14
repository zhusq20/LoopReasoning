# Intermediate entities across layers and loop passes

Linear readout accuracy for each hop of a three-hop lookup in Inkling-V. The model reads the tables, query and five choices before predicting a letter. Each cell uses a separate five-way ridge classifier at the final prompt position on 1,000 held-out questions. Chance accuracy is 20%.

## Conditions

Every panel uses the same 500 held-out tables and two queries per table. Hop labels refer to the entity reached after each lookup. Layer numbers restart at one for each pass. The input to the classifier is the current shared layer output. The underlying model receives no classifier predictions. All panels share the color scale. Exact results are in [grid.csv](../grid.csv).

## Interpretation

On pass three the second-hop classifier reaches 55.1% at layer ten and the third-hop classifier reaches 61.0% at layer twelve. The first above-chance signals follow a different order under a simultaneous lower confidence band. The maps alone do not establish a causal order. See the [intervention results](../effects.csv).
