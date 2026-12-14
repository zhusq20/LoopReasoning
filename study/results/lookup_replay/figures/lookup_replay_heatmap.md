# Inkling-V accuracy by chain length and loop count

Direct-answer accuracy of Inkling-V on the 50-row reconstruction. Each column uses the same 500 questions at all eight pass counts. The final column extends the study to 12 hops. No 11-hop questions were tested. Five choices give a 20% guessing rate.

## Conditions

The model reads all tables, the query and the choices. We prefill the assistant text header and greedily decode the answer. Scoring requires a single matching letter after trimming whitespace. Each row shows one tested pass count, with equal spacing between tested counts. The 12-hop extension adds City and River to the ten original domains. See [comparison.csv](../comparison.csv) for the exact values in column `new`.

## Interpretation

Three-hop accuracy peaks at four passes. Six-hop accuracy rises from 19.8% at five passes to 22.6% at ten passes. Both are close to chance. At twelve hops, accuracy stays below 50% at every tested depth.
