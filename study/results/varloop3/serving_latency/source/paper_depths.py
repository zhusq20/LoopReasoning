"""Inference endpoints for the manuscript. Sweep limits are separate."""

BASE = "inkling-2-mini-base"
VAR = "tml-d24-varloop-research"
DEFAULTS = {
    "ouro-1.4b": 4,
    "ouro-2.6b": 4,
    "huginn-0125": 32,
    "parcae-770m": 8,
    "dory1.0-4b-bf16": 2,
    "inkling-2-mini": 3,
    VAR: 3,
    BASE: 3,
}
VAR_LOOPS = DEFAULTS[VAR]
