# Large-offset indexing correction for fixed-loop Inkling

The initial joint-method capacity probe failed during Triton compilation when its packed K/V bank offset reached 2,231,894,016 elements, beyond the signed 32-bit range. No formal timing point for this checkpoint had been collected. The failed preflight is preserved under the parent experiment's `preflight_archives/` directory.

The amended snapshot differs from the original runtime only in `continuous_kv_decode.py`: when the bank offset exceeds 2^31-1 elements, the row and bank indices use 64-bit arithmetic. Smaller offsets keep the original specialization. The workload, model, four methods, memory allowance, concurrency search, timing and statistical definitions are unchanged. Other checkpoints retain the original snapshot.

`protocol.json` binds the amended source and validation script hashes to the original protocol hash. The parent `protocol_amendments.json` maps this checkpoint to that protocol. All four methods use one GPU and this snapshot.

Validation compares generated PTX instructions for four ordinary-size specializations (two sizes, cache publication enabled and disabled), reproduces the original large-offset compilation failure, and checks the corrected large-offset compilation. Source-location and DWARF debug records are excluded from the instruction comparison. Before formal measurement, a dedicated GPU test checks both output banks, prompt alignment, generated history, repeated heads and cache publication using an actual allocation extending beyond 4 GiB.

Both offline and GPU validation passed before the formal sweep. Both cache-publication cases matched their reference tensors, with no foreign GPU process observed. The validation and formal measurements use the same GPU UUID, which is checked again by the final report audit.

All 63 formal points for this checkpoint completed and passed the final audit. All four methods used this amended snapshot on the validated GPU; no formal point from the failed original preflight enters the reported curves.

[Offline checks](offline_validation.json) · [GPU checks](gpu_validation.json) · [Recovery status](recovery_status.json) · [Frozen validation source](checks/check_inkling_pack_offsets.py)
