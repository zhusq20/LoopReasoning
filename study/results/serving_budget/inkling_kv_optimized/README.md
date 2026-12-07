# Superseded fixed-scratch trial

This directory preserves the first implementation trial, which removed visit concatenation but kept a permanently live compact KV buffer. It passed exact-output checks, but large-batch profiling did not reduce peak allocation. Its concurrency searches were stopped before final confirmation. Do not use these partial runs as the final optimized benchmark.

The final implementation directly packs the query-head layout and lets CUDA Graph storage be reused by later workspaces. See [the final experiment](../inkling_kv_optimized_v2/experiment.json).
