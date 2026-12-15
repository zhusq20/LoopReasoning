# Inkling 2 Mini Base 实验进度

2026-12-15 20:06:17 CST 更新。图 10 的计算成本只用 FLOPs。图 11 的测点数会随显存上限校准而调整，完成状态包含评分。逐层实验须先收齐前向与跳过记录，再做对照。

| 图表 | 项目 | 进度 | 状态 |
|---|---|---:|---|
| 7、15 | [逐层前向](grid/status.json) | 20,965 / 20,965 | 完成 |
| 7、15 | [逐层跳过](grid/status.json) | 6,144 / 6,144 | 完成 |
| 7、15 | [逐层统计与普通模型对照](grid) | 1 / 1 | 完成 |
| 2e、6a–b | [自然事实链和配对对照](paired_multihop) | 33,344 / 33,344 | 完成 |
| 4、5 | [128 轮轨迹](distance128.csv) | 16 / 16 | 完成 |
| 4、5 | [自然生成与重放](profile_check.csv) | 48 / 48 | 完成 |
| 8 | [续训检查点](phase/checkpoints.csv) | 14 / 14 | 完成 |
| 8 | [逐轮损失](phase/losses.csv) | 16 / 16 | 完成 |
| 8 | [64 轮状态和门值](phase/summary.csv) | 512 / 512 | 完成 |
| 2a、表 3 | [查表探针](probes.csv) | 3,000 / 3,000 | 完成 |
| 2c | [一至十跳查表](lookup) | 5,000 / 5,000 | 完成 |
| 2c | [十二跳扩展](lookup) | 500 / 500 | 完成 |
| 2b | [原审稿完整数值候选](../review2/inkling_base/candidate_summary.csv) | 714 / 714 | 完成 |
| 2d、表 2 | [按 12 个深度写出数值](math_depth.csv) | 12 / 12 | 完成 |
| 2d、表 2 | [与审稿读出方式对齐](matched_math) | 12 / 12 | 完成 |
| 3a | [主体替换条件](subject) | 9 / 9 | 完成 |
| 3b | [桥接向量和文字对照](transfer.csv) | 12 / 12 | 完成 |
| 6c–d | [输出层前后状态和分布](coda_correlations.csv) | 18 / 18 | 完成 |
| 10 | [草稿和等长句点](budget) | 3,840 / 3,840 | 完成 |
| 11a | [给定答案与解析的位置](positions.csv) | 264 / 264 | 完成 |
| 11c | [缓存共享](../kv_rounds/inkling-2-mini-base/summary.json) | 512 / 512 | 完成 |
| 11d–f | [独占 GPU 吞吐和质量](serving_budget) | 12 / 12 | 完成 |
| 11b | [不同并发数下每个输出 token 的耗时](serving_latency) | 63 / 63 | 完成 |
