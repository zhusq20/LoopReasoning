# Cross-checkpoint observations of convergence, KV sharing and self-speculation

[中文报告](../../CONVERGENCE_INFRA_zh.md) · [实验条件](protocol.json) · [权重与运行环境](environment.json)

七份权重使用同一份 [GSM8K 测试数据](../../data/gsm8k_test.jsonl) 和同样的[三个示例](../kv_rounds/protocol.json)。每份权重的 `MODEL.jsonl` 保存 32 次成对运行的全部输出 token 编号、题号、读题用时、生成用时、实际核验计数和逐位置共享对照。`matched_MODEL.jsonl` 保存固定两轮的 16 题，Dory 本身是两轮，复用其前 16 行。`solutions_MODEL_SHARD.jsonl` 保存另外 16 道完整解答的有界生成、评分和实际用时。`compact_MODEL.jsonl` 保存两种实际缓存布局的字节数和耗时。`geometry_MODEL.csv` 每份有 32 × 23 个生成位置。`huginn_answers0.jsonl` 和 `huginn_answers1.jsonl` 合起来是先前 128 道题上新补跑的 Huginn 各策略解答。

## 重算统计和图

在仓库根目录使用带 pandas、SciPy 和 Matplotlib 的 Python，运行以下命令即可从保存的逐题观测重建汇总表和 PNG/PDF。被试模型的中间量是实验数据，图中不使用理论接受率估算实测速度。

```bash
python study/score_convergence_infra.py
```

## 重新运行 GPU 实验

使用 Python 3.11、PyTorch 2.8.0+cu126、Transformers 5.24.1、accelerate、tokenizers、numpy 和 pyarrow。将固定版本的 vllm-rlt 源码根目录和 Parcae 源码根目录加入 PYTHONPATH。模型目录需要权重、配置和分词器。Parcae 使用单独发布的 tokenizer，固定版本见环境清单。Ouro、Huginn、Dory 使用 RLT 的原生层，Parcae 使用本仓库的发布权重适配器；共同实验使用 PyTorch SDPA。Inkling 使用 Transformers 的官方 BF16 专家权重解量化、eager attention、grouped_mm 和 PyTorch 短卷积。每个实验进程独占一张卡。[RLT 固定源码](https://github.com/InferMatrixLab/vllm-rlt/tree/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3) · [Parcae 固定源码](https://github.com/sandyresearch/parcae/tree/4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062)

从仓库根目录执行，MODEL 的取值见 protocol.json 的 target_depth，WEIGHTS 指向本机对应权重。OUT 指向独立的输出目录以重跑原始测量。生成汇总时将同名结果放在本目录。支持分片的程序在分片内交替运行两组，已完成的题可按题号续跑。可变 Inkling 的完整解答测量使用两个分片，其余模型使用一个。

```bash
export PYTHONPATH="$RLT:$PARCAE_SRC:$PYTHONPATH"
export OMP_NUM_THREADS=1
mkdir -p "$OUT"
python study/bench_convergence_infra.py "$MODEL" "$WEIGHTS" "$OUT/$MODEL.jsonl"
python study/bench_convergence_infra.py "$MODEL" "$WEIGHTS" "$OUT/matched_$MODEL.jsonl" --count 16 --matched-depth
python study/measure_convergence_infra_geometry.py "$MODEL" "$WEIGHTS" "$OUT/$MODEL.jsonl" "$OUT/geometry_$MODEL.csv"
python study/check_convergence_rollback.py "$MODEL" "$WEIGHTS" "$OUT/rollback_$MODEL.csv"
python study/bench_convergence_kv.py "$MODEL" "$WEIGHTS" "$OUT/$MODEL.jsonl" "$OUT/compact_$MODEL.jsonl"
python study/bench_convergence_solutions.py "$MODEL" "$WEIGHTS" "$OUT/solutions_${MODEL}_${SHARD}.jsonl" --shards "$SHARDS" --shard "$SHARD"
```

128 题的 Huginn 对照使用共享来源 1、16、32 和完整缓存，复用既有实验的分页 Triton 注意力与 CUDA Graph。运行两个分片，令 SHARD 分别为 0、1。该生成器在同一批中同时运行共享干预，保存每轮独立 KV 并逐位置复制共享来源，因此这两份输出只用于整题质量比较，容量和时延另用上面的紧凑实现实测。

```bash
python study/huginn_infra_answers.py "$WEIGHTS" "$OUT/huginn_answers$SHARD.jsonl" --batch 4 --shards 2 --shard "$SHARD"
```
