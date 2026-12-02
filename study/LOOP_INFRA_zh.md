# 浅轮预测和跨轮 KV 共享能省下多少推理成本？

[Seven-checkpoint cross-model figures and model coverage](results/infra_figures/README.md). The measurements below document the joint Ouro run, the FlashLoop implementation and the archived three-checkpoint pipeline.


在读完题目后，Ouro 的同一组层要运行四轮，才写出下一个 token（模型一次处理的文字片段，可短至一个数字或一个词的一部分）。如果第 2 轮已经能够预测第 4 轮将写什么，就可以提前开始处理下一个词。如果后文也能使用第 2 轮留下的键和值（KV），那么写过的每个位置只需保留一份缓存。这两个条件可以分别测，也可以在同一份完整解答里同时检验。

## 1　同一台 GPU 上写完同一道数学题

Ouro-1.4B 先读三道带解法的示例和一道 GSM8K 测试原题，再从头写自己的解法。每一步都取概率最高的词，输出总预算是 256 个 token，计数排除输入，包含实际生成的停止符或分隔符。遇到 EOS、对话终止符、空行或下一题开头即停止。按最后一个明确的终答数字评分，碰到上限时不采信可能被截断的末尾数字。每题的各个条件在同一张 NVIDIA L20X 上交替运行，BF16、批大小为 1，使用同样的权重、提示、读题过程和解码算子。预热后用 GPU 同步的墙钟时间，从读题到写完答案计时，含停止检测，不含载入权重、输入分词、写盘和评分。[固定提示、停止与评分](results/kv_rounds/protocol.json) · [本次协议](results/loop_infra/protocol.json)

| 条件 | 写过的位置给后文读什么 | 下一个词怎样确定 |
|---|---|---|
| 完整四轮 | 保留四轮各自的 KV | 每个位置串行算完四轮，取第 4 轮首选 |
| 只共享 KV | 题文保留四份，已生成位置只存第 2 轮 KV | 同上 |
| 共享 KV 加浅轮草拟 | 同上 | 第 2 轮提出一个词，第 4 轮核验。两者一致就沿用下一个位置的前两轮计算，若改选就丢弃草稿状态，从核验选中的词继续 |

两位置共用一次权重读取的机会来自计算顺序。在已写词完成第 2 轮后，它留给后文的 KV 已经就绪。于是可以把已写词的第 3、4 轮与草拟词的第 1、2 轮放进同一次权重投影。第 4 轮始终有权改选。本实验实现单词草拟的调度，借鉴 LoopSpec 的流水核验。后面的双深度草拟实验另外运行。逐词核验的目标采用本条件的历史 KV，和保存四份历史 KV 的模型可能得到不同答案。[联合解码实现](bench_joint_loop.py) · [LoopSpec 论文](https://arxiv.org/abs/2609.17184)

![两组 GSM8K 原题上解法准确率、每题用时、输入与生成缓存](results/loop_infra/joint_quality_cost.png)

先导集取前次逐轮 KV 研究的 128 题。完整缓存、只共享 KV、再加浅轮草拟各答对 **96/128**。三组平均每题分别用 **4.54、4.20、2.51 秒**。固定共享方法，只打开浅轮草拟，加速 **1.67×**。实际提出的 **12,155** 个候选有 **11,858** 个通过核验（97.6%），分母排除了读题时已经生成的首词。逐题比较最后两组，有 1 题改对、1 题改错，115/128 题的整个输出 token 序列一致。完整缓存与联合运行之间则有 6 题改对、6 题改错。按解码时间计算，三组每秒分别处理 22.1、22.8、38.5 个首词之后的输出 token。[逐条件配对统计](results/loop_infra/comparisons.csv)

**独立复核。** 在看到先导结果后，固定同一模型、算法、提示、评分和非劣界，从其余题中随机抽取 512 道，再运行完整缓存和联合方案。完整缓存答对 **412/512（80.5%）**，联合方案答对 **399/512（77.9%）**，32 题改对、45 题改错，正确率差 **−2.54 个百分点**（配对 95% 区间 **[−7.92, +2.88]**）。该区间跨过预设的 −2 个百分点界限，联合方案的非劣性未获确认。平均每题 **4.42 → 2.52 秒**，加速 **1.75× [1.71, 1.80]**。所有题总时间除以正确题数，从 **5.49 降到 3.23 GPU 秒/正确答案**，减少 **41.1%**。两组分别写出 50,445、49,596 个 token，含停止、不含输入。扣除读题时产生的首词，解码速度从 **22.32 增至 38.77 token/秒**。联合方案的 49,084 次草拟有 47,862 次被接受（97.5%）。两组均有 4 题达到输出上限，103/512 题的整个输出序列相同。[独立抽样规则](results/loop_infra/protocol.json) · [配对统计](results/loop_infra/comparisons.csv)

所有条件按相同输出上限预留 256 个生成位置。完整缓存为这些位置实配 **192 MiB**，共享后为 **48 MiB**。先导集题文平均另占 236 MiB，题文加生成区平均 **428 → 284 MiB**。图中分别标出两部分的大小。两份相同权重分别用于常驻的读题接口和投影打包后的解码接口，各条件均采用这一布局。此处测量 KV 张量容量，整机显存还包括权重、临时注意力缓冲区等。[PDF 图](results/loop_infra/joint_quality_cost.pdf) · [环境和校验和](results/loop_infra/environment.json)

**核验实现。** 在另取的 8 道题上，逐词输入标准解法的前 16 个位置，使各实现看见相同的文字。对完整缓存和共享缓存分别调用发布方的 Hugging Face 四轮前向作参照。两个串行实现各有 128/128 个位置的全词表 logits 与对应参照相同。共享并流水执行时，128/128 个位置的首选相同，全词表 logits 相对 L2 差的最大值为 1.05%。实际自由生成中，BF16 单行和双行运算即便核验同一规则，也可能选到不同的词；计数以实际输出为准。[参考实现核对](check_joint_loop.py) · [逐位置结果](results/loop_infra/reference.csv)

## 2　保留各轮 KV，只让浅轮草拟

![完整缓存下，双深度草拟在短答、GSM8K 与 MATH-500 上的实测加速和正确率差](results/loop_infra/loopspec_speed_quality.png)

LoopSpec 用同一个模型的浅轮预测后续文字，在深轮核验前面的候选时并行处理后续位置。我们用项目冻结的双深度实现和同一引擎的逐词基线对照。Ouro 的草拟深度为 1、2，目标深度为 4；Huginn 分别为 4、8、32。各轮保留独立 KV。这些计时来自本地引擎。论文作者另有官方 SGLang 实现。[LoopSpec 论文](https://arxiv.org/abs/2609.17184) · [作者实现](https://github.com/kaist-flexml-lab/loopspec) · [本地冻结实现](https://github.com/zhusq20/loop_suffix/tree/25652856f0bdd480585a5bfbed35123b49400bcc/results/loopfill-latency512-20261107/source)

新运行的短答实验让 Ouro-1.4B 读完三个数字答案示例后，直接填下一题的数字，最多 24 个输出 token，生成的停止符计入上限。先导 128 题均答对 27 题，纯解码加速 1.57×（含读题 1.46×）。固定提示、解码和判分后，在另外 384 题上串行与草拟分别答对 **75、74** 题，改对 1 题、改错 2 题，359 题逐词完全相同。解码平均每题 **0.331 → 0.214 秒（1.55×）**；加上读题后为 0.377 → 0.260 秒（1.45×），正确率差 −0.26 个百分点，配对 95% 区间 **[−2.10, +1.61]**。下表是重新逐题评分的既有长生成记录，每个模型保留全部 300 道 GSM8K 和全部 500 道 MATH-500，计时是原实测读题时间加解码时间。表中“改对/改错”均以串行为参照。[新短答确认集](results/loop_infra/confirm.csv) · [长生成逐题数据](results/loop_infra/archive.csv)

| 模型与题集 | 串行答对 | 草拟答对 | 改对/改错 | 解码秒/题（串行→草拟） | 解码加速 | γ | 核验位置采用第 1 或第 2 候选 | 准确率差 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ouro-1.4B，GSM8K | 80/300 | 84/300 | 17/13 | 34.98→11.91 | 2.94× | 3.25 | 95.7% | [-4.68, +7.30] |
| Ouro-1.4B，MATH-500 | 230/500 | 230/500 | 12/12 | 39.47→12.53 | 3.15× | 3.50 | 97.2% | [-3.30, +3.30] |
| Ouro-2.6B，GSM8K | 69/300 | 61/300 | 5/13 | 24.86→7.69 | 3.23× | 3.59 | 98.1% | [-7.30, +2.09] |
| Ouro-2.6B，MATH-500 | 26/500 | 25/500 | 0/1 | 77.28→24.95 | 3.10× | 3.45 | 97.3% | [-1.27, +0.87] |
| Huginn-3.5B，GSM8K | 98/300 | 95/300 | 5/8 | 14.87→4.29 | 3.47× | 4.88 | 94.0% | [-5.13, +3.18] |
| Huginn-3.5B，MATH-500 | 51/500 | 47/500 | 1/5 | 34.30→8.59 | 3.99× | 5.58 | 95.6% | [-2.53, +1.00] |

解码从 prefill 给出首个词后开始。γ 以全深度串行生成一个词的循环步数为单位，按全部题目的解码输出 token 数乘以完整轮数，再除以实测串行循环步数。每道题的首词都从分子去除。候选占比的分母为全部最终核验的位置。独立草拟的逐次命中数、两种引擎的选择口径和按题指标另见[逐模型草拟深度实验](CONVERGENCE_INFRA_zh.md)。

长生成记录采用发布方对话模板、原生结束符和 512 个生成 token 的上限。同题的两方法使用同型号 GPU，档案中可能是不同物理卡。GSM8K 只认显式答案标记后的数字或数值答案框。MATH-500 取可见解答的最后一个闭合答案框，精确字符串匹配或 Math-Verify 符号等价均可得分。若推理标签未闭合、没有所需答案格式，则记错。Ouro-1.4B 在 MATH-500 上分别有 **471/500、476/500** 题触及长度上限，Ouro-2.6B 有 **473/500、474/500** 题。绝对正确率因此对输出预算和格式很敏感。六个长生成对照中，只有 Ouro-2.6B 的 MATH-500 对照的区间下端高于 −2 个百分点。它的完整缓存串行基线也仅答对 26/500 题，在这个低基线上的非劣性对高准确率场景的说明有限。Ouro-1.4B 在 MATH-500 上两组答对数相同，逐词相同的仅 124/500 题。该题集测过纯浅轮草拟，图 1 的联合机制只在 GSM8K 上实测。[逐组上限命中与序列一致数](results/loop_infra/comparisons.csv) · [评分脚本](score_infra_archive.py) · [档案哈希](results/loop_infra/archive.json)

## 3　FlashLoop 压缩缓存后，延迟和准确率怎样变化？

![FlashLoop 官方默认配置与四轮全注意力在不同输入长度的实占 KV、固定输出的请求时间和 ARC 准确率](results/loop_infra/flashloop_memory_latency.png)

在同一张 L20X 上比较 Ouro-1.4B 的官方 FlashLoop 默认引擎与四轮 Hugging Face SDPA。FlashLoop 在读题的第 3、4 轮分别更新 25%、10% 的位置，生成时后轮选择 10% 的键，并对跨轮 KV 使用 4 位压缩，保留最近 64 个位置的高精度尾部。这里比较发布的整套配置，其精度变化可能来自多项优化。前两幅图把真实 ARC 文本拼成指定长度，各生成 16 个 token（不计输入，遇到 EOS 也继续至固定长度），每个长度用 4 个配对请求实测，阴影为最小至最大值。右图另取 512 道四选一 ARC-Challenge 测试原题和 4 道互斥示例，模型读到作答提示，从带前导空格的 A、B、C、D 中取概率最高的一项。[FlashLoop 论文](https://arxiv.org/abs/2609.29812) · [发布实现](https://github.com/Superone77/FlashLoop) · [本地测量脚本](bench_flashloop.py)

| 输入 token 数 | 四轮完整 KV → FlashLoop 实占 KV（MiB） | KV 缩小倍数 | 固定输出的秒/请求，完整 → FlashLoop |
|---:|---:|---:|---:|
| 256 | 203.25 → 84.59 | 2.40× | 0.748 → 1.171 |
| 1,024 | 779.25 → 179.85 | 4.33× | 0.756 → 1.288 |
| 4,096 | 3,083.25 → 561.25 | 5.49× | 0.873 → 1.358 |

在最长输入下，读取最后一次前向后的缓存，KV 实占降至约 18%。请求期间高于已载入模型的 PyTorch 分配显存峰值从 **3,318 → 2,363 MiB**。三个长度均观察到延迟增加。ARC 正确率从 **442/512（86.3%）降到 413/512（80.7%）**，11 题改对、40 题改错，差值 **−5.66 个百分点，95% 区间 [−9.92, −1.30]**。把题文也纳入稀疏更新后，在这组请求上测到了容量、时间和答题质量之间的取舍。[逐请求占用与计时](results/loop_infra/profile.csv) · [PDF 图](results/loop_infra/flashloop_memory_latency.pdf)

## 统计与复现

每个对照先核对题号和提示哈希。准确率差用“改对比例减去改错比例”；分别对两种比例取双侧 97.5% Clopper–Pearson 区间，再用其同时覆盖界构造保守的配对 95% 区间。预设实际非劣界为 −2 个百分点，只有区间下端超过此界时才判为在该题集和评分法下非劣。加速是基线总用时除以比较条件总用时，时间区间按题成对有放回重抽 5,000 次。每个正确答案的 GPU 秒数用所有题总时间除以答对题数，保留错题消耗的计算。各题集分别统计。[协议](results/loop_infra/protocol.json) · [汇总与作图脚本](plot_infra_cost.py) · [统计表](results/loop_infra/comparisons.csv)

在仓库根目录运行。模型为 ByteDance/Ouro-1.4B 的固定 revision。FlashLoop 源码与 CUDA 扩展、LoopSpec 对照使用的冻结 worker 路径见下。运行环境为 Python 3.10、PyTorch 2.6.0+cu126、Transformers 4.56.2。重评数学答案另用 Math-Verify 0.9.0 和 ANTLR 4.13.2。以下例子依次处理各分片。实测每张卡独占一份分片，题内的所有方法始终在同一张卡。直接重绘图只需随文 CSV、pandas、SciPy 和 Matplotlib。[权重](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) · [环境和数据校验和](results/loop_infra/environment.json)

```bash
# 先令 MODEL 指向上述权重，FLASH 指向上述 FlashLoop commit 的源码，
# ARCHIVE 指向 loop_suffix 固定 commit 下的 results/loopfill-latency512-20261107。
export PYTHONPATH="$FLASH:$ARCHIVE/source/scripts:$ARCHIVE/source/src:$PYTHONPATH"
python -m flashloop.build_kernels
OUT=study/results/loop_infra
for i in {0..6}; do
  python study/bench_joint_loop.py --model "$MODEL" --shards 7 --shard "$i" --out "$OUT/joint$i.csv"
done
for i in {0..7}; do
  python study/bench_joint_loop.py --model "$MODEL" --count 512 --confirm --shards 8 --shard "$i" --out "$OUT/holdout$i.csv"
done
python study/check_joint_loop.py --model "$MODEL" --out "$OUT/reference.csv"
for i in {0..3}; do
  python study/bench_flashloop.py --model "$MODEL" --count 512 --shards 4 --shard "$i" --out "$OUT/arc$i.csv"
  python study/bench_loopspec.py --model "$MODEL" --shards 4 --shard "$i" --out "$OUT/short$i.csv"
done
python study/bench_flashloop.py --model "$MODEL" --profile --count 512 --out "$OUT/profile.csv"
python study/bench_loopspec.py --model "$MODEL" --offset 128 --count 384 --out "$OUT/confirm.csv"
python study/score_infra_archive.py "$ARCHIVE" "$OUT/archive.csv"
python study/plot_infra_cost.py
```
