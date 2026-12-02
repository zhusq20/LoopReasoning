# 题文和生成历史都共享末轮 KV

先按每轮独立 KV 的正常方式并行读完整段输入，完整与共享两组都算满各自参考轮数，首个预测相同。从此时起，一组为每个循环层保留每一轮访问写下的独立历史记录，另一组让各轮只读取上文的末轮 KV。每个正在处理的位置在第 r 轮仍使用它自己本轮的 K 和 V，最后只留下末轮，循环以外的层始终保留自己的 KV。Inkling 的短卷积历史保持逐轮独立。物理实现让各轮别名到同一份已分配的注意力 KV 存储；另用每轮独立存储、显式复制末轮的实现核对连续四步的完整词表 logits。容量只计常驻 attention KV，按底层存储去重，同题两组预留相同的最大长度。权重、激活、短卷积和临时空间另计。

最初的 GSM8K 计时使用草拟深度实验中同样的 16 道留出题和三个示例，让模型自己写到停止或达到 256 个输出 token。逐题计读题、缓存布局准备和纯 decode 三段时间。解码时间包括选词和停止检查，实际 tokens/s 从分子扣掉在 prefill 中得到的第一个词。不同自由解答的长度可以不同，因此同时报告答对数、纯 decode 秒/题和实际 tokens/s。两种缓存布局按题号交替先后。WikiText-103 使用测试集的四段真实文本，从相同非空记录的起点按各模型的分词器切出 1,024 个输入 token 和 512 个续文目标。将已知参考文字逐个送回，固定工作量为 511 个输入，比较第 2 到 512 个目标的负对数概率，忽略预测的结束符。运行采用 BF16、批大小一，复用各权重的原生参考轮数。计时在模型得到最后一个位置的 logits 后同步结束，概率评分在计时外。四段测量用于比较同一份权重的两种缓存，分词器不同的模型间不直接比较 PPL 绝对值。

参考论文的 §3.2、附录 D.2–D.4 说明了每个位置的末轮 KV、相同 prefill 后比较两种缓存，以及逐步追加参考续文的 PPL。其完整 WikiText 对照为 38 个长窗口；CacheEval 来自 MixVal。我们在 WikiText-103 上采用其中 1,024+512 的续文协议，测试全部七份权重。该文表 5 的六次 8K、批大小 8 计时用于蒸馏学生的 prefill。[原文](https://arxiv.org/pdf/2610.06833) · [数据版本和取样位置](protocol.json) · [权重与硬件](../convergence_infra/environment.json)

从仓库根目录重跑，依赖与独立单候选实验相同。WikiText 用协议中的固定数据文件并核对 SHA-256。GPU 分片可用 `--shards` 和 `--shard`，每道题的两种布局在同卡配对。程序接受 `--out` 以把新观测写入独立目录。

```bash
python study/bench_terminal_kv.py "$MODEL" "$WEIGHTS" gsm
python study/bench_terminal_kv.py "$MODEL" "$WEIGHTS" wiki --wiki "$WIKITEXT103_TEST"
python study/score_terminal_kv.py
python study/bench_terminal_kv.py "$MODEL" "$WEIGHTS" gsm --expand-gsm --out study/results/terminal_kv/gsm128
python study/bench_partitioned_kv.py "$MODEL" "$WEIGHTS"
python study/check_partitioned_kv.py "$MODEL" "$WEIGHTS"
python study/check_partitioned_kv.py "$MODEL" "$WEIGHTS" --allocator
python study/prepare_infra_figures.py
```

`summary.csv` 同时列出生成质量、PPL、解码速度、实占 KV。旧实验的 32 道固定前缀对照另见 `previous_timing.csv`，它保留各轮的题文 KV，只在生成历史共享中间轮。该文件可从已有逐题记录直接复算。

在最初 16 题的 GSM8K 完整解答上，先导数据表中的吞吐比为末轮的实际 decode token/s 除以完整缓存的实际 decode token/s，误差线按题成对重抽 5,000 次。WikiText 的 PPL 比按段成对重抽；四段只能提供描述性区间。[收敛强度与实际部署读数](correlations.csv)

当前正文图在同一批 128 道 GSM8K 上比较独立缓存、仅共享生成历史、仅共享题文、两者都共享的准确率和注意力 KV 显存。原两布局的 WikiText-103 对照仍可查到同一前缀下的首选 token 一致率。WikiText 的基线自比一致率为 100%；模型首选与原文下一片段相同的比例是另一个指标。[128 题取样协议](gsm128/protocol.json) · [四种布局的准确率、显存与配对区间](../infra_figures/kv_partitions.csv) · [WikiText 对照](../infra_figures/kv.csv)

新补测的四份权重在 1,024 个 token 后逐个追加四个位置，将共享物理存储与独立复制末轮 KV 的实现逐位置核对，最大 logit 差均为零。Inkling 与 Dory 的局部注意力在超过窗口后只读取可见历史，KV 字节数统计同等最大长度下实际预留的注意力张量。[英文图注、数据与 LaTeX 源码](../infra_figures/README.md)

在同样的 128 题上追查两个零分时，Ouro-1.4B 只共享题文 KV 答对 6 题，只共享已经生成的位置答对 95 题，两个区域全部共享答对 0 题。Parcae 在逐轮独立 KV 时提取到 71 个错误数字，另有 57 题没有可提取终答。[逐题原文、缓存、停止与提取核查](zero_audit/README.md)
