# 逐模型选择草拟深度

[中文实验结果](../../CONVERGENCE_INFRA_zh.md) · [冻结的题号、候选和选择规则](protocol.json) · [权重和单候选环境](../convergence_infra/environment.json) · [本地流水线的版本和环境](../loop_infra/environment.json)

所有运行使用 GSM8K 测试集的原题，读完三个相同的解法示例和一道新题后逐词预测。题文和已生成文字都保留独立的各轮 KV。以种子 421307 从此前 128、32、16 题以外抽取 49 题，依次用 16 题校准、32 题测试、一题预热。完整解答复核使用 32 道测试题中的前 16 题。每份权重和每个引擎只用校准集选择草拟深度，选择文件中的 SHA-256 对应当时整份校准记录。每题各配置在同一张 NVIDIA L20X 上依次运行，批大小为一；校准与短窗测试按块打乱并轮转配置顺序。分别记录读题和写出 24 个 token（模型一次处理的文字片段）的两段时间，排除题文 token 数，遇到停止符仍写到 24 个。完整解答另按停止规则生成到最多 256 个输出 token，计入已经生成的停止符。记录了所有输出编号、逐题时间以及独立草拟实现的实际核验计数。

固定 24 个输出 token 的比较检验草拟轮数对相同生成工作量的影响。单候选实现给浅轮保留单独缓存，目标模型一次核验两个位置。流水线使用项目冻结的 LoopSpec 调度，单候选沿原有 `wavefront` 路径提前推进下一位置，双候选按 `loopspec-dual` 调度。后者为第二个深度保留独立的 Huginn 读出缓存。两种引擎分别校准，使用相同题号和提示编号；各自对照本引擎完整轮数的逐词贪心基线。Huginn 的两种引擎沿用各自既有的初始状态设置。官方数学实验对 Ouro 测第 1 轮和第 1、2 轮，对三份 Raven 权重测多种组合。[LoopSpec 表 1](https://arxiv.org/html/2609.17184#S6.T1) · [作者的数学实验配置](https://github.com/kaist-flexml-lab/loopspec/blob/41aa710ed7c9ce908cffa03597be5d1df19d7b56/experiments/110-speed-math.yaml)

## 复算

`summary.csv` 每行记录一份权重在一个阶段、一个配置上的结果。`R` 为完整核验深度，`config` 为草拟轮数。流水线配置的两个数字分别是第一次和补充草拟的轮数，第二个数字为 0 表示仅草拟一次，全零为逐词基线。`speed` 是完整基线解码时间除以该配置解码时间。`vs_half` 的分子是留出题上取一半轮数草拟的解码时间，使用同一引擎。`lo`、`hi` 是按题配对的 95% 重抽区间。`identical` 是整段输出编号与基线完全一致的题数，`accept` 的分母是实际提出并送去核验的候选数。流水线记录最终接受自各分支的个数。`correlations.csv` 枚举所有秩排列，以第 64→65 轮相对位移越小代表收敛强度越大；五家族结果对同一家族的两份权重先取均值。

在仓库根目录运行以下命令重画校准曲线与留出测试图，并核对输入、冻结选择和逐题记录。

```bash
OPENBLAS_NUM_THREADS=1 python study/score_draft_depth.py
```

重新计时使用独立输出目录。单候选程序需要 PyTorch 2.8，以及加入 PYTHONPATH 的固定版 vllm-rlt、Parcae 源码；流水线需要 PyTorch 2.6、Transformers 4.56 和冻结引擎的 `source/scripts`、`source/src`。权重和版本见上方环境链接。MODEL、WEIGHTS、OUT 分别是协议中的模型名、本地权重目录和输出目录；所有分片读取同一份已完成的校准文件。

```bash
python study/bench_draft_depth.py "$MODEL" "$WEIGHTS" --out "$OUT" --phase short
python study/bench_draft_depth.py "$MODEL" "$WEIGHTS" --out "$OUT" --phase solutions
python study/bench_draft_pipeline.py "$MODEL" "$WEIGHTS" --out "$OUT"
python study/bench_draft_pipeline.py "$MODEL" "$WEIGHTS" --out "$OUT" --count-proposals
```

完整解答可用 `--shard` 与 `--shards` 分片；本次可变版与固定版 Inkling 分别使用 8、4 个分片，Huginn 和 Ouro-2.6B 各使用 2 个分片，其他权重各用一个。重算统计时将同名结果置于本目录。推导结论时保留每题的两组输出，允许 BF16 一行与多行核验的首选词出现差别。

### Decode 时间、接受率和 γ 的口径

主分析按校准题的 `decode_s` 总和选深度。原先按请求总时间写入的 `*-selection.json` 保留供复核，`*-decode-selection.json` 记录主分析的选择。两种选择在本次十个“引擎和权重”组合上碰巧一致。`speed`、`lo`、`hi`、`vs_half` 和校准曲线均使用纯解码时间，`request_speed` 单列含读题的加速。独立草拟先把题文读入目标和草拟两份缓存，两者就绪后开始计 decode；流水线从完整题文 prefill 结束开始计 decode。

每次请求令 n 为 prefill 后新增的 token 数，T 为目标完整轮数，K 为解码时串行经过的循环步数。24 个输出中首个来自 prefill，因此固定工作量 n=23。计算 γ=nT/K，串行基线逐题均为 1。流水线从逐循环计数器读取 K，同一步并行推进的多个位置只算一步。带独立草拟缓存的实现先走 d 步草拟，再走 T 步并行核验两个位置，末尾仅剩一个位置时仅走 T 步。记录中保存了实际提议和命中数，按这条执行路径还原 K，含全部拒绝和末尾收束。汇总表 `gamma` 是 ΣnT/ΣK，`gamma_mean` 是各题 γ 的算术平均，`steps` 和 `generated_after_prefill` 给出完整分母分子。流水线另外报告最终落入已核验序列的首候选和次候选个数，占比除以最终核验的解码位置数。独立单候选的接受率以实际提交核验的候选为分母。

流水线的 `*-counts.jsonl` 重放所选配置，逐题与留出测试核对所有 token 编号、K 和两类采用数。 `branch_commit_pct` 的分母包括错误分支已经提出的所有首候选和与首候选不同的备选，同一个位置可能产生多个候选。图左栏给出命中/所提的候选数，正文表同时列出最终解码位置的覆盖率。
