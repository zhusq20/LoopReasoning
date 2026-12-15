# 冻结 Looped LM 的深度实验

[Inkling 2 Mini Base 的 23 项实验](results/inkling_base8/README_zh.md) · [三轮 VarLoop 和 Base 的逐层原始数据与还原方法](results/RAW_DATA_zh.md)

[VarLoop 自生成解题过程的逐轮统计](results/varloop_free/README.md)在 714 道数学题上分别测量草稿和正式解答中，额外一轮让模型更确信原来首选或改变首选的频率。

[Inkling 可变版三轮的同预算并发搜索与长度对照](results/inkling_direct_retuned/README_zh.md)在新内核上为四种方案独立选择并发，并比较 256 和 512 两种输出上限下的吞吐、完成题数和正确率。

[Inkling 草拟与验证直接读取共享 KV 的吞吐复测](results/inkling_direct/README_zh.md)比较了相同并发下新旧实现的速度，以及在同一套新内核上开启推测解码的额外收益。

[VarLoop 默认三轮的复跑与审稿核查](results/varloop3/README.md) · [Figure 10b 的推理 FLOPs 和配套文件](results/review2/flops/README.md)

[第二轮审稿实验](results/review2/README.md)汇总已完成的结果、逐题记录与复现命令。[实验计划](REVIEW2_EXPERIMENTS_zh.md)

[审稿意见 W1 与 W2 的逐项实验结果](REVIEW_RESULTS_zh.md)涵盖候选基线、三跳题逐轮逐层读出与干预、自然两跳题的下游恢复，以及 N-Hop Lookup 的 12 跳补测。[复现命令](results/review_layers/README.md)

[Dory 提示与读出审计](DORY_PROMPT_AUDIT_zh.md) 区分官方模板换行与手动追加换行，核对历史位置并提供有无换行的配对复测；同时列出新增 fact chain 的 1,084 个提示、31,616 条正式观测及诊断数据。

[第五节计划：轮内和轮间，共享层各干什么，和普通 LLM 差多少](SECTION5_LAYER_LOOP_PLAN_zh.md) 已启动。[本次实验报告](results/section5_grid/README.md)与[逐模型进度](results/section5_grid/progress.csv)记录正式测量。它在七份发布权重和三份普通 LLM 的每次层执行上量注意力、更新幅度和跳过后的损失变化。[先导核对](results/section5_grid/prelim/README.md)

[Seven-checkpoint paper figures, English captions and LaTeX](results/infra_figures/README.md) cover shallow prediction on GSM8K and MATH-500, and four prompt and output KV layouts on 128 GSM8K questions.

[同一显存预算下四种方法的峰值吞吐与并发](results/serving_budget/model_budgets/README.md) 汇总七份权重各三档预算的 84 个主实验点：每组用 256 题搜索并发、用 512 道独立题评分，持续满载，正式评测统一一次。另含 Inkling 的同并发计时、显存开销和 512-token 长度对照。[Inkling 回退原因](results/serving_budget/model_budgets/inkling_diagnosis.md) · [完整数据](results/serving_budget/model_budgets/peaks.csv)

[Inkling 临时 KV 优化与同预算重测](results/serving_budget/inkling_kv_optimized_v2/README.md) 单列两份 Inkling 优化后的 24 个主实验点，保留原显存预算、题目划分和 256-token 上限，并在原诊断并发下比较前后显存与执行时间。实现直接写入最终注意力布局，删除 KV 和卷积输入的批次拼接，并利用 CUDA Graph 内存池复用临时存储。上面的七模型报告保留优化前数值。[实现与复现](results/serving_budget/inkling_kv_optimized_v2/IMPLEMENTATION.md) · [逐项前后比较](results/serving_budget/inkling_kv_optimized_v2/before_after.csv)

[七模型从单请求到容量上限的吞吐与延迟补测](results/serving_latency/README.md) 已完成并通过审计：四种方法在统一 120 GiB 预算下测量 393 个负载点，形成 186 组同并发对照。每点同时记录吞吐、首 token 延迟、逐 token 延迟和整条回答延迟，同一批 128 道题全部完成后统计分位数。报告同时比较相同并发与达到目标吞吐时的延迟。[新版图表](results/serving_latency/figures_readable/README.md) 将四种方法分到独立子图，并分别展示完整 KV、共享 KV 下的百分比收益，附英文图注和 LaTeX。[结果解读](results/serving_latency/INTERPRETATION.md) · [完整数据](results/serving_latency/metrics.csv) · [冻结协议](results/serving_latency/protocol.json)


[逐模型选择草拟深度及纯解码收益](CONVERGENCE_INFRA_zh.md) 比较 16 道校准题选出的轮数在 32 道留出题上的接受率、每 T 个串行循环步产生的 token 数和解码加速。同一批 128 道 GSM8K 另测每轮独立、只共享生成历史、只共享题文和两者均共享四种配置，比较终答准确率与实际注意力 KV 显存。[草拟深度数据](results/draft_depth/README.md) · [四种 KV 配置及逐题数据](results/infra_figures/README.md#terminal-kv-sharing)

工作目录为本文件的上一级。研究输入为根目录的 v3 计划。逐题提示和标签在 `study/data`，逐题输出、参考实现核对、统计表与图在 `study/results`。所有查表数据均由确定性生成器产生。公开模型的深度实验冻结语言模型权重，只训练诊断读出器。

[模型收敛性与 KV 共享、推测解码的跨模型实测](CONVERGENCE_INFRA_zh.md) 配对比较七份权重，并提供固定两轮对照、整题准确率、实际缓存字节和 GPU 用时。

两份 Inkling 在完整 MATH-500 上各测试五种轮数与专家选择方式，记录每题答案、整批推理时间、每个正确答案的成本和实际注意力缓存。[稀疏 MoE 的循环收益与推理成本](results/inkling_moe/README.md)

[浅轮预测与跨轮 KV 共享的实测成本](LOOP_INFRA_zh.md) 包含 GSM8K 上的联合解码、MATH-500 上的推测解码、官方 FlashLoop 在 ARC 上的对照，以及三张论文用图和复现命令。

[循环架构、预训练语料与晚期状态位移](CONVERGENCE_CAUSES_zh.md) 比较六份公开权重，干预两个预训练阶段的 Huginn，并用从头训练的小模型独立更换架构、语料与训练轮数。

[真实试卷上先答第一问再答第二问的逐轮实验](EXAM_LOOPS_zh.md)。

[后文读取第几轮 KV](KV_ROUNDS_zh.md) 比较两份 Ouro、Parcae、Dory，以及固定版和可变版 Inkling 在同一批 128 道 GSM8K 题上，后文读取前面各轮 KV 时的整题正确率和逐词预测。

[正确答案的逐轮排名、coda 前后状态、循环轮数与草稿预算、逐跳正对照及桥接干预](LOOP_EVIDENCE_zh.md)给出同题测量、完整数值评分与复现命令。

[换掉桥接实体后的自然两跳推理](BRIDGE_TRANSFER_zh.md)给出按题对隔离的开发选择、留出集上的终答迁移和读出前恢复写入位置的逐轮结果。

[只通过第四轮到第五轮的消息交换检验真实两跳终答](BRIDGE_FORK_zh.md)提供 524 个新第一问主语、同一供体的两种后续关系、固定前缀逐值核验及写入位置对照。

## 环境与数据

原生实验使用本仓库 `vllm-rlt` 的模型执行器、分页 KV、Triton 注意力，以及在生成核对中使用公开的 `LLM.generate`。精确版本与文件校验值见 `results/provenance.json`。默认从工作区同级的 `models` 目录加载已下载的 Ouro、Huginn 和 Inkling varloop。GPU 之间独立运行，显存分配量取决于提示长度和最大循环数。

```bash
PY=~/.venvs/loopexp/bin/python
"$PY" study/data.py
"$PY" study/original_style.py
"$PY" study/natural.py
"$PY" study/sensitivity.py
```

`arc_test.parquet` 来自 allenai/ai2_arc 的 ARC-Challenge 测试集。`csqa_validation.parquet` 与 `csqa_train.parquet` 来自 tau/commonsense_qa。训练集只用于构造单独标记的五示例格式对照。主结果使用固定随机样本、英文提示和直接字母作答。ARC 只抽四个不同选项的题。题目顺序、源 ID、选项、答案都保存在 JSONL 中。[ARC](https://huggingface.co/datasets/allenai/ai2_arc) · [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa)

## 原生 vllm-rlt 实验

```bash
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
model=ouro-1.4b
"$PY" study/run.py "$model"
"$PY" study/behavior_sweep.py "$model" --dataset fictional1000
"$PY" study/behavior_sweep.py "$model" --dataset csqa
"$PY" study/analyze.py "$model"
"$PY" study/score_sweep.py "$model" fictional
"$PY" study/score_sweep.py "$model" csqa
"$PY" study/intervene.py "$model"
"$PY" study/stress.py "$model"
"$PY" study/generate_check.py "$model"
```

同一入口支持 `ouro-2.6b` 和 `huginn-0125`。Huginn 的五示例对照另设 `--dataset csqa5`。`localize.py` 测 Ouro-1.4B 的上下文与最后一个提示 token 的 4/16 轮组合。浅历史的 KV 通过引擎的 LAST_EXITED 语义补齐。生成核对按每个深度重建模型配置。请求级解码轮数不会改变引擎的 prefill 轮数。保留的 `generation_request_bound_only.json` 是诊断这项差异时的记录。

## Inkling 的 SM120 全前缀路径

本机 GPU 的计算能力为 12.0。该版 vllm-rlt 的原生量化 Inkling 内核要求 SM10x。研究适配器沿用 RLT 的 recurrent_prepared、prelude/block message bank 打包和 coda 边界，使用 Transformers 5.24.1 的官方解码层、权重解量化与 BF16 计算。输入为完整因果前缀。批量版右侧补齐，指标只取真实 token。官方独立整模型核对使用相同矩阵形状。仅投影末位时的 BF16 数值差保存在 manifest。这个路径适用于这里的无 CoT 全前缀研究，吞吐量不能作为 SM10x 原生引擎基准。

```bash
uv pip install --python "$PY" --target /tmp/lk_transformers_527 'transformers==5.24.1' 'numpy<2.3'
export PYTHONPATH=/tmp/lk_transformers_527
"$PY" study/inkling_prefill.py
"$PY" study/inkling_batch.py --dataset fictional1000 --batch 8
"$PY" study/inkling_batch.py --dataset csqa --batch 8
"$PY" study/inkling_batch.py --dataset sensitivity --batch 8
"$PY" study/inkling_stress.py
"$PY" study/intervene.py tml-d24-varloop-research
"$PY" study/inkling_probe_bank.py
"$PY" study/bank_readout.py
"$PY" study/bank_patch.py
```

三卡并行抽取大探针集时，可对各卡分别传 `--shards 3 --shard 0`、`--shards 3 --shard 1`、`--shards 3 --shard 2`。每片写 8 组表，每组含两条起点不同的问题。组编号 0–1999 用于训练，2000–2499 用于开发，2500–2999 用于留出评估。`readouts.csv` 区分训练深度、测试深度、读出位置和训练组数。预处理仅拟合训练样本。共享探针在五个正深度均衡训练，深度 0 的 prelude 表示另行拟合。小探针试验中 Inkling 第 0 轮的消息槽为空，应使用大探针试验的 prelude 对照。大探针试验的训练子集曲线与打乱组标签对照都使用相同的线性目标函数。

固定三轮权重使用独立目录。研究用强制轮数通过官方模型的 `loop_num_passes` 逐深度核对。已发布的原生固定模型的公共服务配置为三轮。

```bash
fixed=/dev/shm/siqizhu4-loopstudy/inkling-2-mini
"$PY" study/fetch_fixed.py "$fixed"
"$PY" study/inkling_prefill.py --name inkling-2-mini --path "$fixed"
"$PY" study/inkling_stress.py --name inkling-2-mini --path "$fixed"
```

## Parcae

从 SandyResearch/parcae-770m 的固定 revision 获取 `config.json` 与 `pytorch_model.bin`，从 SandyResearch/parcae-tokenizer 获取 `tokenizer.json`。本次权重置于 `/tmp/lk_parcae`，`/tmp/parcae-770m` 指向该目录。代码版本、权重和分词器 revision 见 provenance。只用 weights_only 加载，严格匹配 checkpoint 全部参数。适配器保留官方对角注入、值嵌入、残差和 coda，逐层通过 RLT 写入分页 KV 并执行 Triton 注意力。与官方独立整模型默认深度结果的比较保存于 `reference.json`。[Parcae 源码](https://github.com/sandyresearch/parcae) · [Parcae 权重](https://huggingface.co/SandyResearch/parcae-770m)

```bash
export PYTHONPATH=/tmp/lk_parcae/src
"$PY" study/run.py parcae-770m --weights /tmp
"$PY" study/analyze.py parcae-770m
"$PY" study/decay.py /tmp/lk_parcae
"$PY" study/precision.py parcae-770m /tmp/lk_parcae
```

## 指标与解释

- 主行为指标是在各题的候选字母之间对原始下一 token logits 取 argmax。每题另存实际字母 token、全词表首 token、正确字母的全词表对数概率。自由生成的完整字符串和精确匹配在独立的 generation 文件中。
- 同题深度差使用配对 bootstrap。主虚构实体集在各跳内分别重采样并等权汇总。成对起点的探针与干预按表组重采样。区间为各对比的点对点区间，跳数、深度、位置的探索性扫描未经多重比较校正。
- 有限时域残差为全提示可变循环状态的 Frobenius 相对变化，同时另记末位变化。Huginn 与 Parcae 排除固定注入分量。Inkling 保留两个跨轮消息源，排除只读 prelude 与标志位。全提示每轮重新计算所有 token，每遍历史 KV 由相应前缀状态生成。长期动力学结果限定在实测提示、精度和轮数。
- `precision.py` 比较两种输入和权重运算精度。Parcae 两条轨迹使用同一初始状态。`decay.py` 只从第 9 轮起改变 Parcae 的状态保留系数，保持注入项、题目、权重和第 8 轮状态相同。随机扰动为初始状态范数的 1%。
- 小干预集按开发表选择位置和轮数。大干预集使用 200 个独立留出表，各取一个接收问题，从开发表选供体。供体答案、接收原答案、接收规则重组后的目标答案两两不同。记录读出是否改变、是否答出重组目标、清除/恢复、正交与同中间实体等对照。显式给出反事实中间节点的两跳提示单独评估。

## 真实两跳、无约束生成和汇总

`natural_chains.py` 读取工作区同级 `LoopKnowledge/data/mquake/MQuAKE-CF-3k-v2.json`。SHA256 见来源清单。原文件可从 MQuAKE 官方仓库取得。构造后使用 `behavior_sweep.py MODEL --dataset natural_chains` 或 varloop 的 `inkling_batch.py --dataset natural_chains --batch 8`，再执行 `score_chains.py MODEL`。两跳组合、已知组成事实子集和桥接实体提示共用同一批题目。

`fictional_greedy.py` 读取第一阶段保存的完整提示 token 和全词表 argmax 的单 token 文本，唯一可逆时直接沿用首 token，否则重新计算。后续逐 token 无约束生成至消息停止符或最多六个输出 token。三卡分片时分别指定 `--shards 3 --shard 0`、`--shards 3 --shard 1`、`--shards 3 --shard 2`。候选准确率、全词表首 token 与整段字母精确匹配各自汇总。

```bash
"$PY" study/natural_chains.py
"$PY" study/score_sensitivity.py
"$PY" study/probe_details.py
"$PY" study/score_patch.py
"$PY" study/patch_efficacy.py
"$PY" study/score_greedy.py
"$PY" study/combine.py
"$PY" study/link_dynamics.py
"$PY" study/provenance.py
```

完整分析和按实验链接的结果见 [研究报告](RESULTS_zh.md)。

先导的固定表预算结果出现后，在查看新题答案预测前固定了独立复核规则。用 `sensitivity.py --confirm` 生成 200 张全新的六表问题组，`inkling_batch.py --dataset fixed_budget_confirm --batch 12` 推理，`score_budget.py` 按组配对。主比较固定为各跳等权的 5 到 10 轮差。

`map_edit.py` 在 200 个反事实接收方中比较修改首张表、保持答案不变的同量交换和仅转移第一轮跨轮消息。它需要 `bank_patch.py` 的接收方及供体选择。`couple_readout.py` 复用这些接收方的无干预结果和大探针状态，在相同问题上比较状态位移、实体可读性和最终答案变化。统计环境另需 SciPy。

Parcae 的独立长期复核命令为 `PYTHONPATH=/tmp/lk_parcae/src "$PY" study/parcae_verify.py /tmp/lk_parcae`，使用官方整模型的默认注意力和前向接口，通过 hook 读取实际循环边界。重建目录时，将固定 commit 的源码仓库根目录放到 `/tmp/lk_parcae/src`，将模型卡所列权重和 tokenizer 按上面的布局放置。两套 Inkling 权重与相应分词器需要下载各自的固定 revision。

最后运行 `varloop_contrasts.py` 绘制统一外推对比图，`verify.py` 检查每个检查点的题数、实测深度、128 轮轨迹、反事实接收方、独立查表集互斥以及报告的本地链接。

后续在四种基础权重上补做了等规模的 3,000 表探针、200 题状态移植、Ouro-2.6B 独立复核和 Parcae 阻尼干预，见[基础模型的跨轮多跳计算与不动点](BASE_MULTIHOP_zh.md)。

## 收敛速度与能力的检查点层面关联

[同题扩展与二维预算实验](MULTIHOP_CONVERGENCE_AND_BUDGETS_zh.md) 在七份发布权重（含 Dory）和同一批 220 道 MQuAKE 题上逐轮同步测状态与答案，并比较可变 Inkling 在真实草稿和固定题后点号下的深度收益。

[关联报告](CONVERGENCE_ASSOCIATION_zh.md) 统一比较参考轮数 R 与 2R。固定版 Inkling 的补充同题推理使用 `inkling_batch.py --model inkling-2-mini --model-path "$fixed" --batch 12 --dataset DATASET`，依次取 `pilot_arc`、`csqa`、`fictional1000` 和 `natural_chains`。数值复核使用 `--batch 1 --dataset regular_check`。固定版探针使用 `inkling_probe_bank.py --model inkling-2-mini --model-path "$fixed"` 和 `bank_readout.py --model inkling-2-mini`。随后运行 `depth_association.py`、`association_checks.py` 和 `plot_depth_association.py` 生成统计表、复核表和图。相关表中速度全部按“越快越大”编码，`t05` 是 5% 受限平均时间的负数，`t05_passes` 给出原始正轮数。

## 按题目跳数比较停止深度

[Inkling-V 的 N-Hop Lookup 复跑](LOOKUP_REPLAY_zh.md)对照官方图、旧题和按 Think Fast 附录重建的 5,000 道新题，分别报告 3→5 和 5→10 轮的同题变化。另有[逐题记录、复算和运行说明](results/lookup_replay/README.md)。

[逐跳报告](KHOP_zh.md) 使用合成查表的 1–10 跳，以及 MQuAKE 编辑前事实链的 2、3、4 跳。运行 `study/natural_khop.py` 生成真实题和单事实、已给桥接事实两个对照。随后按照各模型原有权重路径、环境和入口，将数据集参数设为 `--dataset natural_khop`。六份输出齐全后运行 `study/score_khop.py` 生成逐跳准确率、与同题参考深度比较的配对区间以及探索性相关。运行 `study/plot_khop.py` 用存档的官方图表数值和本地贪心解码逐跳正确率生成对照图。

Dory 的补测复用保存的 `study/data/natural_khop.jsonl`，不重新抽题。先运行 `paired_multihop_convergence.py dory1.0-4b-bf16 "$DORY_WEIGHTS" --check-only`，再去掉该参数、加 `--batch 8` 采集。执行 `analyze_paired_multihop.py` 更新七模型同题统计，`score_khop.py --append-dory` 按原末步事实等权口径补入 Dory 的 1–4 轮结果，`audit_dory_fact_chain.py` 核对题单、覆盖范围及原六模型结果未变，最后 `plot_paired_multihop.py convergence` 更新论文图。旧的六模型独立收敛相关保留为历史分析；七模型的同题相关见 `results/paired_multihop/cross_checkpoint.csv`。环境与校验记录见[补测说明](MULTIHOP_CONVERGENCE_AND_BUDGETS_zh.md)。

## 数学应用题的逐轮原生 coda 读出

输入来自 [GSM8K 官方测试集](https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/test.jsonl) 和本项目的 MQuAKE 两跳组合题。GSM8K 保留两条标注算式、第一条结果进入第二条、两结果各为 1–3 位非负整数且不同的原题。再按各模型分词器筛选中间量和终答在真实作答前缀后均为独立单个 token 的题。MQuAKE 对桥接实体和终实体的英文原名做同样筛选。直接作答，固定在答案前缀末 token，逐轮经过模型自己的 coda，计算全词表熵、两个目标的概率和名次，并保存前十个 token。位置编号从零开始。Inkling 使用上文的 BF16 全前缀路径。首批第五轮用相同矩阵形状与整模型前向复核。在第 1 轮到参考轮数的温度拟合中，每题单独选择正逆温度，最小化晚期分布到重标定早期分布的 KL。表内的 KL 比例由各题 KL 的均值计算。

```bash
"$PY" study/coda_trajectory.py ouro-2.6b
PYTHONPATH=/tmp/lk_parcae/src "$PY" study/coda_trajectory.py parcae-770m
PYTHONPATH=/tmp/lk_transformers_527 "$PY" study/coda_trajectory.py tml-d24-varloop-research
"$PY" study/coda_trajectory.py ouro-2.6b --candle-check
"$PY" study/score_coda_trajectory.py
```

[逐轮统计](results/coda_trajectory/by_loop.csv) 和[参考轮汇总](results/coda_trajectory/trajectories.csv) 按各模型可测题目计算。[共同数学题](results/coda_trajectory/common_math.csv) 限于三模型皆可测的原题。表中的严格顺序指参考轮数以内，某轮的全词表首选为中间量，且更晚一次首次出现终答首选。较宽松指标允许早期中间量进前五且排在终答之前。描述性对照在同一任务、同一拼写长度内打乱中间量标签 2,500 次，保留每道题原有的整条词表轨迹。后验蜡烛题复核保留原题句式，交叉改变起点时间、持续时间和燃烧速率，只代表一种题型。

新增的自然数学应用题实验涵盖 SVAMP 两步题与 GSM8K 三至六式题。群体曲线、六道题的语义轨迹、全题矩阵、同题动力学和复现说明见[扩展数学报告](MORE_MATH_zh.md)。

## 五家族两步算术状态移植

[跨模型先导报告](ARITHMETIC_TRANSFER_zh.md) 比较 Parcae、Ouro、Huginn、Dory、Inkling 在同一批 SVAMP 数值变体上的干预效应。先运行 `arithmetic_pairs.py`，再用各自环境运行 `arithmetic_transfer.py MODEL --batch 2`（Inkling 用 `--batch 1`，并加 `--truncate-sources` 再跑一次去后缀对照），最后运行 `score_arithmetic_transfer.py`。Dory 使用本机 `dory1.0-4b-bf16` 权重与支持 Dory 的 Transformers 环境。逐题输出和状态读出位于 `results/arithmetic_transfer`。

## 第一轮和最后一轮有多常选到同一个词？

[逐模型与逐位置的报告](TOKEN_POSITIONS_zh.md) 用 264 道两步数学题，比较模型预测题干用词、补写题库解法、直接写最终数字这三种情况。另外取其中 32 题让模型自己写解题过程，分别统计两轮最看好的词有多少次相同，以及两轮各按自己的概率抽一次时有多少次相同。逐模型入口为 `token_positions.py MODEL --batch B --with-rollout`，汇总入口为 `score_token_positions.py`。报告列出各模型的批大小和比较的轮数。

## 只给原题，让模型自己写回答

[自然回答的逐轮隐藏状态与选词报告](NATURAL_PROFILE_zh.md) 比较同一批 GSM8K 原题上七份模型的实际生成，并记录题目、普通词、算式、结论数字和格式位置。逐词生成及同一回答的 32 轮重放使用 `python study/latent_positions.py MODEL --weights PATH --batch 8`。汇总使用 `OPENBLAS_NUM_THREADS=2 python study/score_natural_profile.py`，绘图使用 `OPENBLAS_NUM_THREADS=3 python study/plot_natural_profile.py`。各模型环境与权重路径见上文。

## 直接写答案时各轮循环的分工

[报告](LOOP_ROLES_zh.md) 在七份权重、714 道数学题上逐 k 统计只算 k 轮时写下的答案，比较答案位置与题目内位置何时定下，检验中间数是否先出现，并在答案位置、两跳事实题的主语位置改动状态。协议与偏离记录见 [LOOP_ROLES_PROTOCOL_zh.md](LOOP_ROLES_PROTOCOL_zh.md)。入口脚本为 `loop_roles.py`、`loop_steer.py`、`loop_steer2.py`、`score_loop_roles.py`、`merge_loop_roles.py`、`plot_loop_roles.py`，引擎核对为 `check_loop_roles_engine.py`，题目规则测试为 `test_loop_roles_data.py`。
