# 按发布训练配方扩大循环轮数实验

对每个模型，从同一发布检查点出发，在同一批数据上做两组续训。第一组采用论文或发布代码中的轮数与反传设置，第二组保留更新参数、语料、优化器和反传规则，只改监督施加的轮次或轮数分布。每组用 192 或 384 条样本，分别更新 24 或 48 步，每步八条样本。每个模型和语料组合采用一次训练取样。

七个模型完成八组配对比较。Inkling 固定版改用可变轮数后，在两套 SFT 语料上都减弱了留出数学题的三轮往返，但在对应的聊天前缀上，后期状态反而移动得更大。Ouro 2.6B 两组训练都算四轮，在较浅轮也施加预测损失，能减少数学题的深轮位移。这给出了训练监督位置影响逐轮计算的两种证据。[配对测量](dynamics.csv)

## 配方与对照

| 模型 | 语料 | 公开配方所依据的设置 | 本实验对照 |
|---|---|---|---|
| Ouro 1.4B、2.6B | WikiText-103 | 四轮。各轮的下一个片段损失按退出门的概率加权，同时加上与均匀退出分布的 KL 惩罚，系数 0.05。更新全部文本模型参数，AdamW、学习率 0.00003、权重衰减 0.1。 | 同样四轮，同样的退出分布惩罚，预测损失仅放在第 4 轮。 |
| Dory 4B | Dolly | 基础轮数在 1–4 轮均匀抽取，约 10% 样本按模拟副本轮换改为 1 轮。只穿过最后一轮反传，输入、输出两段仍更新。按发布权重的矩阵方向，在每步后做单位范数投影。AdamW，学习率 0.00001，权重衰减为零。 | 保持观察到的总样本轮数，训练轮数集中在夹住实际均值的两个整数。 |
| Huginn | 作者公开预训练分片 | 每批从论文中的 Poisson-lognormal 分布抽轮数，每题最多穿过最后 8 轮反传。全参数更新，输入层经每轮输入连接接收梯度。用作者的 ELLISAdam，学习率 0.00004。 | 保留每批共用一个轮数，集中在夹住实际均值的两个整数。 |
| Parcae 770M | WikiText-103 | 调发布代码逐样本抽 Poisson 轮数，最多穿过最后 4 轮反传，训练完整模型。使用发布的 MuonAdamW 和参数分组，两类学习率为短续训设为发布峰值的 1%。 | 使用相同的训练样本、总样本轮数和反传窗口，把轮数集中在夹住实际均值的两个整数。 |
| Inkling 固定版 | Tülu 3 及 Dolly | 固定 3 轮，全轮反传。原版 SFT 的逐层更新清单未发布。本地按 NVIDIA LoRA 示例的秩与缩放，在文本模型全部 24 层的 Q、K、V、注意力输出、输出门和专家矩阵上训练秩 8 的适配器，α 为 32。 | 轮数 1–5，按可变版公开中训配比 `1:2:6:2:1`，平均 3 轮。 |
| Inkling 可变版 | Tülu 3 | 使用公开中训的 `1:2:6:2:1` 轮数配比，全轮反传。参数更新与固定版使用同一公开 LoRA 配方。 | 固定 3 轮，对应可变版发布时的后训练轮数。 |

Ouro 使用原论文中各轮交叉熵的期望，保留常用的四轮上限。论文还报告了一种只更新退出门的后续训练，它的语言模型权重固定，因此本实验选用会更新循环权重的预训练目标。Dory 的 BF16 前反向使用 FP32 主权重、梯度累加和优化器状态。Huginn、Parcae 和 Ouro 的本地运行使用 FP32 权重并允许 TF32 矩阵乘法。发布检查点缺少这些短续训的原始优化器状态，实验从新的优化器状态开始。批尺寸、上下文长度和可用训练量按本地硬件缩小。[Ouro §3–4](https://arxiv.org/html/2510.25741v1#S3) · [Dory §3–4](https://arxiv.org/html/2611.03998v1#S3) · [Huginn 论文](https://arxiv.org/html/2502.05171v1) · [Huginn 发布优化器](https://github.com/seal-rg/recurrent-pretraining/blob/1ea7220ec7eb42d13e89db0663df254d0bcdc28e/launch_configs/frontier_nebel_512_nodes.yaml) · [Parcae 配置](https://github.com/SandyResearch/parcae/blob/4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062/launch_configs/parcae/pretrain/parcae-large-770m.yaml)

Inkling 使用 BF16 展开的发布权重和 FP32 LoRA 适配器。NVIDIA 示例的融合 `qkvr` 还覆盖相对位置查询与 attention sink，融合矩阵内共享适配器的低秩因子。本项目在 Transformers 的分离投影中做文本 LoRA，所用投影见表，专家仍覆盖两块投影矩阵。可变版复用公开的中训练数抽法，在同一套本地文本 LoRA 口径下与固定 3 轮比较。两组的 AdamW 学习率均为 0.0001。[Inkling 发布报告](https://thinkingmachines.ai/news/inkling-2-mini/) · [可变版模型卡](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) · [NVIDIA LoRA 配置](https://github.com/NVIDIA-NeMo/Automodel/blob/de32504be1861f13333657b1ccc789f958346198/examples/vlm_finetune/inkling2/inkling2_mini_medpix_lora_ep4.yaml) · [融合投影映射](https://github.com/NVIDIA-NeMo/Automodel/blob/de32504be1861f13333657b1ccc789f958346198/nemo_automodel/components/models/inkling2/state_dict_adapter.py#L354) · [NVIDIA Tülu 3 文本 SFT](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/thinkingmachines/Inkling-2-Mini#packed-sequences-and-context-parallelism)

## 数据与测量

预训练式续训每次读同一篇文档里的连续片段并预测下一个 token。一个 token 是模型一次处理的文字片段，可短至一个数字或一个词的一部分。每条样本使用 128 个预测目标。WikiText 按文章去重，清除训练与官方测试的同名文章。Huginn 用作者提供的原始编号，从原始预训练序列的同一个文档内截取一段；验证用作者单列的验证分片。SFT 读指令和回答已经写出的文字，在整个词表上计算参考回答下一个片段的概率，只有真实回答计入损失。Dolly 使用人写的指令和回答，Tülu 3 取第一分片中合格的短单轮对话。两种 SFT 都先按规范化提示去重，再划分训练和留出样本。报告的训练 token 数只数预测目标，SFT 中题面和停止符均排除。[WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) · [Huginn 原始预训练数据](https://huggingface.co/datasets/tomg-group-umd/huginn-dataset) · [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) · [Tülu 3](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)

训练前两批在同一原始权重上计算两种方法的梯度余弦与范数比，最终将各组参数减去起点，比较实际参数净改动。第 12 步和末步都观察状态。末步对 48 道留出 GSM8K 比较整份参考解答、中间计算数字和最终数字的预测损失，另测本训练语料及其他数据的留出损失。状态测量在 GSM8K 和训练语料各取 16 段留出前缀，保持文字固定，Huginn 运行 64 轮，其余模型运行 32 轮。比较较晚状态与 1、2、3 轮前的欧氏距离，除以较早状态长度，先取每题最后四次测量的中位数，再取题目中位数。区间按题配对重抽，反映这批留出题的不确定性。[训练预算与参数统计](training.csv) · [预测损失](prediction.csv) · [状态位移](dynamics.csv)

## Ouro 的预测损失放在哪一轮，会影响训练范围之外的状态

两种 Ouro 的所有样本在两个分支都运行四轮，共享参数、数据和退出分布惩罚相同。在同一份原检查点上，原论文目标与只把预测损失放在第 4 轮的对照，两个首批梯度余弦都在 0.98 以上。续训后的参数净改动余弦降到 **0.819**（1.4B）和 **0.705**（2.6B）。Ouro 2.6B 在固定的数学题前缀上，按原论文目标续训后的末段相邻轮位移为 **5.45%**，对照为 **8.78%**。按题先取对照减原目标的配对差，其中位数为 **+2.94 个百分点**，95% 区间 **+0.92 至 +3.91**。同一个对照在 1.4B 上的数学题区间跨过零，在留出百科前缀上的差值为 **+5.58 个百分点**（**+2.57 至 +6.30**）。同一家族的效果也依赖测试前缀。[梯度与参数改动](training.csv) · [留出状态](dynamics.csv)

Ouro 1.4B 每个分支看到 384 篇百科文档中的 49,152 个预测目标。在 40 段未用于续训的百科文本上，末轮对照在第 2 轮的预测损失低 **0.212**，第 4 轮相差 **0.006**，第 6 轮高 **0.065**。原论文目标使留出百科中的第 6 轮预测更好。这组比较把前向深度固定为四轮，说明读出损失放在哪些轮本身就会改变深轮表现。[逐轮损失和配对区间](prediction.csv)

## Dory、Huginn、Parcae 的变窄轮数对照

Dory 在 Dolly 上训练 384 条指令，共计 27,802 个参考回答目标。保留发布方式的 1–4 轮抽样与收窄到 2–3 轮，两组在第 2 轮的 Dolly 留出损失均约 **1.71**。固定留出数学题的后期相邻轮位移均约 **0.26%**。Parcae 在百科留出前缀中，原抽样组的相邻轮位移为 **0.0048%**，收窄轮数组为 **0.0111%**，两者都很小。[留出损失](prediction.csv) · [状态位移](dynamics.csv)

Huginn 用作者公开的预训练分片，原抽样在本次 24 步中取到 6–118 轮，实际平均 37.08 轮，对照为每批 37 或 38 轮。按论文主模型的峰值学习率 0.00004 和作者优化器从发布权重重新开始时，两组在原语料验证分片上第 32 轮损失从 **2.205** 升至 **3.823、3.834**。同样数据、两组均将学习率降至 0.000004 后，损失为 **2.294、2.298**，固定数学题末段位移的配对区间跨过零。收窄轮数的效果比这两档学习率带来的共同变化小。[峰值学习率原始记录](huginn-0125_huginn.json) · [低学习率诊断](robustness/huginn_4e-6.json)

## Inkling 固定版的三轮往返减弱，位移的增减随前缀而异

在 Dolly 和 Tülu 3 上各用 384 条指令，每组分别预测 29,152 和 24,989 个参考回答片段。混合与固定组的平均轮数都是 3。两套语料中，混合与固定组的实际参数净改动余弦分别为 **0.477** 和 **0.473**。两组净改动幅度相近，末步欧氏范数均在 11 附近。[实际参数净改动](training.csv)

固定同一道留出 GSM8K 的题面与 `Answer:`，模型连续运行到第 32 轮。下表取第 29–32 轮，距离用较早状态长度归一化。数学题的距离取同一批 16 题，SFT 前缀分别取对应留出集的 16 条指令，并使用模型的聊天模板。

| 续训语料 | GSM8K 相邻轮位移，固定 → 混合 | GSM8K 隔三轮位移，固定 → 混合 | 同语料 SFT 前缀相邻轮位移，固定 → 混合 |
|---|---:|---:|---:|
| Dolly | 64.54% → 16.15% | 11.72% → 13.16% | 16.29% → 40.91% |
| Tülu 3 | 64.84% → 18.22% | 11.69% → 12.30% | 20.94% → 44.53% |

在同一道数学题上先求混合减固定的位移差，再取中位数，Dolly 为 **−37.6 个百分点**（配对 95% 区间 −41.7 至 −32.2），Tülu 3 为 **−38.0 个百分点**（−41.9 至 −28.5）。同语料 SFT 前缀上的差分别为 **+24.4** 和 **+22.0** 个百分点，两项配对区间都在零以上。数学题上减弱三轮节奏与聊天模板下增大相邻轮移动可以同时发生。前缀比较包含题文内容和格式的差异。[逐前缀统计](dynamics.csv)

给模型 48 道留出数学题的参考解答前文后，Dolly 续训的混合组在第 1、5 轮的中间数预测损失比固定组低 **2.050、0.656**，Tülu 3 下低 **3.559、0.898**。第 3 轮两组的中间数预测损失均低于 0.05，配对差区间跨过零。在已经接受过可变轮数训练的 Inkling 可变版上，Tülu 3 的固定和混合对照末段数学题相邻位移约为 **8.61%** 和 **8.67%**，区间跨过零。这里的数字预测用的是参考前文，反映训练轮数变化如何影响各轮的解答读出。[逐轮预测](prediction.csv) · [相邻轮位移](dynamics.csv)

![七个模型在固定数学题前缀上的相邻轮位移，Inkling 固定版分别用两套 SFT 语料。](state_convergence.png)

## 复现

使用项目对应提交的 `vllm-rlt`、xLLM、Parcae 源码和 Transformers 5.24.1，Huginn 还需指定 `seal-rg/recurrent-pretraining` 的 `1ea7220ec7eb42d13e89db0663df254d0bcdc28e` 提交。按以下固定版本准备本地数据文件，每个运行记录保留数据 SHA-256、被选样本及两组实际轮数。变长样本的同一批在两组中补到同一长度，`training.csv` 另列各组实际的填充位置乘轮数，以便核对当轮数跨批调整时产生的计算差异。

| 文件 | 数据版本 |
|---|---|
| WikiText-103 原文训练第一分片与测试分片 | `Salesforce/wikitext@b08601e04326c79dfdd32d625aee71d232d685c3` |
| Dolly JSONL | `databricks/databricks-dolly-15k@bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` |
| Tülu 3 训练第一分片 | `allenai/tulu-3-sft-mixture@b14afda60f1bbebe55d5d2fa1e4df5042f97f8be` |
| Huginn 训练和验证的 `shard_0_of_4096.parquet` | `tomg-group-umd/huginn-dataset@b0054a9f89615d5c526ff94fb11d5d7aae2ec04a` |

```bash
python study/section5_corpus_training.py prepare \
  --wiki-train "$WIKI_TRAIN" --wiki-test "$WIKI_TEST" --dolly "$DOLLY" \
  --tulu "$TULU" --huginn-train "$HUGINN_TRAIN" --huginn-test "$HUGINN_TEST" \
  --corpora "$SELECTION"

python study/section5_corpus_training.py run ouro-1.4b wiki "$WEIGHTS/ouro-1.4b" --corpora "$SELECTION"
python study/section5_corpus_training.py run ouro-2.6b wiki "$WEIGHTS/ouro-2.6b" --corpora "$SELECTION" --steps 24
python study/section5_corpus_training.py run parcae-770m wiki "$WEIGHTS/parcae-770m" --corpora "$SELECTION"
python study/section5_corpus_training.py run dory1.0-4b-bf16 sft "$WEIGHTS/dory1.0-4b-bf16" --corpora "$SELECTION"
python study/section5_corpus_training.py run huginn-0125 huginn "$WEIGHTS/huginn-0125" --corpora "$SELECTION" --steps 24 --huginn-code "$HUGINN_CODE"
python study/section5_corpus_training.py run inkling-2-mini tulu "$WEIGHTS/inkling-2-mini" --corpora "$SELECTION"
python study/section5_corpus_training.py run inkling-2-mini sft "$WEIGHTS/inkling-2-mini" --corpora "$SELECTION"
python study/section5_corpus_training.py run tml-d24-varloop-research tulu "$WEIGHTS/tml-d24-varloop-research" --corpora "$SELECTION"

python study/score_section5_corpus_training.py
```

复查 Huginn 的学习率时，在该行指定 `--huginn-lr 0.000004 --out "$CHECKS"`，使诊断单独写出。
