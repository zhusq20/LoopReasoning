# 复算输入、模型测量和统计

以下命令从仓库根目录运行。设置 `SRC` 为原始题库的目录，`CK` 为 IFM 发布权重的父目录，`XLLM` 为已编译的 xLLM 源码目录。主实验沿用项目已核验的 xLLM 提交 `755c7b3a91081fe0f83500eabd53bd2490b8b745` 和稠密 PyTorch 注意力。在 GPU 上逐题计算，BF16 主实验允许 TF32，FP32 复核关闭 TF32。相同模型、输入、精度、分片的程序可从已完成的题继续。测不同模型的任务可在不同 GPU 上并行。[IFM 加载环境](../ifm_loop_vs_depth/README.md)

## 还原题目和四选一候选

将以下发布文件放到 `SRC`，以表中运行名保存。构建程序对四份原始文件和仓库内的冻结题号清单核对 SHA-256。2Wiki 评测题采用冻结段落的顺序，按题号连接官方实体 ID，再查发布的别名和 demonym。训练题取自附有 ID 的官方训练文件。MuSiQue 使用发布的 answerable 版本。

| 运行名 | 来源 |
|---|---|
| wiki-dev.parquet | [冻结版本的 2Wiki 开发文件](https://huggingface.co/datasets/xanhho/2WikiMultihopQA/blob/612bc5039a457880d9e7d84c3b0a4cf154b70e4f/dev.parquet) |
| wiki-ids.zip | [2Wiki 作者发布的 4 月修订版，含题目和别名](https://dl.dropboxusercontent.com/s/ms2m13252h6xubs/data_ids_april7.zip) |
| musique-dev.jsonl | [MuSiQue 开发文件](https://huggingface.co/datasets/bdsaglam/musique/blob/22873a405dd809893b22ada0b499299fb612d2df/musique_ans_v1.0_dev.jsonl) |
| musique-train.jsonl | [MuSiQue 训练文件](https://huggingface.co/datasets/bdsaglam/musique/blob/22873a405dd809893b22ada0b499299fb612d2df/musique_ans_v1.0_train.jsonl) |

```bash
RESULT=study/results/early_late_loop
python study/early_late_inputs.py "$SRC" "$RESULT/inputs"
python study/early_late_candidates.py "$RESULT/inputs"
```

候选提取使用 spaCy 3.7 系列和冻结的英语实体识别模型。正例与官方别名对应，干扰项从同题材料中识别，同类型的候选数量不足时该目标留空。按规范化题文、桥接实体和支持标题先排除评测重合，再取开发、调参、训练集。三个集合各从两个题库等额取题。正则强度候选为 0.001、0.01、0.1、1.0，各层用同一批训练及调参样本，按留出对数损失选取。[实体识别权重](https://huggingface.co/spacy/en_core_web_sm/tree/8fb6f8155286360bf5486fe399e2738d1df7ded2)

## IFM 主比较

```bash
export PYTHONPATH="$XLLM:${PYTHONPATH:-}"
for m in ouro d112; do
    python study/early_late_ifm.py "$m" "$CK" pilot trace
done
for m in ouro d112; do
    python study/early_late_ifm.py "$m" "$CK" pilot audit
    for split in eval train validation; do
        python study/early_late_ifm.py "$m" "$CK" "$split" trace
    done
    python study/early_late_ifm.py "$m" "$CK" eval trace --fp32
    for variant in reverse no_question; do
        for dataset in 2Wiki MuSiQue; do
            python study/early_late_ifm.py "$m" "$CK" eval trace --variant "$variant" --dataset "$dataset"
        done
    done
done
for m in ouro d112; do
    python study/early_late_intervene.py "$m" "$CK"
    python study/early_late_intervene.py "$m" "$CK" --fp32
    for dataset in 2Wiki MuSiQue GSM8K; do
        python study/early_late_answers.py "$m" "$CK" --dataset "$dataset"
    done
    python study/early_late_reference.py "$m" "$CK/$m"
    python study/early_late_probes.py "$m" "$CK" --control reverse no_question
done
```

跨模型等长度剂量依赖另一份模型同题的正常轨迹，先完成两份正常轨迹。FP32 对同一预定子集独立计算 FP32 正常轨迹及剂量。主模型的正常答案和干预答案均在每个新位置重算前缀。原始记录中的 `tokens` 包括触发停止的片段，计算正文时按 `stop` 区分停止符、换行和 32 个新增片段的上限。

## 其余权重及汇总

IFM D28 使用与主对相同的入口，每 7 层一个测点，完整生成取第 28 层。其余 IFM 变体和七份发布循环权重使用下列命令。环境中另需项目对应提交的 vLLM-RLT、Parcae 和 Inkling Transformers 实现。`MODEL` 为覆盖表内的模型名，`WEIGHTS` 为该权重的本地目录。每份外部权重的实际发布版本和已核对的文件哈希已归档。[发布权重校验记录](released_revisions.json) · [适配器及可变状态定义](../../early_late_families.py)

IFM 组、原版大小 Ouro、Huginn-0125 和 Parcae 使用基础预训练权重。两种 Inkling 和 Dory 使用经过后训练的成品。延长运行时，原版 Ouro-1.4B 的 8 轮在早期预训练出现过，2.6B 扩出后使用 4 轮。固定版 Inkling 的 6 轮、可变版的 10 轮均超过对应训练范围。Dory 的 4 轮属于其训练范围。Huginn 和 Parcae 训练时随机抽轮数，32 和 8 为平均值，现有材料没有逐批训练深度记录。IFM 的延长测量单列在发布配置的 4 轮或 8 轮以外。[权重与基础或后训练说明](../../KV_ROUNDS_zh.md) · [训练轮数依据](../loop_period_models/README.md)

```bash
python study/early_late_extended.py "$MODEL" "$WEIGHTS" eval trace
python study/early_late_extended.py "$MODEL" "$WEIGHTS" eval suite
python study/early_late_extended.py "$MODEL" "$WEIGHTS" eval precision --fp32
python study/early_late_reference.py "$MODEL" "$WEIGHTS"
python study/early_late_positions.py "$MODEL" "$WEIGHTS"
python study/early_late_probes.py "$MODEL" "$CK" --weight-path "$WEIGHTS" --control reverse no_question
```

```bash
python study/early_late_report.py calibration
for dataset in 2Wiki MuSiQue GSM8K; do
    python study/score_early_late.py "$dataset"
    python study/early_late_report.py answers "$dataset"
    python study/early_late_cross_models.py "$dataset" --complete-models
done
for dataset in 2Wiki MuSiQue; do
    python study/score_early_late.py "$dataset" --intervention
    python study/early_late_report.py probes "$dataset"
    python study/early_late_controls.py "$dataset"
    python study/early_late_report.py figures "$dataset"
    python study/early_late_figures.py "$dataset"
done
python study/early_late_pair_checks.py
python study/early_late_refresh.py
```

`--complete-models` 只汇总已覆盖该题库全部预定题目的模型。逐题大数组用于训练、反序和移除问题的复核，本机部分中间数组通过工作目录中的链接保存在节点 SSD。每个完整拆分同时压缩到工作区的 `feature_archives/`，附 SHA-256 校验文件。归档保留从实验目录起算的相对路径，使用 `tar --zstd -xf 对应归档.tar.zst` 可在新的空目录恢复。最终留出预测和统计表单独保存。

`early_late_audit.py` 接收一份 JSON，其中键为覆盖表中的模型名，值为对应的 `tokenizer.json` 路径。它用冻结原文重新分词，逐题核对全文和答案片段编号，再从各干预臂的两个实际分数重算损失。几何表的计时是单题在当前并发环境中的耗时，显存列是进程内测得的峰值分配量。注意力熵以该头能看到的输入位置归一，有句首特殊符的模型保留该键，排除仅有一个可见键的行。整段文字位置的位移另行排除句首特殊符。[冻结输入校验](inputs/SHA256SUMS) · [逐题计分与原样写回核验](summary/causal_audit.csv)

读出训练特征可以用 `early_late_extended.py "$MODEL" "$WEIGHTS" eval features` 单独提前提取，训练和正式测量复用同一份逐题记录。IFM Ouro 的常用 4 轮到 8 轮用 `early_late_extended.py ouro "$CK/ouro" eval extended`。报告程序可加 `--watch 240`，在计算继续期间更新覆盖，并在一个模型完成对应题库后重新汇总。各题库的 `model_rounds.csv` 区分初始化至第一轮和以后各步，`model_attention.csv` 给出实际执行层、物理层、全局或局部注意力及其窗口。[各权重状态](STATUS.md)


## 核对全部短答和读出对照

在同一推理环境中，把上文独立分词核验用的模型到分词器路径映射传给短答核验程序。它逐题重新解码每个正常深度和干预条件的生成编号，按冻结题目的标准答案、别名或数值重新计分。输出包含每个模型、每个题库的题数和实际核验的回答数。[重新解码与评分的计数](summary/short_answer_audit.csv)

```bash
python study/early_late_audit.py "$TOKENIZER_PATHS_JSON" --answers
```

使用有 NumPy 和 Matplotlib 的统计环境，重新运行下列命令即可得到各测点的完整短答、四种读出目标在四个条件下的变化，以及同题上读出和短答怎样一起改变。最后一步核对题号、全部深度和干预臂、原始四选一分数、测试标签、样本数和逐层正确数，再写出汇总和 2Wiki 末轮图。

```bash
for ds in 2Wiki MuSiQue GSM8K; do
    python study/early_late_behavior_stats.py "$ds"
done
PYTHONPATH=study python - <<'PROBES'
from early_late_coverage import MODELS
from early_late_report import probes
for ds in ("2Wiki", "MuSiQue"):
    probes(ds, MODELS, "model_readout")
PROBES
python study/early_late_outcomes.py
```

Huginn-0125 和可变版 Inkling 的完整短答各另存一份含 4,616 道题的无损归档。每份均已解包并与逐题文件逐字节核对。在 `feature_archives/` 内可用 `sha256sum -c` 核验同名的 `.sha256` 文件，在另一个空目录使用 `tar -I zstd -xf 归档绝对路径` 恢复 `eval/模型名/answers/`。[Huginn-0125 校验值](feature_archives/eval-huginn-0125-answers.tar.zst.sha256) · [可变版 Inkling 校验值](feature_archives/eval-tml-d24-varloop-research-answers.tar.zst.sha256)
