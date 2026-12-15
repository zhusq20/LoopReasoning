# 复现固定三轮的实验三、五及补充对照

从仓库根目录运行。两个权重目录及环境沿用[实验一和二的准备步骤](../reproduce.md)，文件校验值见 [checkpoints.json](../checkpoints.json)。本次沿用第二轮实验环境与 BF16 运算。数据使用仓库中现成的[自然题划分](../../../bridge_transfer/selection.json)、[查表题标签](../../../review_layers/test_predictions.jsonl.gz)和[分叉题](../../../bridge_fork/pairs.jsonl)。仅重做统计与图时直接运行最后两条命令。推理会替换同名逐题文件，保留旧实验时请先另存。

```bash
export PYTHONPATH="$PWD/study:$PWD/vllm-rlt"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for condition in base post chat; do
  model="$W/inkling-2-mini"
  if [ "$condition" = base ]; then model="$W/inkling-2-mini-base"; fi
  python study/review2_inkling_interventions.py "$condition" "$model"
  python study/review2_inkling_fork.py "$condition" "$model"
  python study/review2_inkling_fork.py "$condition" "$model" --joint-batch
  python study/review2_inkling_interventions.py "$condition" "$model" --suffix
  if [ "$condition" != chat ]; then
    python study/review2_inkling_interventions.py "$condition" "$model" --components
  fi
done
python study/review2_inkling_interventions.py base "$W/inkling-2-mini-base" --suffix --template-path "$W/inkling-2-mini"
python study/score_review2_inkling_interventions.py
python study/plot_review2_inkling_sites.py
```

## 逐题文件

文件名前缀 base 和 post 为两个版本的配对纯文本，chat 为后训练聊天格式，basechat 只用于末轮追加核查。字母编号 0 至 4 分别对应 A 至 E。每个文件名都在本目录下。

| 后缀 | 每个条件的行数 | 内容 |
| --- | ---: | --- |
| bridge_clean.csv | 1,056 | 176 个方向，两种提问，三轮独立读出 |
| bridge.csv | 1,056 | 176 个终答，两个位置，三种恢复条件，两种读出并列 |
| sites_clean.csv | 3,000 | 1,000 个方向，三轮独立读出 |
| sites.csv | 12,000 | 1,000 个方向，四个位置，三轮，替换和对照并列 |
| fork.csv 和 fork_joint.csv | 各 1,104 | 524 个桥接问题和 580 个终答，前缀单独算或同批算 |
| components.csv | 528 | 同一批 176 个终答，第二轮后分开或合并替换，仅两个纯文本版本 |
| suffix.csv | 5,000 | 同一批 1,000 个方向，第三轮后五种位置定义，四个版本和格式组合 |

以 validation.json 结尾的是首批正常前向核查、条件输入和位置的哈希。首批按相同矩阵形状核对输出层全词表分数，另核对实际用于选择的五个字母。分叉的同批核查还要求所有方向的自身消息逐值一致、复制自身后选择的字母和分数差一致。早期 Base 分批文件生成于增加逐值核查字段之前，其自身复制结果保存在逐题文件。评分还检查各条件的行数、唯一键、标签、原始预测、恢复等价性、追加干预与原实验重叠部分的逐行一致性。不同批次下的浮点差异会影响个别题目的结果，请保持命令中的批次设置。
