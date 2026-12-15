# VarLoop 自生成解题过程的逐位置测量

## 模型看到什么

沿用[直接报数实验](../varloop3/numeric_cases.csv)的 714 道 GSM8K 和 SVAMP 原题。每题只输入英文题面和 `Solve the problem step by step.`，不提供参考解法、正确数值或示例。模型自己写解题过程。token 是模型一次处理的文字片段，可以短至一个数字或一个词的一部分。

使用发布版 `tml-d24-varloop-research`，版本 `657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2`，默认三轮。每个位置都让第三轮在整个词表中选出概率最高的 token，加入已有文字。各轮分别保存历史缓存，不使用推测解码。每题至多发出 768 个 token，生成上限包括模型发出的格式标记和停止符。

- **主实验**使用发布版默认聊天模板，thinking effort 为 0.9。保留模型生成的草稿和正式解答，直到整次生成的停止符 `<|content_model_end_sampling|>`。根据模型写出的 `<|content_thinking|>` 和 `<|content_text|>` 分段。
- **单段对照**沿用[给定参考解法时的提示](../../token_positions.py)，thinking effort 为 0，预先给出正文开头的格式标记，让模型自行续写。遇到第一条消息的结束符即停。部分输出带有起草措辞，不能保证每条消息都是整理后的答案。这一组独立计数。两组在模板和停止方式上都有区别。

## 怎样比较相邻两轮

保存实际发出的 token 编号。逐题重新读入题目和模型自己写出的文字，使用因果掩码。比较同一位置的三次读出时，各轮看到的文字都截至上一个 token。每一轮都通过模型原有的输出层，取整个词表中概率最高的 token 作为首选。第一轮和第二轮的首选只用于比较。输入沿用实际生成的文字，后续位置不受较浅轮次的不同选择影响。

一次比较只看相邻两轮。用首选的概率判断模型是否更有把握，用整个词表分布的熵判断预测是否更集中。表内三类互斥，相加等于该组输出的 token 数。

| 分类 | 判据 |
|---|---|
| 精化已有预测 | 首选编号不变，首选概率严格上升，词表熵严格下降 |
| 改变预测 | 首选编号改变 |
| 其余 | 首选编号不变，概率和熵未同时满足精化条件 |

主表分母为自然结束的回答中全部内容位置，含文字、数字、标点、空格及换行，不含提示、分段标记和停止符。两次相邻轮比较使用相同位置。每个位置权重相等，长回答占比更大。另给每题先算比例再等权平均的结果。按题有放回重抽 5,000 次，每次保留题内所有位置和两次比较，报告 2.5% 和 97.5% 分位数。区间只反映题目抽样波动。

本实验不拿实际写出的 token 当标准答案。相邻轮精化无须第三轮也保留同一首选。首选改变可能涉及措辞、标点或数字，也可能从正确改为错误。仅凭这些计数不能判断推理是否取得进展。

## 文件和复算

主实验位于 [native/](native/)，单段对照位于本目录。两组各有下列文件。

- `run.json` 与 `replay.json` 记录生成和重算配置。生成采用增量缓存，重算使用整段因果前向。重算时核验发布文件的 SHA-256，并在两条输入的三个深度逐一核对适配器与原模型的输出分数。
- `generations.jsonl.gz` 每题一行，含提示、原始输入与输出编号、文字、终止标记及供核对的正确数值。正确数值未加入提示。末尾停止符保留在编号中。达到长度上限时 `stop` 为空。
- `readouts.jsonl.gz` 按题号关联。每个输出位置依次记录一、二、三轮的首选编号、首选概率、词表熵（nat）、前两名分数差及实际输出 token 的概率。保留格式标记和停止位置，汇总时剔除。
- `questions.csv` 按题和轮次记录计数。`summary.csv` 中 `complete` 为自然结束，`all` 含截断，`paired_264` 为与先前参考解法实验重合的题中自然结束的部分。`matched` 只算重算第三轮首选与生成时一致的位置，`untied` 排除任一轮最高分并列的位置。分数并列时首选采用 argmax 的首个最大值。`prob_up_same` 放宽了熵条件。`refined_1pp` 和 `refined_5pp` 要求精化时首选概率至少提高 1 和 5 个百分点。`intervals.csv` 以百分数报告比例，以百分点报告两次比例之差。

在仓库根目录运行，复算汇总只需 Python 和 NumPy。

```bash
D=study/results/varloop_free
python study/score_varloop_free.py --out "$D/native"
python study/score_varloop_free.py --out "$D"
```

重新生成需要[实验环境](../inkling_direct/reproduce.md)和发布权重。WEIGHTS 指向权重目录，使用一块空闲的 L20X。命令将新结果写入独立目录。增量解码和批量重算的数值精度及批次形状可能造成首选差异。

```bash
export PYTHONPATH="$PWD/study:$PWD/vllm-rlt:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
D=$(mktemp -d)
python study/varloop_free.py "$WEIGHTS" --native --out "$D/native"
python study/varloop_free.py "$WEIGHTS" --out "$D"
for run in "$D/native" "$D"; do
    python study/read_varloop_free.py "$WEIGHTS" --out "$run"
    python study/score_varloop_free.py --out "$run"
done
```
