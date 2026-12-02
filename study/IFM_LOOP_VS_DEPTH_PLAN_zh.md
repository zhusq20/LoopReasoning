# 同样经过 112 层，重复使用 28 层和使用 112 个独立层，解两跳题有什么不同？

第五节的等深架构参照。七份权重在真实回答上的逐轮逐层分析见[跨轮分工计划](EARLY_LATE_LOOP_ROLES_PLAN_zh.md)。本项对照记录于 2026 年 12 月 2 日，已完成。[实验结果与逐题记录](results/ifm_loop_vs_depth/README.md)

**主问题。** 模型需要先想起一个事实，再用它回答第二个问题。把同一组层运行四次，与依次运行四组独立学习的层相比，哪一种更有利于答对这种题？我们让三个公开模型在同一道题上各答两次。一次只给原题，一次额外告诉它第一步的事实。如果模型之间的成绩差距随这条提示而变化，就能比单看总分更具体地解释计算深度用在了哪里。

## 1. 三份权重，两种公平比较

| IFM 发布的权重 | 每个文字位置执行的层 | 实际经过的层数 | 常驻参数量（含词表） | 比较用途 |
|---|---|---:|---:|---|
| [Dense Ouro 336B](https://huggingface.co/IFM/LoopedLM-P1-dense-ouro-336b) | 同一组 28 层连续运行四次 | 112 | 14.97 亿 | 循环模型 |
| [Dense D112 336B](https://huggingface.co/IFM/LoopedLM-P1-dense-d112-336b) | 112 个独立层各运行一次 | 112 | 36.77 亿 | 主对照，与循环模型经过相同层数 |
| [Dense D28 336B](https://huggingface.co/IFM/LoopedLM-P1-dense-d28-336b) | 28 个独立层各运行一次 | 28 | 14.97 亿 | 参照，两种加深方式都与它比较 |

三者的隐藏宽度都是 1,536，前馈层宽度都是 4,352，分词器、预训练语料配方、训练步数和学习率安排相同。336B 指每份权重训练时读过约 3,355 亿个 token。一个 token 是模型一次处理的文字片段，可以短到一个数字或一个词的一部分。每种架构只有一个公开训练种子。等深比较匹配的是前向执行的层数；两份权重能容纳的独立参数量不同，训练时重新计算中间结果的设置也有差别。[官方训练配方](https://github.com/ifm-ai/xllm-loop/blob/755c7b3a91081fe0f83500eabd53bd2490b8b745/xllm/paper_part1/recipes.py)

三份权重都按各自训练时的完整深度作答。D28 是独立预训练的浅模型。用它作参照，可以衡量采用更深架构后整题成绩的变化，避免用未经校准的中间层输出衡量浅层能力。

## 2. 同一题具体怎么问、怎么算对

使用仓库已固定的 [MQuAKE 两跳题单](data/natural_chains.jsonl)。例如第 495 题问“张柏芝出生在哪个洲？”，五个选项中正确的是亚洲。原题直接问这个问题；给提示版先告诉模型“张柏芝出生于英属香港”，再逐字呈现同一问题和同一组选项。实际运行使用题单内的英文原文。这个例子也说明了测量边界：即使没有提示，模型有时也可能直接记得答案。两种问法衡量的是**给出第一步事实对答题的帮助**。

| 题单字段 `arm` | 模型读到的文字 | 每个模型评几题 |
|---|---|---:|
| `composed` | 原题、五个选项、作答提示 `Answer:` | 256 |
| `bridge_given` | 题单给定的第一步事实，再接相同原题、选项和作答提示 | 256 |

题单共 1,024 行，本实验取上表的 512 行。按 `case_id` 配对两种问法，按 `group` 识别原题设计中的 128 对相关事实链，每组含两道题。不同问法各有自己的行号 `id`。直接读取保存好的 `prompt`，保留选项顺序，使用数据集当时的参考答案。[题单构造](natural_chains.py)

模型读到 `Answer:` 就停住，预测下一个文字片段。取 A 至 E 五个候选字母中概率最高的一个，一次前向即得到选择，无需抽样或生成解题过程。使用分词器分别编码题文和“题文加空格加字母”，确认每个候选都恰好新增一个不同的片段。`gold` 从 0 起计，0 对应 A。每个模型输出 512 条记录，三份共 1,536 条；逐题统计的分母始终是 256 道独立编号的原题。

## 3. 主结果怎么看

**先报六个原始成绩。** 用一张表，每个模型一行，两列分别填“只给原题答对几题 / 256”和“给出第一步事实答对几题 / 256”。第三列报告提示带来的准确率变化。五选一的均匀猜测水平是 20%。同时列出每组预测 A 至 E 的次数，以便识别是否某个模型倾向固定选一个字母。

**再算一个主比较。** 先算 Ouro 比 D112 在原题上多答对多少个百分点，再减去它在给提示版上多答对的百分点。正值表示循环版的相对表现更偏向需要自己完成两步的问法。假如它在原题上领先 6 个百分点，在给提示版上领先 1 个百分点，主比较就是 +5 个百分点。解读时回到两列绝对成绩：假如它在原题上持平、只在给提示版上落后，同样可能算出正值，此时应写“对提示的利用不同”。提示会改变措辞和输入长度，单凭这项结果无法确认模型在内部按顺序执行了两步。

**用 D28 判断这份差距从哪里来。** 分别报告 Ouro 减 D28、D112 减 D28 在两种问法上的成绩变化。若两个深模型都比 D28 更能改善原题，且改善幅度接近，数据就支持两种增加深度的方式都有帮助。若两者的区间较宽，则报告当前题量容许的差距。不要用不显著的差异宣称二者等效。

所有差值都在同题上计算。每次从 128 个 `group` 有放回抽取 128 组，同时保留组内两道题、三份模型和两种问法。预设随机种子 20261202，重抽 10,000 次，以第 2.5 和 97.5 百分位报告 95% 区间。该区间体现这批题的抽样差异。结论首先适用于这三份发布权重。

## 4. 在另一台服务器上执行

**带走的文件。** 从本仓库根目录复制本计划和 `study/data/natural_chains.jsonl`，保留相对目录即可。题单已经包含完整题文、选项、参考答案和配对编号。服务器上先核对文件。

```bash
sha256sum study/data/natural_chains.jsonl
# 7f8d967650e0544e709fab8300c361d77ee20f8a063cfa6b9f77afe17cea537d
```

**环境与权重。** IFM 提供原生 xLLM 格式的 BF16 权重。三套下载文件合计约 13.4 GB，另给运行环境和缓存留空间。一张兼容的 CUDA GPU 可依次运行三份权重。官方核验过的环境是 Python 3.12、PyTorch 2.11.0+cu128 和 FlashAttention 3.0.0。按固定提交的安装说明配置 xLLM 及注意力后端，再运行下面的命令。若采用本项目以普通 PyTorch 计算稠密注意力的已有环境，三份权重统一使用该后端，并随结果记录。[固定版本安装说明](https://github.com/ifm-ai/xllm-loop/blob/755c7b3a91081fe0f83500eabd53bd2490b8b745/README.md#installation) · [项目已有环境与前向核对](REAL_LOOP_PATHS_zh.md)

```bash
git clone https://github.com/ifm-ai/xllm-loop.git xllm-loop
git -C xllm-loop checkout 755c7b3a91081fe0f83500eabd53bd2490b8b745
# 按上述链接在当前 Python 环境安装该检出版本。
mkdir -p checkpoints
hf download IFM/LoopedLM-P1-dense-ouro-336b --revision e87db19b5e9d5bc188ca2230e0299f260ba579ee --local-dir checkpoints/ouro
hf download IFM/LoopedLM-P1-dense-d112-336b --revision 6792a315287b01127b9b6d509a66cdd6bb06f939 --local-dir checkpoints/d112
hf download IFM/LoopedLM-P1-dense-d28-336b --revision 0ae1ce772b7126a31de22f1daab6ee12aac8ae99 --local-dir checkpoints/d28
```

**推理步骤。** 使用 `xllm.paper_part1.native_inference.load_native_model`，它会核验文件清单并载入模型和分词器。下面是单题评分的参考实现，放在循环中即可用于三个模型。正式运行时对每个模型只加载一次。已有项目脚本中的 `exams` 可参考其字母编码；该脚本的训练入口针对另一份八轮权重，本实验直接调用完整模型前向。[官方加载器](https://github.com/ifm-ai/xllm-loop/blob/755c7b3a91081fe0f83500eabd53bd2490b8b745/xllm/paper_part1/native_inference.py) · [项目现有五选一评分](pretraining_depth_window.py)

```python
import torch

@torch.inference_mode()
def score_question(model, tokenizer, row):
    prompt = row["prompt"]
    ids = tokenizer.encode(prompt, bos=True, eos=False)
    letters = []
    for letter in "ABCDE":
        joined = tokenizer.encode(prompt + " " + letter, bos=True, eos=False)
        assert joined[:-1] == ids
        letters.append(joined[-1])
    assert len(set(letters)) == 5
    tokens = torch.tensor([ids], device=next(model.parameters()).device)
    logits = model(tokens, multi_segments=False)[0]
    scores = logits[0, -1, letters].float().cpu()
    return scores.argmax().item(), scores.tolist()
```

先用同一 `group` 的两道题、两种问法检查评分和结果配对，再跑全量。保存每条记录的模型名、`case_id`、`group`、`arm`、`id`、`gold`、预测编号和五个字母的原始分数。若改用批量推理，取每题最后一个真实位置的输出，先与单题结果核对。

**带回的结果。** 建议在独立目录中保留逐题记录、六个原始成绩、主比较和相对 D28 的差值及区间，并记录权重版本、xLLM 提交、GPU、软件版本和注意力后端。汇总前核对每个 `case_id` 在三份模型和两种问法上恰有六条记录，两种问法的选项及参考答案完全一致。

本计划对应完整深度下的首次比较。若之后要定位差异出现在哪个深度，可以另测已执行 28、56、84、112 层时的信息，并在独立题目上校准中间层的读出。第一张主表只用三个模型正常作答的结果。
