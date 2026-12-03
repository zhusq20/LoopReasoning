# 第五节先导核对：层、轮、交互各占多少

这三张表用仓库里已有的两份小样本统计表算出，用来说明[第五节计划](../../../SECTION5_LAYER_LOOP_PLAN_zh.md)为什么值得做，不是该计划的实验结果。计算只读 CSV，不加载模型。

```bash
python study/section5_grid_stats.py selftest   # 用合成数据核对统计函数
python study/section5_grid_stats.py prelim     # 重新生成下面三张表
```

## 输入

| 输入表 | 模型当时读到什么 | 每个格子的数 |
|---|---|---|
| [各层注意力熵](../../early_late_loop/summary/2Wiki/model_attention.csv)，另有 [MuSiQue](../../early_late_loop/summary/MuSiQue/model_attention.csv) | 读完四段材料和问题，停在 `Answer:`，不生成答案。2Wiki 2,048 题，MuSiQue 1,249 题 | 该次层执行的归一化注意力熵，对注意力头、位置和题目平均。数值越小越集中 |
| [各层相对上一轮的移动](../../natural_profile/layers.csv) | 48 道 GSM8K 原题，各模型自己写回答后逐字重放，取全部生成位置 | 同一共享层本轮输出与上一轮输出的距离，除以上一轮输出的长度，取对数 |

## 三张表

| 文件 | 每行是什么 | 列的含义 |
|---|---|---|
| [shares.csv](shares.csv) | 一份权重、一项测量、一个统计范围 | `layer`、`loop`、`interaction` 是把“轮 × 层”的表内差异拆成的三个份额，相加为 1。`loops`、`layers` 是参与拆分的轮数和层数 |
| [loop_profile_correlations.csv](loop_profile_correlations.csv) | 一份权重、一种轮次配对 | 把每一轮的 L 个层的注意力熵看成一条曲线，`mean`、`min`、`max` 是所列轮次两两之间相关系数的均值和范围 |
| [plain_reference_correlations.csv](plain_reference_correlations.csv) | 一份循环权重、一份普通参照、一种比较 | 循环权重的曲线与普通模型整个深度的曲线按相对深度对齐后的相关系数。循环权重只取循环内的层 |

`data` 列写明题库、题数，以及该行属于发布权重还是 IFM 权重。IFM 权重只作次要结果。普通参照只有 IFM 的 D112 和 D28，它们按顺序切成 4 段后参与同样的拆分。

## 读这些表时的限制

- 注意力和状态移动来自两批不同的文字，样本都偏小。
- 两项都是描述性测量，没有干预。
- Huginn-0125 每轮只有 4 层，Parcae-770M 每轮 6 层，轮与轮之间的相关由很少的点算出。
- Dory 只有 2 轮，去掉第 1 轮后无法拆分；它在参考轮数内只有一次状态更新，状态移动一项只列出延长到 8 轮的结果。
- 与普通模型的比较只有 IFM 参照，且只有注意力一项。
