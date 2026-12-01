# 模型自己写回答时，平均隐藏状态从第 1 轮到第 32 轮怎样移动？

每个模型回答同样的 48 道数学题，每道题生成一条回答。模型每次要写下一个 token（一次生成的文字单位）时，内部会连续计算若干轮。每幅图只画一个模型，每个点代表某一轮结束时的平均隐藏状态。连线依序经过全部 32 个点。

![七个模型从第 1 到第 32 轮的平均状态，每题权重相同](results/natural_profile/mean_trajectories/mean_all.png)

[逐模型放大图册，标出每一轮和每一步的方向与大小](results/natural_profile/mean_trajectories/all_transitions.pdf) · [放大实际生成所用的轮次](results/natural_profile/mean_trajectories/mean_native.png) · [每一轮的二维坐标和完整向量位移](results/natural_profile/mean_trajectories/loop_coordinates.csv)

## 每一轮怎样平均？

1. **在一条回答内，每个生成的 token 位置等权。** 例如，第 3 轮的回答平均状态，是把写每个 token 前第 3 轮结束时的隐藏向量逐项相加，再除以该回答实际生成的 token 数。题目只提供上下文。回答里出现的数字、普通词、标点、空格和停止符都计入。提前停止的回答计入全部输出，达到长度上限的回答只覆盖前 128 个生成 token。
2. **在一个模型内，48 条回答各占 1/48。** 将上一步得到的 48 个向量逐项平均，得到该模型第 3 轮的一个点。第一轮到第三十二轮都使用同一批题、同一批生成位置和同样的权重。这样回答的是“随机抽一道题，模型在这条回答上的平均状态怎样逐轮变化”。
3. **把每个模型的 32 个平均状态画在同一张平面上。** 两次平均都在原始向量上进行。随后用主成分分析（PCA）从 32 个平均状态中找出两条最能呈现轮间差异的方向，作为横轴 PC1 和纵轴 PC2。轴名后的百分比说明各自保留了多少轮间差异。每个模型单独确定坐标方向。比较不同模型的移动大小，可读图册中按前一轮向量长度折算的百分比。

绿色实线覆盖模型原回答每次生成一个 token 所用的轮数，橙色虚线表示让同一位置继续计算的额外轮次。为使 32 个点来自同一次连续计算，**所有点均用模型自己写出的原回答重新计算**，每个位置只能看到当时已有的文字。各模型在正常轮数内，重算与原始逐 token 生成时排名第一的 token 有 96.4%–99.9% 一致。[生成与重算的逐模型核对](NATURAL_PROFILE_zh.md#复核和边界)

## 各个 token 从哪里出发，最后到哪里？平均位置每轮怎样移动？

![全部生成 token 的第 1 轮与第 32 轮，以及每一轮的按题平均位置](results/natural_profile/mean_trajectories/movement_pca/trajectory.png)

浅蓝空心圆和浅橙叉号分别画出每个 token 位置的第 1 轮和第 32 轮。深色线上有 32 个点，每个点是一轮的平均位置。第 32 轮是本次观察的终点，模型实际生成使用的轮数写在各小图标题处。只画首尾两轮的浅色点，七个模型合计已有 81,432 个标记；把中间 30 轮也叠上去会盖住主线。当平均位置挤在很小的范围内时，总图在空白角落放大同一条深色轨迹。放大图册另将轨迹分成四段，每个轮号都标在对应点旁。[放大七个模型的平均轨迹](results/natural_profile/mean_trajectories/movement_pca/trajectory_zoom.png) · [逐模型、逐轮号放大图册](results/natural_profile/mean_trajectories/movement_pca/all_rounds.pdf)

这组图沿用参考图对单个位置的处理。先把该 token 位置的 32 个向量都除以它第 1 轮向量的长度，再逐项减去它自身的 32 轮平均向量。这样既保留移动的方向，也能用各自的起始长度衡量移动的大小。随后，每个模型用**全部生成位置的全部 32 轮**确定两条 PCA 坐标轴。确定坐标轴和计算深色点时，都先给同一回答内的各 token 相同权重，再给 48 条回答相同权重。浅色点则每个位置各画一次。轴名后的百分比表示该轴保留了这些位置的轮间变化方差。各模型单独拟合。同一模型的全图与放大图沿用相同的坐标轴和单位，每幅放大图只调整显示范围。

上文第一张图对原始状态求平均，再用 32 个平均状态确定坐标轴。这一张的坐标轴还反映每个 token 各自的移动，因此两张图的形状和轴上的百分比可以不同。[逐轮平均坐标与两轴解释比例](results/natural_profile/mean_trajectories/movement_pca/mean_by_round.csv) · [每个 token 的 32 轮投影坐标](results/natural_profile/mean_trajectories/movement_pca/coordinates/)

## 回答长短对平均轨迹影响多大？

把所有生成位置直接放在一起平均，相当于按每条回答的 token 数分配权重。Huginn 最短的回答只有 2 个 token，最长的有 128 个。直接平均会让后一条回答的权重达到前一条的 64 倍。下图把两种算法画在完全相同的两条坐标轴上。

![每道题等权与每个生成 token 等权的轨迹叠图](results/natural_profile/mean_trajectories/mean_weighting.png)

表中“两种平均最远相差”取 32 轮中最大的同轮差距，在完整维度上用两个平均状态之间的距离除以该轮按题平均的状态长度。“两轴保留的轮间差异”只针对 32 个平均点。

| 模型（点击看全部轮号） | 每条回答的 token 数，最少–最多 | 48 条回答的总 token 数 | 实际生成轮数 | 两轴保留的轮间差异 | 两种平均最远相差（轮数） |
|---|---|---|---|---|---|
| [Ouro-1.4B](results/natural_profile/mean_trajectories/models/ouro-1.4b.png) | 68–128 | 5,848 | 4 | 90.0% | 2.13%（第 4 轮） |
| [Ouro-2.6B](results/natural_profile/mean_trajectories/models/ouro-2.6b.png) | 78–128 | 5,997 | 4 | 95.2% | 1.28%（第 11 轮） |
| [Huginn](results/natural_profile/mean_trajectories/models/huginn-0125.png) | 2–128 | 4,655 | 32 | 77.7% | 28.55%（第 6 轮） |
| [Parcae](results/natural_profile/mean_trajectories/models/parcae-770m.png) | 128 | 6,144 | 8 | 99.7% | 0%（逐轮重合） |
| [Dory](results/natural_profile/mean_trajectories/models/dory1.0-4b-bf16.png) | 128 | 6,144 | 2 | 93.2% | 0%（逐轮重合） |
| [Inkling 固定版](results/natural_profile/mean_trajectories/models/inkling-2-mini.png) | 82–128 | 5,992 | 3 | 94.3% | 0.38%（第 27 轮） |
| [Inkling varloop](results/natural_profile/mean_trajectories/models/tml-d24-varloop-research.png) | 93–128 | 5,936 | 5 | 96.0% | 0.38%（第 2 轮） |

Huginn 受回答长短的影响最大。第 6 轮，两种平均状态之间的距离达到按题平均状态长度的 28.5%。另外六个模型逐轮差距最多为 2.13%。Parcae 和 Dory 的所有回答都达到 128 个 token，两种算法在每一轮给出相同结果。

## 平均状态移动很小，单个 token 位置也移动很小吗？

一个位置往某个方向移动，另一个位置往相反方向移动，两者可能在平均后抵消。图册每个模型的第二页逐格画出 31 次更新，格内箭头显示投影方向，格下的百分比用**完整平均向量的移动距离除以前一轮平均向量的长度**。要判断有多少位置在后几轮确实趋稳，可另查每个位置的实际移动幅度与换词率。[按位置统计的逐轮分布和换词率](NATURAL_PROFILE_zh.md#延长至相同的-32-轮状态稳定以后还在做什么)

Parcae 在实际生成所用的 8 轮内，平均状态在第 1→2 轮移动了 34.6%，第 7→8 轮只移动了 0.39%。固定版 Inkling 在实际使用的 3 轮内，第 1→2 轮移动 25.5%，第 2→3 轮移动 105.8%。这两条轨迹显示，早期移动大、随后移动小的形状取决于模型。

## 数据与复算

[各模型回答长度、坐标轴解释比例与两种权重的差距](results/natural_profile/mean_trajectories/coverage.csv) · [按题保留的完整维度平均向量](results/natural_profile/mean_trajectories/requests/) · [提取各题逐轮状态](mean_loop_states.py) · [统计与制图](plot_mean_loop_states.py)

在原实验环境中，对每个模型运行 `python study/mean_loop_states.py MODEL --weights PATH`，随后运行 `OPENBLAS_NUM_THREADS=2 python study/plot_mean_loop_states.py`。每个模型的压缩文件中，`mean[q, r]` 是第 q 条回答在第 r+1 轮的平均向量（两轴从 0 编号），`qid` 与 `tokens` 是对应的题号和实际生成的 token 数。[模型环境与权重](README.md)

复现带起点和终点散点的版本时，在提取命令后加 `--states-dir CACHE`，保存每个位置的完整向量。再对各模型运行 `python study/fit_movement_pca.py MODEL --raw-dir CACHE`，最后运行 `python study/plot_movement_pca.py`。投影文件中的 `qid` 和 `tokens` 记录每条回答的题号与生成长度，`xy` 按回答顺序和回答内的 token 顺序排列，形状为“全部 token 位置 × 32 轮 × 两个坐标”。
