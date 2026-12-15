# 预训练循环语言模型的归纳偏置与逐轮计算

ICML 2027 论文主线

**Dory 提示审计补注。** 新增 fact chain 使用官方关闭思考模板的原有结尾；旧数学直接作答、参考解法和短答干预在模板后另加过换行。旧统计保留为该提示条件下的结果，有无换行复测与各实验的适用范围见 [提示和读出审计](study/DORY_PROMPT_AUDIT_zh.md)。自然思考、纯文本轮×层分析和服务实验的提示路径另行核对，不能与这处换行混为一谈。

在已经读到的文字上再算一轮，模型会推进一步推理，还是重新衡量已有的答案？本文研究预训练循环语言模型的**归纳偏置**（inductive bias），即同一组共享层在许多新题上反复表现出的计算倾向。**额外轮数偶尔能推进多跳推理，但“一轮多推一跳”没有成为这些模型的一般规律。浅轮对隐藏状态的改动通常较大，多数时候保留或重新排列已有的下一词候选，少数改选足以改变后续解法。晚轮通常较少换词，保留首选时有些预测变得更确定，有些几乎不动。在常用轮数的末段，整题成绩的净收益也可能已经很小。** 深轮状态仍持续移动的模型上也能观察到选词趋稳。第五节沿层和轮两个方向追踪证据与答案何时可辨，并与等深的普通 Transformer 比较。

智谱在 GLM-5.4 的 750B 基座上让中间 28 层运行两轮。在另做的 30B 同构模型对照中，参数量相同，循环版多用约 10% 的总训练计算量。监督微调后，循环版在 GPQA-Diamond、MMLU-Pro 等评测上得分提高，平均输出长度缩短约 10% 至 14%，缩短的主要是作答前写出的思维链（chain of thought，CoT）。智谱也报告旗舰模型在长程任务中有时会花很久反复检查。输出缩短来自 30B 的受控比较，长时间自查是对旗舰模型的定性观察。我们可以在同一份权重上追问，模型少写一段推导，究竟是因为它在落笔前已经算出了下一步，还是因为答案已经写下，它决定不再验算？[智谱的模型说明与 30B 对照](https://www.zhipuai.cn/zh/news/164)

**一次循环给同一段已读文字增加计算深度。写下一步推导，则给后文增加一处可以重新读取的记录。** 两者可以接力。在一道真实试卷题里，我们把第一问的结果“抽到非黑球的概率为 7/12”写给可变轮数版 Inkling，再让它直接答 1,440 次中预计抽到多少次非黑球。每个位置都取概率最高的片段，只算一轮答 1,080，算五轮答对 840。即使中间结果已经写明，额外循环仍可能帮助模型用好它。把循环称为“隐式思维链”时，值得检验的是后轮实际使用了什么中间结果，以及它改变了此后哪一步选择。[真实试卷的两问与完整答案](study/EXAM_LOOPS_zh.md)

基础预训练权重的主要证据来自两份 Ouro、Huginn 和 Parcae。单列两份经过后训练的 Inkling，区分可变轮数版和固定三轮版。Dory 的常用两轮只提供一次相邻更新。公开成品模型的比较能描述学到的倾向。进一步归因于哪种训练数据、目标或架构，需要成对训练对照。[模型与权重说明](study/README.md) · [成对预训练权重的对照](study/REAL_LOOP_PATHS_zh.md)

## 从专门训练的算法到预训练模型的实际行为

经过大规模语言预训练后，模型是否也会自发地把下一轮用于下一个推理步骤？Fan 等在算术和算法任务上研究能否处理比训练样本更长的输入。Kohli 等在受控训练中展示，增加循环能帮助组合训练时未见的更长事实链。InfiLoop 在数独上把测试时迭代延长到远超训练的范围，仍能提高正确率。对于预训练模型，训练语料中最长的推理链通常不可知。我们直接比较同一道新题在不同轮数下的答案，并检查收益能否随链长稳定延续。[Fan 等，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/25cc3adf8c85f7c70989cb8a97a691a7-Abstract-Conference.html) · [Kohli 等，COLM 2026](https://arxiv.org/abs/2604.07822) · [InfiLoop](https://arxiv.org/abs/2610.11570)

**多给几轮，没有在所测预训练模型上带来稳定的逐跳外推。** 在 MQuAKE 的真实两到四跳问题上，把各模型的参考轮数翻倍，更长的链没有得到一致收益。例如 Ouro-2.6B 从 4 到 8 轮，两跳题准确率持平，四跳题下降 4.1 个百分点。补入的后训练 Dory-4B 在同一批 220 道组合题上，从 2 到 4 轮由 128 道正确变为 124 道（1 道改对、5 道改错），给出桥接事实后第 2 轮则答对 198 道。在 714 道数学原题上，按参考解法的算式条数分组，解题步数增加时，多数权重的正确率没有持续到更晚轮次才进入平台。这里的参考轮数按模型确定，Huginn 的 32 轮和 Parcae 的 8 轮是训练平均值，超过均值仍可能落在训练分布内。[真实事实链的逐跳对照](study/KHOP_zh.md) · [数学题按解题步数统计](study/results/loop_roles/summary/exp4_steps.csv)

可变轮数版 Inkling 给出了正例。在 256 条真实两跳链上，从 1 到 5 轮的正确率提高了 12.5 个百分点。原题比直接给出中间实体时多提高 **9.4 个百分点**，配对 95% 区间为 **2.7 至 16.4**。这个增益在中期训练覆盖的 1–5 轮之内。从 5 轮加到 10 轮，发布方的六跳查表题仍从 **32.1% 提高到 43.4%**。我们独立构造的查表题上，同样取六跳、同样从 5 到 10 轮，正确率是 **30% 到 29%**。另一个 1,200 题确认集的各跳等权平均增益为 **0.5 个百分点**（95% 区间 **−1.4 至 2.4**）。深度外推可以发生，其收益也会随题目分布改变。[真实两跳与独立确认集](study/RESULTS_zh.md) · [同跳数比较](study/KHOP_zh.md) · [Inkling 发布方的逐跳结果](https://thinkingmachines.ai/news/inkling-2-mini/#mini-multi-hop-lookup)

**当下一步可以接着用上一步的结果时，循环有机会在落笔前完成这段推理。** 六跳查表就是这样的单向合成。查到一个名字，把它当作下一次查询的起点，同一个操作就可以继续。在独立的三跳题上，可变版 Inkling 从 1 到 5 轮时，第二、三跳实体都逐渐更容易从答案位置读出，两个读数同时增强。要从这里认定模型先算出第二跳、再拿它算第三跳，还需要看到改变前一个结果会怎样影响后一个。数学题则可能要换一种运算、改走另一条解法，或者决定可以交卷。加强已有候选，既可能纠正犹豫中的选择，也可能让模型坚持原来的错误。在科学选择题 ARC-Challenge 上，Ouro-2.6B 从 4 到 16 轮正确率由 94.5% 降到 81.2%。[中间实体的逐轮读出与干预](study/RESULTS_zh.md) · [通用任务的深度对照](study/results/depth_contrasts.csv)

## 浅轮改动通常较大，深轮仍可能持续移动

模型读到同一段文字时，每轮都会更新一组交给下一轮的向量，即**隐藏状态**。我们用本轮移动的距离除以上一轮状态的长度来衡量改动大小。**不动点**指同一状态再经过一次相同的循环仍保持原样。一次更新从 50% 缩小到 10%，只说明这一步走短了。若以后每轮仍移动 10%，就需要继续追踪它去了哪里。

![Change in the full hidden state on the next loop pass across seven models.](study/results/loop64_fixed_point/loop64_fixed_point.png)

*图中每条线表示固定题文后，再算一轮会移动多远。* 模型读完 8 道 ARC 科学题和 8 道 GSM8K 数学题，停在作答提示处，观测期间不续写。各轮取每题完整状态相对位移的中位数。大点标出常用轮数后再走一步的幅度，Huginn 为 0.80%，固定版 Inkling 为 83.87%。从第 64 轮一直看到第 128 轮，Dory 和 Parcae 各有 16/16 题的每一步都小于 1%，Huginn 有 13/16，两版 Inkling 均为 0/16。[逐轮图与逐题计数](study/results/loop64_fixed_point/README.md)

在 48 道 GSM8K 原题上，每份模型自己生成回答。每个位置的各轮都看相同的已写文字，预测下一个 token，即模型一次处理的文字片段，可短至一个数字或一个词的一部分。比较各轮概率最高的片段，实际续写则按常用末轮的分布抽样。在有至少两次更新可比的六份权重中，**四份基础权重和 Inkling 可变轮数版的末次状态位移中位数均小于首次，六份权重的末次换词率均低于首次**。固定三轮 Inkling 是关键例外，其位移由 47.8% 增至 110.5%，换词率仍从 19.9% 降到 18.5%。这组数据比较各自常用轮数内的首末更新，中间各轮可以起伏。[逐模型的首末更新](study/NATURAL_PROFILE_zh.md)

**为什么两版 Inkling 有时看起来每三轮又接近了？** 仍用图中的 16 题，把每份模型自己的第 64 轮完整状态记为 $H_{64}$。每题用第 1 轮到 $H_{64}$ 的距离作单位，再对题取中位数。固定版在第 **58、59、60** 轮离 $H_{64}$ 的距离依次为 **0.231、0.824、1.209**，第 **61、62、63** 轮又走过 **0.221、0.820、1.204**。可变版在相同六轮分别为 **0.151、0.197、0.160** 和 **0.200、0.152、0.222**。固定版每隔三轮出现的低点确实与可变版处在相近的相对距离，但固定版在中间两轮大幅走远，可变版一直在较窄的范围内波动。两条曲线各有自己的参照状态与距离单位。[逐轮距离与图](study/results/loop64_distance/README.md) · [原始数表](study/results/loop64_distance/curves.csv)

两次离同一参照点一样远，也可能走到了不同位置。直接在每题上比较当前状态与一至五轮前的状态，固定版有 **15/16** 题离三轮前最近，在另抽的题上复现为 **45/48**。可变版在原样本上只有 **2/16**。这给出了固定版在观测范围内近似三轮往返的证据。Blayney 等发现，多份模型反复运行到循环块内的同一层时，其状态会趋稳。固定版 Inkling 每次运行完整个循环块后仍反复走远，构成了将这种不动点解释推广到所有模型的反例。某个更新函数存在不动点、一道实际题能否走到那里，以及深轮是否仍有助于作答，是三个不同的判断。[逐题返回检验与独立复核](study/results/loop64_distance/inkling_summary.csv) · [延长到 128 轮的观测](study/results/loop128_distance/README.md) · [Blayney 等，NeurIPS 2026](https://arxiv.org/abs/2604.11791)

固定三轮版 Inkling 的跨轮消息门会随状态改变开度。固定消息门或专家名单对深轮往返的影响见附录实验。这些测量定位了三轮节奏的来源。下文另在模型常用的前三轮检验中间层计算和专家重选对完整答题的作用。[深轮部件干预](study/results/inkling_schedule/phase_probe/README.md) · [MATH-500 完整答题](study/results/inkling_moe/README.md)

## 早期偶尔推进解法，晚期更多保留并调整已有预测

**浅轮多在已有候选中选择，偶尔可见一步计算。** 让模型读完来自 GSM8K 和 SVAMP 的 714 道数学原题，停在“答案是”后。分别让每个位置只算指定轮数，每次都取概率最高的片段，直到写出完整整数。Ouro-2.6B 在弹珠题上只算 1、2、3 轮时分别答 **120、250、270**。250 是 5 盒各 50 颗的总数，270 再计入新得的 20 颗。该模型有 **27/714** 题先写出参考中间数、随后首次写出终答，打乱同类题的中间数标签后平均有 9.7 题。看全部 714 题的答案首片段，Ouro-2.6B 从第 1 到第 2 轮有 **407** 题保留首选，**273** 题改选第一轮已排前五的片段，仅 **34** 题改选前五以外的片段。七份权重按同样口径统计，保留首选或改选原前五的比例为 70.4%–98.5%。这里的排名只描述下一片段的选择。完整数值的预测精化另用下述概率指标衡量。仅看答案的开头会低估后续数字的变化。中间数先出现，也仍需证据说明后轮实际用过它。[完整答案与打乱标签对照](study/LOOP_ROLES_zh.md) · [相邻轮的选词与改对计数](study/results/loop_roles/summary/exp1_transitions.csv)

**如何衡量预测精化？** 模型读完题文和作答提示后，固定每个位置运行的轮数，测量写完整个正确数值并结束数字的概率。首轮已有偏好是本题与匹配异题给同一正确数值的首轮概率差。后续增益是本题从第一轮到参考轮的概率变化。两项分开报告，可以看出哪些答案一开始就受偏好，哪些答案直到后轮才获得较高概率。即使始终答对，置信度也会变化。三轮可变版 Inkling 有 289 题每轮都答对，其中 193 题的终答概率从首轮到第三轮上升。

**在数学纠错题上，精化已有预测的迹象更常见。** 每个深度从同一题文出发，逐次取概率最高的片段作答。可变版 Inkling 从第一轮到第三轮改对 132 题，其中 103 题首轮已有偏好和后续增益均为正，18 题先答出参考中间数再首次答对，两种现象同时出现在 14 题中。八份权重的计数方向一致，首轮信号的强弱却不同。固定版 Inkling 的纠错题平均增益为 80.00 个百分点，平均首轮偏好却接近零。很小的正差也能被计入，而中间数要成为完整首选才可见，因此这些频率无法确定哪种内部计算贡献更大。[预测精化的定义、频率与逐题数据](study/results/prediction_refinement/README.md)

**额外的早期循环有时会改变模型要不要重新检查已经算出的结果，从而省去整段重复推理。** 可变版 Inkling 在堵车题上已经写出 $x=5$。同一处，第一轮最想接 `But`，第三轮最想接 `Need`。分别接上这两个词，此后都用三轮逐次选概率最高的片段，一条路回头列方程，另一条路准备提交答案，草稿续写相差 **103 个 token**。公交题上的同一做法只相差 **1 个 token**。长度包括接上的词和后续草稿正文，排除题目、正式答复和停止符。看随机抽取的全部 12 题，从每个位置算一轮改为三轮，草稿平均少写 96.5 个 token，其中 61.9 个来自少写已经说过的内容。在 1、3、5 轮三种设置下，这 12 题最终都答对。[分叉续写与逐句统计](study/INKLING_DRAFT_DYNAMICS_zh.md) · [自然生成的完整答案](study/INKLING_REASONING_LENGTH_zh.md)

**晚轮对成绩的边际收益可以很小。** 在 MATH-500 上，Ouro-1.4B 基础模型读完原题，从头写完整解答，每个位置都在指定轮数按完整词表、温度 1 抽样。同一批 500 题，每个位置算 2、3、4 轮分别答对 **196、340、349** 题。多用第三轮净增 144 题，再用第四轮净增 9 题。各深度每题采样一份解答，分别有 1、51、53 题写到生成上限。另在 714 道直接作答的数学题上，每步取概率最高的片段，Ouro-2.6B 从第 3 到第 4 轮有 **33 题改对，17 题改错**。超过常用轮数继续运行，Ouro-2.6B 从 4 轮的 **32.6%** 降到 16 轮的 **26.2%**，固定版 Inkling 从 3 轮的 **64.0%** 降到 12 轮的 **33.1%**。晚轮平均收益小，仍容许个题改对、改错乃至整批退化。[MATH-500 逐轮成绩与生成上限](study/results/rl_checkpoint_dynamics/answers.csv) · [直接作答的完整答案与翻转数](study/results/loop_roles/summary/exp1_transitions.csv)

**“锐化”要说明对什么量、在哪些位置发生。** 在每个自然生成位置，首选保持、其概率上升、整张词表的概率更集中（熵下降），就记为一次输出锐化。下列比例的分母均为各模型在 48 题上的全部实际生成位置，包括生成的停止符。Ouro-2.6B 在第 3→4 轮的全部生成位置中有 **97.8%** 保留首选，**53.5%** 满足锐化，若要求首选概率至少上升 1 个百分点则为 **12.7%**。Huginn 第 31→32 轮三项分别为 **99.6%、46.7%、5.9%**。所以跨模型最稳的结论是“深轮多保留首选，部分位置继续锐化”。“多数深轮都在锐化隐藏状态”仍是更强的假设。若要检验隐藏状态本身，可以固定浅轮的首选和次选，用同一输出读出器测量两者的分差随轮数怎样变化，并在归一化后的状态上复测，以区分状态变长和方向改变。应分别报告分差增大、减小、几乎不动和首选改变的位置比例。现有 Inkling 答案位结果也提示，简单把第一轮分布整体调尖，最多解释第 1 到第 5 轮平均分布差异的 21.2%。[按轮次和位置统计](study/results/natural_profile/by_loop.csv) · [整体调尖的对照](study/CODA_TRAJECTORY_zh.md)

### 已写出中间结果后，额外循环会怎样改变后续推导？

《Loop Transformer 不是隐式思维链》提出，顺着已有条件往下算，与保留几种解法以便回头检查，对记忆的要求不同。试过一种解法又遇到错误时，模型从哪里找回另一个假设和当时的依据？显式草稿可以把两种假设写在不同位置。测试报错后，模型可以重读原先的条件，把新收到的报错与另一种解释对照，失败的尝试也仍然可读。在写出下一个片段前多算一轮，题文的位置数保持不变，注意力仍能读取前文，有些架构也会传递多组跨轮消息。在这些状态中能同时保留多少假设、后来能否分别取用，要看模型学会了怎样计算。[Inkling 的跨轮消息](https://thinkingmachines.ai/news/inkling-2-mini/#looping-design)

**落笔前能算出什么，与算出之后还想写什么，可以在同一道题上分开看。** 让可变版 Inkling 读上述 12 道 GSM8K 的原题，要求马上写最终数值，每个位置只算指定轮数，每次取概率最高的片段。只给题目时，1、3、5 轮都答对 **2/12**。给同一份一轮草稿，停在一项中间计算后，分别答对 **5、6、4** 题。停在首次把正确数值写作题目所求结果之后，三个轮数都答对 **12/12**。[同一份草稿上的直接作答](study/INKLING_REASONING_LENGTH_zh.md)

让同一个模型自行写到交卷，更多循环也可能把它带回已经算过的问题。募捐题上，三轮和五轮都得出 6,600，五轮又回头考虑朋友捐的 200 是否应计入，草稿 token 数从 354 增至 611。这里只数草稿正文，排除题目、正式回答、通道标记和停止符。结合前面的堵车题，同一模型既能省掉一次复核，也能发起一次复核。对于长程工程任务，一种可能是，如果多算一轮让模型更容易发现疏漏，按最终通过率给奖励就可能鼓励它花更多时间自测。要检验这个解释，需要在同一任务与预算下比较首次提交是否正确、每次自测实际修正了什么，以及通过后是否仍反复检查。[草稿标注与分叉续写](study/INKLING_DRAFT_DYNAMICS_zh.md)

发布方也让可变版 Inkling 写出解法，在 GPQA Diamond 与 DeepSWE v1.1 上比较一至五轮。在其测试范围内，增加轮数通常能让模型在相同的显式推理 token 数下取得更高得分，三轮之后的收益趋缓。给定生成长度的正确率与给定运行时间的正确率对应不同预算。前者衡量写了多少，后者还取决于每个位置执行了多少层、保存多少注意力记录。本研究的 MATH-500 直接作答隔离了长草稿策略，第六节在完整解法上同时测量 KV 共享与浅轮草拟的答对题数和用时。[Inkling 的显式推理长度对照](https://thinkingmachines.ai/news/inkling-2-mini/#monitorability-of-looped-transformers) · [跨模型解码与缓存实测](study/results/infra_figures/README.md)

## 第五节　一轮内部和不同轮次之间，层怎样分工？

模型读完四段材料和一道两跳问题，停在短答开头。比如题目问 Julien Bernard 的父亲出生在哪里，有一段告诉它父亲是谁，另一段给出出生地。我们沿着计算过程，从同一题末位置检验四件事：能否指出这两条证据各在哪一段，能否从候选中认出父亲，以及能否认出出生地。各项探测都从四个选项中取读出器评分最高的一项。模型此时还没有写答案。[原题与读出方法](study/EARLY_LATE_LOOP_ROLES_PLAN_zh.md)

### 5.1 一轮的入口、中部和出口分别能读到什么？

IFM middle 先执行 8 个独立层（prelude），再将同一组 12 层执行 8 轮，最后执行另外 8 个独立层（coda）。只有第一轮的入口直接接在 prelude 后，只有最后一轮的出口直接连到 coda。中间各轮的出口把状态交给下一轮的入口。与它对照的普通 Transformer 语言模型 IFM D112 从头到尾执行 112 个独立层。两者来自同一训练系列，训练文本量和前向深度匹配，D112 的独立参数更多。每种架构各测一份权重。[架构与训练条件](study/IFM_LOOP_VS_DEPTH_PLAN_zh.md)

![两套模型在同一批 2Wiki 题上的逐层四选一读出。横向为组内层号，纵向为轮次或对应深度组。下图补全第 1 至 112 层。](study/results/early_late_loop/summary/layer_roles/2Wiki_layer_map.png)

**从左向右读第一行。** 在 2Wiki 的 2,048 道题上，分别用入口四层、中间四层、出口四层的题末状态辨认第一条证据。每组对四层和题目等权平均，第一轮的正确率依次为 **35.3%、39.9%、53.6%**。到第八轮，相同三组权重的顺序变成 **70.7%、68.7%、66.8%**。D112 也有相似的变化。取累计深度相同的层，其第一组为 **36.1%、49.2%、71.1%**，第八组为 **65.1%、63.2%、59.5%**。D112 在更浅的累计深度就已容易读出第一条证据，循环模型则在中间几轮逐渐追上。换到 MuSiQue，循环模型首轮出口比入口高 14.2 个百分点，末轮差距只剩 −1.1 个百分点（95% 区间 −2.8 至 +0.5）。图中另两列将中间实体和最终答案限制在相同的可检题目上；2Wiki 为 984 题，MuSiQue 为 622 题。[逐组读数与配对区间](study/results/early_late_loop/summary/layer_roles/layer_groups.csv) · [MuSiQue 同图](study/results/early_late_loop/summary/layer_roles/MuSiQue_layer_map.pdf) · [七份发布权重的逐层图册](study/results/early_late_loop/summary/layer_roles/2Wiki_released_models.pdf)

**中间层有单独的职能吗？** 在每题每轮，把中间四层的正确率减去前后两组的均值，再对八轮等权平均。在循环模型里，中间实体的差值在 2Wiki 为 −0.06 个百分点（95% 区间 −0.74 至 +0.61），在 MuSiQue 为 +0.26 个百分点（−0.71 至 +1.21）。两端与中间在这个具体探测目标上十分接近。第一条证据的差值则为 −0.66 和 −1.64 个百分点。这个对照给出了“中间擅长辨认什么”的直接检验，也保留了不同目标之间的差别。[三组层的同题比较](study/results/early_late_loop/summary/layer_roles/layer_groups.csv)

### 5.2 同一组权重再次执行时，证据还能用同一种方式读出吗？

![在循环模型和普通 Transformer 的入口侧、中部、出口侧，固定某一轮或层段训练的读出器，跨深度辨认第一条证据。](study/results/early_late_loop/summary/layer_roles/2Wiki_transfer.png)

第一张图允许每层各自学会怎样认出证据。第二张图固定在某次执行上学到的读出器，再用它读其他轮的同一层。以中部第 6 层为例，在第 4 轮训练的读出器，在独立的 2Wiki 题上读第 4、5、8 轮，正确率依次为 **70.5%、65.7%、31.7%**。固定第 8 轮训练的读出器去读第 8 轮，正确率为 **71.7%**。同一份末轮状态仍含有容易辨认的证据信息，只是第四轮学到的读法到这里已经很难沿用。MuSiQue 的相同四个数字是 **57.7%、54.6%、28.7%、57.1%**。D112 对应中部层也有近处较容易沿用、远处较难沿用的例子。2Wiki 上，其第 4 段读出器用于第 4、5、8 段分别为 **79.5%、70.8%、39.8%**。读出器跨轮失效也可能来自状态整体分布的变化，这些数字只定位了证据读法的适用范围。[读出训练、材料倒序和去问题对照](study/results/early_late_loop/summary/layer_roles/README.md) · [MuSiQue 同图](study/results/early_late_loop/summary/layer_roles/MuSiQue_transfer.pdf)

### 5.3 接着已有结果往下推，还是回到先前的假设？

毛衣题里，模型算出衣身、领口和花饰一共用了 1,170 针，接下来用这个数算出两只袖子还剩 630 针，再除以二。这是**单向合成**：后一句把前一句的结果用作下一步的输入。募捐题里，五轮草稿已经算出 6,600，又提出朋友捐的 200 可能不计入，算出另一条路线的 6,000。它重读捐款发生的先后顺序，选回 6,600。这里能在原文中指出**分支回溯**返回了哪项前提、试了什么替代解释、最后选了哪条。另把沿同一路线验算单列；把 5 代回原方程检查总数，仍沿用原假设。[逐句原文与所依赖的前句](study/results/inkling_draft_dynamics/reasoning_moves/annotations.csv)

可变版 Inkling 在 12 道 GSM8K 题上分别用一、三、五轮写完草稿，每个位置都取概率最高的文字片段。重放这 36 份草稿时，在同样的已写文字后，比较各轮交给下一个片段的整张概率分布。以可见推理动作给句子定位，分开观察开始下一步的第一个有文字的片段和句内后续片段。前后两轮重新分配的概率质量取全词表概率差绝对值之和的一半。

![沿用中间结果、沿原路验算、提出备选解释以及选择解释时，在句首和句内多算两轮重新分配的概率质量。](study/results/inkling_draft_dynamics/reasoning_moves/reasoning_moves.png)

在 12 题的 69 个单向合成句中，从第 1 轮到第 3 轮，开始该步时平均重新分配 **13.5%** 的概率，句内其余位置为 **5.7%**。第 3 到第 5 轮对应为 **4.2%** 和 **1.9%**。先在句内、草稿内和题内平均，再给每题相同权重。提出备选解释的 6 处开头只来自 **3 道题**，两段更新分别为 23.2% 和 11.5%。随后决定采用哪条解释的 6 处开头，两段更新均保留了原首选，仍分别重分配 21.5% 和 9.9% 的概率。位置按完整草稿事后标注，这些比例描述该处的词表变化。模型在隐藏状态中同时保存了哪些分支，仍需独立检验。[测量口径、同题对照与逐位置结果](study/results/inkling_draft_dynamics/reasoning_moves/README.md)

**这次选词是否真的改变后续路线？** 在堵车题已经得到 `x = 5` 的同一前文后，第 1 轮首选 `But`，第 3 轮首选 `Need`。各自接上这个片段，随后统一用三轮、每步取概率最高的片段。前一条续写重读原题、重列方程，后一条直接准备提交，分别再写 123 和 20 个 token。一个 token 是模型一次处理的文字片段，可短至一个数字或一个词的一部分。这里只数分叉后的草稿正文，包含接上的片段，排除题目和停止符。公交题改接 `Alternative` 或 `Need` 后，两条续写都回到了对“乘客翻倍”的检查。选词已经分开，推理路线仍可重新会合。在七份权重上把这类自然选择进一步定位到哪一轮的哪一层，仍待层内干预。[分叉续写原文](study/results/inkling_draft_dynamics/word_forks.json) · [七模型逐层测量计划](study/EARLY_LATE_LOOP_ROLES_PLAN_zh.md)

扩散模型提供了一种描写轮间变化的方式。在图像扩散中，同一个去噪网络在不同噪声水平上反复使用，图像的轮廓与细节可以在不同阶段显现。对语言模型，可以在同一个等号后分开追踪两件事：各个数字候选合计得到多少概率，以及在这些数字内部，正确结果分到多少概率。前者先稳定、后者在晚轮继续改变，才是这个位置上可检验的“由粗到细”。这些语言模型的轮次没有图像扩散那样预设的噪声日程，第一、第二条证据的标注顺序也不代表粗细层级。[Ho 等的扩散模型与渐进重建](https://hojonathanho.github.io/diffusion/)

### 5.4 在不同轮次训练，共享参数会往哪里改？

从七个模型的发布权重出发，以其论文或发布代码里的训练方式为参照，每组在 192 或 384 条文本上续训。模型读到同一段训练前文，在指定轮次预测下一个参考片段。两组更新相同参数并使用相同数据、优化器及反传规则，只改变在哪些轮施加预测损失或怎样分配轮数。预训练式续训使用 WikiText-103 或 Huginn 作者公开的原始训练分片。SFT 使用 Dolly 或 Tülu 3，只对参考回答计损失。Inkling 两版的原始 SFT 参数范围未公开，此处使用同一套本地文本 LoRA。[各模型的发布配方、对照与数据](study/results/section5_corpus_training/README.md)

两种 Ouro 的两组训练都算满四轮。在 WikiText-103 上，原论文按退出门给各轮的预测损失加权，对照仅在第 4 轮计算预测损失，两组保留相同的退出分布惩罚。Ouro 2.6B 看到 192 篇文档中的 24,576 个预测目标后，只给留出数学题题面，连续运行 32 轮。原目标组后期相邻轮位移为 **5.45%**，对照为 **8.78%**，同题差的中位数为 **+2.94 个百分点**（配对 95% 区间 +0.92 至 +3.91）。Ouro 1.4B 的对应差异出现在留出的百科前缀上。前向轮数相同，训练时在哪些轮给出预测信号仍会影响更晚轮次的状态。[实际参数改动与配对结果](study/results/section5_corpus_training/README.md#ouro-的预测损失放在哪一轮会影响训练范围之外的状态)

Inkling 固定版在 Dolly 和 Tülu 3 上分别训练 384 条指令。固定 3 轮的对照使用可变版公开的 1–5 轮抽样，平均同为 3。两套语料中，固定组与混合组的实际参数改动余弦为 **0.477、0.473**。固定留出数学题前缀，在第 29–32 轮，Dolly 的相邻轮位移由 **64.5%** 降到 **16.1%**，Tülu 3 由 **64.8%** 降到 **18.2%**。隔三轮的距离变动很小。换成带聊天模板的对应留出指令，两套语料的相邻轮位移都增大。给数学题的参考解答前文时，混合后第 1、5 轮更容易预测中间计算结果，第 3 轮的损失变化很小。混合监督减弱了数学题上的三轮往返，位移的增减还取决于固定给模型的前缀。[状态轨迹](study/results/section5_corpus_training/state_convergence.pdf) · [分轮预测及配对区间](study/results/section5_corpus_training/README.md)

更短的 GSM8K 先导从同一检查点、同一批题测固定浅轮和深轮梯度，七模型的方向余弦为 **0.112–0.962**。IFM middle 的逐层先导显示，把交卷位置从第 2 轮移到第 5 轮时，整组共享参数的梯度余弦为 **0.369**，第 2 个共享层为 **0.123**。梯度范数较大的分支在 AdamW 续训 24 步后的实际参数净改动小 **12–13%**。[七模型短续训先导](study/results/section5_released_training/README.md) · [IFM 逐层梯度先导](study/results/section5_training_gradients/README.md)

## 第六节　逐轮 KV 共享与推测解码

模型写解法时，同一位置的计算有两个可观察的结果。它要选出紧接着写的片段，也要留下后文可以读取的信息。比较后文读取不同轮次的记录，可以检验较浅的记录能否支撑后续作答。让浅轮先提出下一个片段、再由深轮核验，可以检验模型多算几轮后有多少次会保留先前的选择。最后把两种复用放进同一套服务，在一张卡上给定相同的总显存，比较它能多快地完成一批真实请求。

### 6.1 后文能用哪一轮的 KV，共享能省下多少空间？

模型先读完三个示例和一道 GSM8K 原题，再逐步写解法。以四轮 Ouro 为例，注意力层为每个位置保存键和值（KV），让后文能找到并读取它。完整缓存让后文第一轮读前文第一轮留下的 KV，第二轮读第二轮的，依此类推。共享时，题文仍保留各轮 KV，模型在当前位置也算满四轮，取第四轮概率最高的片段。改变的是后文读取已生成位置的哪一轮 KV。

七份发布权重逐一替换生成位置的 KV 来源，在同一批 128 道题上自由写到自然停止或 256 个输出片段。表中“最高”按各条件实际答对的题数确定，并列全部保留。[逐轮答对数、改对改错与配对区间](study/results/kv_rounds/donor_accuracy.csv) · [逐轮准确率曲线](study/results/kv_rounds/donor_accuracy.md)

| 模型（每个位置的轮数） | 完整 KV 答对 /128 | 共享来源中最高的轮次（答对 /128） | 共享末轮答对 /128 |
|---|---:|---:|---:|
| Ouro-1.4B（4） | 99 | 第 2 轮（98） | 90 |
| Ouro-2.6B（4） | 112 | 第 2、3 轮（111） | 104 |
| Parcae-770M（8） | 1 | 第 3 轮（2） | 1 |
| Dory-4B（2） | 113 | 第 2 轮（110） | 110 |
| Inkling 固定版（3） | 111 | 第 3 轮（115） | 115 |
| Inkling 可变版（3） | 116 | 第 3 轮（112） | 112 |
| Inkling 可变版（5） | 112 | 第 3 轮（113） | 110 |
| Huginn（32） | 42 | 第 16 轮（44） | 42 |

两份 Ouro 共享第二轮时都只比完整缓存少答对一题，因此第 6.3 节在另行调并发的服务实验中固定这个来源。固定版 Inkling 则是末轮最高。Huginn 只留第 1 或第 2 轮时均为 0/128，第 9 轮已达到完整缓存的 42/128；扫完 32 个来源，第 16 轮比末轮多答对两题。用名单前 64 题选来源，再对后 64 题作答，第 16 轮和第 32 轮都是 18/64。Parcae 最好的条件也只答对两题，这组题对它的来源排序几乎没有区分力。[逐题选轮复核](study/results/kv_rounds/donor_selection.csv) · [Huginn 32 轮原始输出](study/results/kv_rounds/huginn-0125/README.md)

**首轮与末轮有差距，最大的改善出现在第 1→2 轮。** 在随机抽取的 128 道 GSM8K 题上，将 Ouro-2.6B 的共享来源依次设为已生成位置的第 1、2、3、4 轮，分别答对 **79、111、111、104 题**，完整缓存答对 **112 题**。主要对照第 1→4 轮改对 31 题、改错 6 题，净增 **19.5 个百分点**（配对 95% 区间 **10.9 至 28.1**）。第 1→2 轮改对 33 题、改错 1 题，净增 **25.0 个百分点**（**17.2 至 32.8**）。第 2→3 轮有 7 题改对、7 题改错。第 3→4 轮有 3 题改对、10 题改错，净变化为 **−5.5 个百分点**（**−10.9 至 0.0**）。第 2、3 轮的正确题数只比完整缓存少一题，这个样本仍不足以判定等效。[实验结果和误差区间](study/KV_ROUNDS_zh.md)

**固定三轮版 Inkling 在最后一轮留下的记录仍会改变整题结果。** 它读同一组题，每个位置算满三轮，取第三轮概率最高的片段。只改变后文能读取已生成位置的哪一轮 KV，从第 2 轮换成第 3 轮，自由作答时从 **98/128 升到 115/128**。再逐词读回完整缓存生成的同一份解答，和完整缓存选同一个片段的比例反而从 **97.35% 降到 96.47%**。分母是每题被预测的位置，再对 128 题等权平均。两种缓存按逐词一致率和整题正确率排序，结果正好相反。这个对照固定了每个位置实际运行的轮数，单独检验了后文能读取哪份记录的影响。[缓存来源、逐词对照与完整答案](study/KV_ROUNDS_zh.md)

在只给 KV 分配 4 GiB 的单项对照中，Ouro-1.4B 每条请求预留 128 个生成位置。只保存第二轮 KV 后，可同时容纳的请求从 10 条增至 13 条。这个容量差说明省下的空间可以用在哪里。附录 D 列出七份权重关闭草拟时的批大小曲线；第 6.3 节把权重、缓存和核验开销都计入预算，测量完整服务吞吐。[七份权重的缓存实配与吞吐](study/results/batch_kv/README.md)

### 6.2 推测解码时，哪些浅轮预测会被深轮接受？

推测解码让浅轮先提出接下来的文字，再由运行到完整轮数的同一模型核验。Huginn 已讨论少轮草拟、多轮核验，LayerSkip 也在浅层退出模型上实现了这一做法。这里用这一规则衡量在不同作答位置上浅轮预测能被保留的概率。[Huginn，NeurIPS 2025](https://arxiv.org/abs/2502.05171) · [LayerSkip，ACL 2024](https://aclanthology.org/2024.acl-long.681/)

![Ouro-2.6B 在不同上文后预测答案开头的理论接受率，以及后文共享不同轮次的 KV 时答对的题数。](study/results/kv_rounds/loop_reuse.png)

*额外一轮对当前词和后文各有多大作用？* **左图看当前词。** Ouro-2.6B 在同一批 264 道 GSM8K 题上准备写最终答案的第一个数字。只读原题和作答提示时，第 1 轮按自己的概率提出一个片段，第 4 轮按标准推测采样规则接受它的理论概率平均为 **35.0%**。读过参考解法、已经看到末步算式时，同一指标为 **92.6%**。两组各有 264 个位置，每题一个。**右图看留给后文的记录。** 模型在另抽的 128 道原题上以四轮生成完整解法，每步取概率最高的片段。横轴标出后文能读取哪一轮的 KV，纵轴为最后答对的题数。[图的 PDF](study/results/kv_rounds/loop_reuse.pdf) · [左图的逐位置统计](study/results/token_positions/by_position.csv) · [右图的整题统计](study/KV_ROUNDS_zh.md) · [推测采样规则](https://proceedings.mlr.press/v202/leviathan23a.html)

左图与下表采用同一批 264 道 GSM8K 题。补写解法普通词时，模型已经看过题面和参考解法的前半句。直接写答案首片段时，只看到题面和作答提示。每处都让两轮看同一上文。下表按标准推测采样计算单步接受率。对每个候选词取浅、深两轮概率的较小值，把这些值加起来，再按本类所有位置取平均。两轮各自独立抽一次得到相同词的概率是另一个量。[双方分布和位置计数](study/results/token_positions/by_position.csv) · [推测采样的接受规则，ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html)

| Ouro-2.6B 已读到哪里、接着预测什么 | 实际比较位置数 | 第 1 与第 4 轮各取最高概率，首选相同 | 浅轮按概率提出一个片段，第 4 轮接受的理论概率 |
|---|---:|---:|---:|
| 已读题面和部分参考解法，补下一个普通词 | 5,626 | 80.1% | 70.5% |
| 只读题面和作答提示，开始直接写答案 | 264 | 41.3% | 35.0% |

两行同时改变了可见文字和预测目标，差距刻画的是这两种使用情形。另可在模型自己生成的完整草稿上固定上文，比较早、晚两次更新。以 Inkling 可变轮数版自己用五轮写出的 12 份草稿为例，覆盖 2,734 个草稿正文位置，不含题目和停止符。每题等权，第 1 与第 3 轮首选一致率为 93.9%，第 3 与第 5 轮为 97.6%。[各题草稿来源、比较轮次和换词率](study/results/inkling_draft_dynamics/features_by_draft.csv)

**保留各轮独立 KV，只让浅轮草拟。** Dory 和可变版 Inkling 各读完四个示例和一道 MATH-500 原题，开始写解法。两者都用第一轮的首选草拟，Dory 用第二轮核验，Inkling 用第五轮核验。在 32 道题的解法开头，以所有实际草拟片段为分母，分别有 **95.1% 和 94.6%** 通过核验。相对各自每步算满轮数、取概率最高片段的基线，读题后的解码加速分别为 **1.02 倍和 1.48 倍**。接受率相近，每次核验所需的时间和能提前完成的计算仍会影响实测加速。[解码计时与各模型草拟深度](study/results/infra_figures/README.md#shallow-prediction-on-two-mathematics-benchmarks)

**同时启用两项复用后，写完一道题要花多久？** Ouro-1.4B 读完三个示例和一道 GSM8K 原题，自行写出解法，每步取概率最高的片段。基线保留各轮 KV，每个位置串行算满四轮。联合方案读题时也保留四份 KV，生成后只存第二轮的记录。第二轮提出下一片段时，可以提前开始下一位置的计算。第四轮使用这套共享缓存核验，若改选便丢弃草拟状态，按第四轮首选继续。[实现与核验](study/LOOP_INFRA_zh.md)

在独立抽取的 512 道题上，实际提出的 49,084 个片段中有 47,862 个通过核验（97.5%，分母排除读题时选出的首个片段）。每道题的两种设置在同一张卡上计时。从读题到写完答案，平均每题由 **4.42 秒降至 2.52 秒**。完整缓存答对 **412/512** 题，联合方案答对 **399/512** 题，其中 32 题改对、45 题改错。正确率差为 −2.54 个百分点，配对 95% 区间从 −7.92 到 +2.88，包含超过预设 2 个百分点的损失。按全部题目的总用时除以答对题数，平均每答对一题由 5.49 降至 3.23 GPU 秒。附录 C 给出保留逐轮缓存、单独启用草拟时的跨模型对照。[整题质量与用时图](study/results/loop_infra/joint_quality_cost.pdf) · [独立样本与配对统计](study/results/loop_infra/comparisons.csv)

### 6.3 同一显存预算下，四种配置的最高实测吞吐和对应并发是多少？

让等待队列持续有请求，一题结束便补入下一题。每条请求读三个示例和一道 GSM8K 新题，自行写出解法。基线逐轮保存 KV，每步由完整轮数取概率最高的 token；token 是模型一次处理的文字片段，可短至一个数字或一个词的一部分。推测解码由浅轮猜下一个片段，完整轮数核验，猜中便沿用已经算好的浅轮状态。KV 共享让后文读取已生成位置指定轮次的记录。第四组同时启用两项技术。四组都保留题文的逐轮 KV。

每份权重按第 6.1 节的 128 题扫描选择共享来源。两份四轮 Ouro 用第 2 轮（2.6B 的第 2、3 轮并列），两轮 Dory 用第 2 轮，八轮 Parcae 用第 3 轮，32 轮 Huginn 用第 16 轮。固定三轮和可变五轮 Inkling 都用第 3 轮。草拟深度设在完整轮数的一半，遇奇数向上取整，并在三档显存间固定。Parcae 在选轮题上最高仅答对 2/128，难以据此判断轮次优劣。[逐轮正确题数](study/results/kv_rounds/donor_selection.csv)

七份权重分别设置三档显存，共比较 84 个方法点。先实测固定显存与每条请求的 KV 用量，再加入相当于 8、32、96 条完整 KV 的容量和 0.75 GiB 余量，向上取整且最高为 120 GiB；实际并发另行搜索。固定版 Inkling 的三档为 56、59、67 GiB，可变版为 56、61、74 GiB。预算覆盖权重加载峰值、KV、CUDA Graph 和临时空间，采用 CUDA 可见显存口径。同一模型、同一预算的四组始终使用同一张 L20X。[逐模型预算与实测依据](study/results/serving_budget/model_budgets/README.md#memory-points-and-deployed-policies)

每组先在 256 道校准题上搜索并发，不再设 48 的上限。按校准吞吐选定并发后，用相同的 512 道独立题评测；题目也与先前选轮和服务调参题分开。队列始终满载，初始请求全部结束后才开始计时，补位时读新题的成本计入窗口。每题自然停止或达到 256 个输出 token。主图统一使用第一次预定题序、至少 60 秒的正式窗口，已完成的额外复测单独保存。输出计数包含首个片段和实际停止符，排除题文、填充和被拒绝的草稿。完整的 512 题答案另行收齐评分。这里报告搜索找到的最佳并发，不作穷举所有整数并发的最优性保证，也不把很小的单次速率差解释为稳定排名。

![Sustained output throughput and selected concurrency at three model-specific memory budgets.](study/results/serving_budget/model_budgets/throughput_concurrency.png)

图左是独立评测的吞吐，图右是相应并发；其中 Inkling 保留的是临时缓冲区优化前的数据，优化后的结果见下图。Ouro-1.4B 在 22 GiB 下，从基线到两项并用，吞吐由 **816.0 增至 1101.9 token/s**，并发由 34 增至 46。Huginn 在 63 GiB 下由 **263.3 增至 358.6 token/s**，并发由 32 增至 48。每档的四组吞吐、并发、峰值显存、完成请求数和实际答对数一并保留。KV 共享及 BF16 批形状都可能改变个别答案，因此质量按各组实际生成的文字评分。[全部测量](study/results/serving_budget/model_budgets/peaks.csv) · [逐题配对变化](study/results/serving_budget/model_budgets/paired.csv) · [英文图注](study/results/serving_budget/model_budgets/throughput_concurrency.md) · [LaTeX](study/results/serving_budget/model_budgets/throughput_concurrency.tex)

优化前，Inkling 的回退在放开并发后仍存在。固定版在 59 GiB 下，共享为 **378.9 token/s、并发 63**，并用为 **343.5 token/s、并发 56**；67 GiB 下相应为 **473.4、并发 117**和 **403.8、并发 109**。另固定并发为 56 做诊断，并用仍慢约 4.9%，解码图每步由 97.6 增至 102.1 ms，且约 5.5% 的行步因设置或拒绝修复未提交文字。共享在这个并发下省下 1.31 GiB 持久 KV，而加入 spec 后实测非 KV 峰值增加约 1.44 GiB，足以抵消大部分容量收益。这是两项显存组成的比较，不是完整路径峰值的精确相减。

优化前的可变版在 61 GiB 下，共享为 **284.7 token/s、并发 61**，并用为 **268.1 token/s、并发 52**。固定并发 52 的诊断中，两组速率接近，为 303.6 和 307.0 token/s；并用却增加约 1.58 GiB 非 KV 峰值，消耗了该并发下 2.44 GiB 持久 KV 节省量的约 65%。旧实现为草稿和核验分别打包注意力输入，再沿批维拼接；两者还都要经过后段层和输出头。共享容量、额外工作空间与实际执行时间共同决定吞吐，接受率高并不保证并用最快。[优化前的计时、显存与算子诊断](study/results/serving_budget/model_budgets/inkling_diagnosis.md)

**这些开销有一部分来自临时数据的搬运和存活时间。** 优化后，核验与草拟直接写入同一个最终注意力输入，打包历史时一并完成注意力头复制，省去两路 KV 的拼接和中间副本；卷积聚合复用小缓冲区，临时 KV 在消费后交还 CUDA Graph 内存池，供后续算子复用。仍在原来的卡上、固定原来的并发做对照：固定版并发 56 时，两项并用的峰值显存由 **58.800 降至 58.526 GiB**，图执行每步由 **102.10 降至 90.30 ms**；可变版并发 52 时，相应由 **60.811 降至 60.516 GiB**、**139.35 降至 117.65 ms**。两项并用相对仅共享的非 KV 峰值差仍为 **1.31 和 1.39 GiB**。当前调度还需要额外的草拟、核验和拒绝修复，注意力接口也仍使用展开后的稠密输入，因此剩余空间不能视为算法的显存下界。[实现与复用方式](study/results/serving_budget/inkling_kv_optimized_v2/IMPLEMENTATION.md) · [固定并发的前后对照](study/results/serving_budget/inkling_kv_optimized_v2/matched_memory.csv)

优化后按原来的六档显存预算重新选择四种方法的并发，共 24 个方法点。固定版在 **59 GiB** 下，基线、推测、共享、并用分别为 **379.9、350.3、400.1、379.0 token/s**；可变版在 **61 GiB** 下相应为 **272.9、277.4、293.5、297.6 token/s**。可变版的并用在这一单次窗口中只比共享快约 **1.4%**，不足以证明稳定领先；在 **74 GiB** 下共享仍最快，为 **387.6 token/s**，并用为 **368.8 token/s**。实现优化改变了联合方案的代价，但没有使它在所有预算下都成为最快的选择。相同并发的五组部署对照中，优化前后 **2,560 个完整答案逐 token 相同**，停止原因也相同；并发改变后的答案另行评分。[完整重测、正确率及核查记录](study/results/serving_budget/inkling_kv_optimized_v2/README.md)

![Sustained Inkling output throughput and selected concurrency after temporary-buffer optimization.](study/results/serving_budget/inkling_kv_optimized_v2/optimized_serving.png)

上排为固定三轮版，下排为运行五轮的可变版。每个预算内四组都在同一张独占 L20X 上测量；固定版 67 GiB 因原卡被其他任务占用，重测使用另一张 L20X，其余五档沿用原卡。该档的优化前后速率比较同时包含物理设备变化，固定并发的中档诊断则保持原卡。[英文图注](study/results/serving_budget/inkling_kv_optimized_v2/optimized_serving.md) · [LaTeX](study/results/serving_budget/inkling_kv_optimized_v2/optimized_serving.tex) · [前后数据](study/results/serving_budget/inkling_kv_optimized_v2/before_after.csv)

本节使用发布权重的 BF16 固定槽位实现，Inkling 专家展开存储，未测试原生量化服务引擎。优化前两份 Inkling 另在中档预算将上限改为 512 个输出 token，重新为四组搜索并发；此次缓冲区优化重测固定使用 256-token 主实验。部分解答在写出答案后仍重复文字，故原始 token/s 与完成请求数/s、实际长度和准确率一起报告。[优化前的长度对照及完整方法](study/results/serving_budget/model_budgets/README.md) · [优化前的核查记录](study/results/serving_budget/model_budgets/audit.json) · [旧有限队列结果](study/results/serving_budget/continuous/README.md)

## 附录 A　深轮的一步为什么会变小？

固定整段题文，模型准备写答案的第一个片段。每轮都对同一批文字位置计算，读出时取概率最高的片段，题文保持原样。把所有位置传给下一轮的可变向量拼成 $H_t$，记从第 $t$ 到第 $t+1$ 轮的改动为 $\Delta_t=H_{t+1}-H_t$。题文在各轮相同，用 $F$ 表示这一条件下的更新函数。只要 $F$ 在两次状态之间连续可微，就有

$$
\Delta_{t+1}
=F(H_{t+1})-F(H_t)
=\left[\int_0^1 J_F(H_t+s\Delta_t)\,ds\right]\Delta_t .
$$

$J_F$ 是雅可比矩阵，描述在某个状态沿某个方向稍作改动后，下一轮会怎样传递它。这条等式允许不同方向以不同速度变化。如果初期改动大的几个方向反复受到抑制，到了深轮，衰减较慢或持续转动的部分就会占主要比重。只要沿实际改动方向的放大倍数连续小于 1，步长就会连续下降。其他方向仍可能维持运动。原版 Huginn 每轮重新读入固定的题文表示，原版 Ouro 只在开始时读入题文。两种架构在实数运算下都能证明至少存在一个不动点。从题目产生的初态能否趋近其中一个，取决于更新怎样传递这些差异。[存在性证明与收敛条件](#哪些架构能保证至少存在一个不动点)

直接在两份权重上计算这个积分，可以重建模型实际的下一步改动。在独立的四道原题上，用预先固定的积分点数，32 次比较的相对向量误差中位数为 **0.00173%**。只在起点求一次导数时，预测第 31→32 轮改动的中位误差在 Huginn 为 **6.54%**，在 Ouro-2.6B 为 **41.93%**。把两批共 12 道题合起来，Ouro 到这一深度还有 8 题的步长比上一步大。积分等式适用于这两种变化方向，是否继续衰减需要实测。[雅可比公式的逐题验证](#雅可比公式在真实权重上的验证)

扩到 Dory、Parcae 和两份 Inkling 后，同一道题上的前后两步揭示了两个差别。首先，**深轮一步有多小，取决于此前各步累计衰减了多少**。16 道原题上，Dory 和固定三轮 Inkling 在第 31→32 轮都保留了上一步约三分之二的长度，但改动占当前状态的比例中位数分别为 **0.00000367% 和 50.2%**。其次，Inkling 每个位置会挑选 8 个专家网络。沿着两次状态之间的线段，专家名单可以突然切换，完整的下一步还包含切换带来的输出差异。第 31→32 轮用 8 点雅可比积分重建，固定版和可变版的误差中位数为 **44.6% 和 71.7%**。在同样的端点上固定起点专家名单后，误差分别降至 **4.78% 和 0.0617%**。把同一道题的早、晚两种改动缩放到等长，在同一个较晚状态上分别施加。Parcae 在 15/16 题上更容易传递较晚方向，两份 Inkling 在各自的 16/16 题上都更容易传递较早方向。这个比较测量给定题文上的局部状态响应，答案是否改变仍需实际读出。[四份权重的逐步验证、专家对照与精度复核](study/JACOBIAN_FAMILIES_zh.md)

用已有轨迹可以再区分两件事。相对位移等于「用第一轮状态长度作单位，这一步走了多远」除以「用同一单位，当前状态有多长」。用公式写出来，等式对每道题的每次非零状态更新都成立。

$$
\frac{\|\Delta_t\|}{\|H_t\|}
=\frac{\|\Delta_t\|/\|H_1\|}{\|H_t\|/\|H_1\|}.
$$

下表取原始运行条件下整段题文的状态，比较第 1→2 轮与第 31→32 轮。百分比按题计算后取中位数。原版权重各用 16 道科学题和 16 道数学题，IFM 独立训练的两份全层循环权重各用相同的 32 道科学题和 32 道数学题。最后一列逐题比较两次步长，用第一轮状态长度作为共同单位。

| 模型与题数 | 两次步长各除以当时状态长度，早→晚 | 两次步长都除以第一轮状态长度，早→晚 | 晚期实际走得更短的题数 |
|---|---:|---:|---:|
| 原版 Huginn-0125，32 题 | 86.69% → 1.69% | 86.69% → 1.69% | 32/32 |
| 原版 Ouro-2.6B，32 题 | 73.37% → 15.54% | 73.37% → 20.44% | 32/32 |
| IFM 全层循环，只传上一轮，64 题 | 50.58% → 4.16% | 50.58% → 831.22% | 0/64 |
| IFM 全层循环，每轮减弱旧状态并读回原文字向量，64 题 | 55.03% → 66.96% | 55.03% → 7.56% | 64/64 |

原版 Huginn 和 Ouro 在这批题上的末次实际步长都小于首次。IFM 只传上一轮的版本到第 31 轮时，状态长度已是第一轮的约 200 倍，足以让一大步在相对尺度上显得很小。其成对训练的注入版呈现相反读数，实际步长在每道题上都缩短了，相对位移的中位数却上升了。两份 IFM 权重每轮读不读原文和保留多少旧状态同时改变。这个对照说明了分母的作用，单独缩放同一份权重的输入通路则能检验该通路的作用。[Huginn 逐题记录](study/results/real_loop_paths/huginn-0125.json) · [原版 Ouro](study/results/real_loop_paths/ouro-2.6b.json) · [IFM 只传上一轮](study/results/real_loop_paths/ifm-ouro.json) · [IFM 每轮读回原文](study/results/real_loop_paths/ifm-ouro-raw-injection.json) · [输入通路干预](study/REAL_LOOP_PATHS_zh.md)

## 附录 B　固定题文时循环状态的不动点

### 哪些架构能保证至少存在一个不动点？

固定一段长度为 $n$ 的题文、位置编号和注意力掩码。每轮重新计算整段前缀，同一轮的每个位置都能读取本轮相应层里前面各位置的信息。以下分析采用实数运算、有限权重和确定性的共享循环，允许随机抽取一次初态。下文使用欧几里得距离，$H$ 包含下一轮需要的全部可变状态。只看答案位置时，前面位置也在变，该位置单独通常不构成封闭的迭代。记固定题文表示为 $E$，每轮读回题文的更新写作 $H_{t+1}=F_E(H_t)$。只在开头读入时写作 $H_0=P(E),\ H_{t+1}=F(H_t)$。固定长度和位置后，后一种更新通过初态取得题文信息。

**命题 1（原版 Huginn-0125 和两份原版 Ouro）。** 对每个固定前缀，完整循环至少有一个不动点。Huginn 在每轮合并题文表示，Ouro 从上一轮状态直接继续算。两者交给下一轮的最后一道运算都是 RMSNorm，即逐位置用向量的均方根调整长度。对宽度为 $d$ 的向量 $z$、学得的逐维系数 $\gamma$ 和实现中的 $\varepsilon>0$，

$$
N_\gamma(z)=\frac{\gamma\odot z}{\sqrt{\|z\|_2^2/d+\varepsilon}},
\qquad
\|N_\gamma(z)\|_2 \le \sqrt d\,\|\gamma\|_\infty .
$$

不等式来自 $\|\gamma\odot z\|_2\le\|\gamma\|_\infty\|z\|_2$。将 $n$ 个位置拼在一起，一轮的输出长度至多为 $R=\sqrt{nd}\,\|\gamma\|_\infty$。因此以原点为中心、半径为 $R$ 的闭球被映回自身。固定前缀上的稠密注意力、前馈层和带正 $\varepsilon$ 的归一化都是连续的。Brouwer 不动点定理保证，有限维空间中把非空紧凸集连续映回自身的函数，必有 $H^*$ 满足 $F_E(H^*)=H^*$（无注入时为 $F(H^*)=H^*$）。证明对 Huginn 的任意固定注入强度都成立，包括把这一通路置零。Ouro 还给出显式解 $F(0)=0$，因为整段状态为零时，注意力的值向量、前馈输出和残差均为零。这个解与任何题文都相容，其存在本身无法给出正确答案。[Huginn 原始实现](https://huggingface.co/tomg-group-umd/huginn-0125/blob/main/raven_modeling_minimal.py) · [实验使用的 Ouro 循环](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/models/ouro.py) · [Brouwer 定理](https://www.mit.edu/~6.7980/brouwer.html)

**Dory 也有不动点。** 它每轮先将保存的题文向量加回旧状态，在共享层之后对每个文字位置的输出做 $z\mapsto z/\sqrt{\|z\|_2^2+10^{-6}}$。因此每个位置的输出长度至多为 1，整段 $n$ 个位置的输出长度至多为 $\sqrt n$。对任何固定题文表示，循环连续地将半径为 $\sqrt n$ 的闭球映回自身，Brouwer 定理即给出至少一个不动点。把每轮加回的题文向量置零，同一个证明仍成立。[Dory 的共享层与输出归一化](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/models/dory.py)

**Parcae-770M 有另一种存在性证明。** 进入六层共享网络前，各维度先衰减旧状态，再加入固定题文，可写成 $D H+b_E$。对角矩阵 $D$ 的每个系数都形如 $\exp[-\operatorname{softplus}(\delta_i)\exp(a_i)]$，故 $\eta=\|D\|_2<1$。每层在残差上加回的注意力和前馈分支都先读取归一化向量。固定题文、长度和权重后，归一化向量的闭包有界且紧，分支在其上连续，因此每次加回的量都有统一上界。注意力使用的额外题文值向量也已固定。把固定输入和各分支的上界相加得 $C_E<\infty$，从而

$$
\|F_E(H)\|_2\le \eta\|H\|_2+C_E .
$$

半径取 $R\ge C_E/(1-\eta)$ 即得映回自身的闭球，可再次应用 Brouwer。这个推导控制了单个状态的长度。要保证不同状态之间的距离逐轮缩小，还需控制各残差分支对状态改动的敏感度。[Parcae 的输入合并](https://github.com/sandyresearch/parcae/blob/4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062/parcae_lm/modules/injection.py) · [共享残差层](https://github.com/sandyresearch/parcae/blob/4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062/parcae_lm/modules/blocks.py)

### 雅可比公式在真实权重上的验证

固定题文后，将相邻两个状态用直线连起来，记 $g(s)=F(H_t+s\Delta_t)$。链式法则给出 $g'(s)=J_F(H_t+s\Delta_t)\Delta_t$。对 $s$ 从 0 积分到 1，微积分基本定理给出 $g(1)-g(0)=H_{t+2}-H_{t+1}=\Delta_{t+1}$。这里的直线只是计算积分的路径，模型实际运行时只访问它的两个端点。

**测量办法。** Huginn-0125 和 Ouro-2.6B 读完科学选择题和选项，或数学应用题，停在作答提示处准备预测第一个片段。题文固定，实验只运行整段题文的循环更新。先实际运行到第 32 轮，保存所有有效位置的可变状态。对 $t=1,3,8,30$，用自动微分直接计算「雅可比矩阵乘以上一步的改动向量」。只在起点算一次得到局部线性近似。沿直线在多个位置分别计算，再按高斯求积的权重相加，得到积分近似。模型前向和求导使用 FP32，关闭 TF32 矩阵乘法，积分加权累计使用 FP64。每次比较都计算 $\|\widehat{\Delta}_{t+1}-\Delta_{t+1}\|_2/\|\Delta_{t+1}\|_2$，方向或长度有偏差都会计入误差。[计算与权重载入](study/verify_loop_jacobian.py)

先取上一组原始轨迹中前四道科学题和前四道数学题，每模型得到 32 次比较。依次尝试更多积分点，至少 8 点，达到 0.1% 相对误差就停止，最多试到 128 点。两份模型共 64/64 次达到该阈值。第 1→2 轮的改动用来预测第 2→3 轮时，两模型都统一取 8 点，Huginn 的误差中位数为 0.0052%，Ouro 为 16.19%。Ouro 在这一段需要 32 至 128 点才能达到阈值。随后换用各题型接下来的两题，固定每段积分点数再验证。下表各项为这四道新题的中位数，分母为该题实际下一步改动的长度。

| 预测哪一步的状态改动 | Huginn 只在起点求导的误差 | Huginn 沿线积分的误差（点数） | Ouro-2.6B 只在起点求导的误差 | Ouro-2.6B 沿线积分的误差（点数） |
|---|---:|---:|---:|---:|
| 第 2→3 轮 | 79.61% | 0.00931%（8） | 181.83% | 0.02615%（64） |
| 第 4→5 轮 | 56.99% | 0.00087%（8） | 83.61% | 0.00080%（16） |
| 第 9→10 轮 | 24.77% | 0.00053%（8） | 20.61% | 0.00176%（8） |
| 第 31→32 轮 | 6.54% | 0.01199%（8） | 41.93% | 0.00072%（8） |

独立四题的 32 次比较中，预定点数有 30 次误差低于 0.1%，两次超出的都是数学题的第 2→3 轮。将这两道题的积分点数加倍另作复核，Huginn 的误差从 0.1414% 降到 0.000585%，Ouro 从 0.8384% 降到 0.01053%。表中保留预定点数的原始结果。[点数加倍的逐题复核](study/results/loop_jacobian/double_grid/)

另将同一对端点分别交给实验使用的分页注意力引擎，直接求出下一步改动，与可求导实现比较。在全部 96 次比较中，两种前向算出的改动向量最大相对差为 0.01621%。两种实现共享循环层权重。核对对象是相同端点下的一次更新。[逐题积分结果](study/results/loop_jacobian/) · [独立四题逐条记录](study/results/loop_jacobian/fixed_grid/) · [汇总表](study/results/loop_jacobian/summary.csv) · [汇总算法](study/score_loop_jacobian.py)

**改动缩小了多少？** 用下一步绝对长度除以上一步绝对长度，1 表示两步一样长。合并上述 12 题，Huginn 在浅处（第 2→3 轮相对第 1→2 轮）的比值中位数为 0.799，深处（第 31→32 轮相对第 30→31 轮）为 0.930，深处有 11/12 题步长继续缩短。Ouro 相应为 0.766 和 1.013，深处有 8/12 题步长变长。后期一步比早期小，可以与后期几步持平或回升同时发生。公式验证的是沿实际方向传播改动的规律。识别哪些特征方向受到持续抑制，还需要独立的方向测量。

### 从题目给出的初态出发，会走到哪里？

**命题 2（可从一步位移估计剩余距离的条件）。** 假设迭代进入一个闭区域 $K$，每轮仍留在其中，且其中任意两点满足 $\|F_E(U)-F_E(V)\|\le q\|U-V\|$，其中 $0\le q<1$。Banach 压缩映射定理给出 $K$ 中唯一的不动点。将不等式用于相邻两轮，得 $\|\Delta_{t+j}\|\le q^j\|\Delta_t\|$。把以后各步长度相加便得

$$
\|H_t-H^*\|\le\sum_{j=0}^\infty\|\Delta_{t+j}\|
             \le\frac{\|\Delta_t\|}{1-q}.
$$

同样是当前相对位移 1%，若能证明 $q\le 0.5$，剩余距离至多为当前状态长度的 2%。若只知 $q\le 0.99$，上界就放宽到 100%。单条轨迹上连续几次步长之比小于 1，只测到了实际移动方向的衰减。实测比值不能直接代入作为整个区域的 $q$。[Banach 定理](https://www.ocw.mit.edu/courses/18-s190-introduction-to-metric-spaces-january-iap-2023/mit18_s190iap23_lec5.pdf) · [对均衡网络雅可比矩阵的实证研究](https://proceedings.mlr.press/v139/bai21b.html)

也可以只分析一个候选不动点附近。若更新连续可微，雅可比矩阵在该点的特征值模长全部小于 1，则从充分靠近的初态出发会收敛。只要有一个模长大于 1，该点就是不稳定的。最大模长恰为 1 时，需要分析更高阶的变化。Huginn 的预训练在抽到的轮数评价下一片段的预测，并未对每个候选不动点施加上述条件。[Huginn 的训练目标](https://arxiv.org/html/2502.05171v1#S3.SS3)

一个有界的例子能同时解释早期大步和晚期小步。把状态分成数值 $u$ 和平面向量 $v$。设一轮将 $u$ 减半，并将 $v$ 旋转固定的小角度 $\theta$，即 $F(u,v)=(u/2,R_\theta v)$。原点是不动点。第 $t$ 轮到下一轮的步长满足

$$
\|\Delta_t\|^2=4^{-(t+1)}u_0^2+4\sin^2(\theta/2)\,\|v_0\|^2 .
$$

第一项每轮降到四分之一。第二项在 $\theta\ne 0\pmod{2\pi}$、$v_0\ne 0$ 时始终为正。即使后期每一步都很小，向量也可以持续绕行。给这个映射和它的输入同时平移一个固定的题文向量 $c_E$，即改成 $F_E(H)=c_E+F(H-c_E)$，不动点就移到 $c_E$，同样的绕行仍然存在。这个可解例子给出一种可能机制。Huginn 作者确实展示过逐位置的绕行轨迹，本文的步长数据本身无法识别具体模型采用了哪些旋转方向。[Huginn 原文图 12](https://arxiv.org/html/2502.05171v1#S7)

**每轮读回题文究竟改变了什么？** 若两个同长度前缀共用同一个无注入循环、相同位置和掩码，并且全局压缩系数为 $q<1$，那么 $\|H_t(E)-H_t(E')\|\le q^t\|H_0(E)-H_0(E')\|$。只从初态进入的题文差异在无限深度会消失。有注入时，不同题文可以对应不同的不动点。最简单的例子是 $F_E(H)=aH+b_E$，其中 $|a|<1$。不动点为 $b_E/(1-a)$，而步长每轮都乘 $|a|$。在这个例子中题文能改变最终位置，收缩速度保持相同。实际 Huginn 用 $F_{\alpha,E}(H)=G(W_hH+\alpha W_eE)$ 合并旧状态与题文，$G$ 是后续的四个共享层。改变注入强度 $\alpha$ 也会改变 $G$ 的求导位置，因而可能改变步长衰减，方向取决于学得的权重。具体地，旧状态的微小改动经过一轮时由 $J_G(W_hH+\alpha W_eE)W_h$ 传递。对同一份发布权重，从相同的第八轮状态出发，第九轮起将注入减半，后四步相对位移从 1.77% 升到 53.81%（32 道题各自求四步均值，再取中位数）。这识别了该输入通路对有限轮轨迹的作用。[Huginn 同题干预](study/CONVERGENCE_CAUSES_zh.md)

## 附录 C　逐轮缓存与浅轮草拟的补充对照

### 固定解答开头的草拟与分区缓存测量

**Can a shallow loop write the next token early enough to save time?** After reading a math problem, each checkpoint starts a solution using its highest-probability token at every step. A shallow pass proposes the next token and its own full-depth pass verifies the proposal. The same draft depths transfer from GSM8K to MATH-500. On MATH-500, Dory accepts 95.1% of drafts and gains 1.02× in decode speed. TML-d24-varloop-research accepts 94.6% and gains 1.48×. Writing a token already takes Dory only two loops. How much work remains after a shallow prediction helps explain why similar acceptance can yield different wall-clock savings.

![Final-loop state change during decoding, draft acceptance, normalized output length and decode speedup.](study/results/infra_figures/speculation.png)

*Figure 1. Shallow prediction with full-depth verification.* For each checkpoint we measure the final update it actually executes while writing each token, from loop $T-1$ to loop $T$. The left panel averages the relative state change over 23 post-prefill positions per question and 32 questions per benchmark. Each model keeps the same color in both figures. The other panels report draft acceptance, tokens generated per full-depth budget of sequential loops, and measured decode speedup. [Metric, data and English caption](study/results/infra_figures/README.md#shallow-prediction-on-two-mathematics-benchmarks) · [Dory implementation controls](study/results/dory_decode/README.md)

**Which earlier positions can share the final loop’s keys and values?** Seven checkpoints read the same three examples and 128 GSM8K questions. Keeping each loop’s prompt KV and sharing only the generated history saves 9.7–29.7% of resident attention KV at the observed stopping lengths. Among the six checkpoints with nonzero baseline accuracy, five have a net change of one question in either direction (0.8 percentage points), and TML-d24-varloop-research gains four (3.1 points). On Ouro 1.4B, per-loop KV gives 75.0% accuracy, output-only sharing gives 74.2%, prompt-only sharing gives 4.7%, and sharing both gives 0.0%. TML-d24-varloop-research favors prompt-only sharing on this sample (89.8% versus 82.8% for output-only). Parcae scores zero even with independent per-loop KV. For Ouro 1.4B the paired 95% interval spans −7.0 to +5.5 points, so this sample still allows a practically important loss. [Paired accuracies and memory](study/results/infra_figures/README.md#terminal-kv-sharing) · [Decoded answers and implementation controls](study/results/terminal_kv/zero_audit/README.md)

![GSM8K final-answer accuracy and attention KV memory saved when sharing the prompt, the generated history, or both.](study/results/infra_figures/terminal_kv.png)

*Figure 2. Retaining loop-specific KV for the prompt and the generated solution.* Each layer shares across its own loop visits. Accuracy counts final numerical answers over 128 questions. The right panel reports resident attention KV at the observed stopping length of each run, with a 16-position allocation block for the output. The companion table holds lengths fixed to isolate the saving due to the cache layout. [Figure, caption, data and LaTeX](study/results/infra_figures/README.md#terminal-kv-sharing) · [Terminal-KV reference protocol](https://arxiv.org/pdf/2610.06833)

A separate dual-proposal pipeline reaches 2.61–2.93× on the three checkpoints supported by the frozen local engine. In archived full MATH-500 solutions, Ouro-1.4B reduces mean decode time from 39.47 to 12.53 seconds with 230/500 correct in both arms at a 512-token cap. [Paired full-solution results and stopping limits](study/LOOP_INFRA_zh.md) · [Per-model draft depths and pipeline coverage](study/results/infra_figures/README.md#evidence-behind-the-checkpoint-coverage)

### 末轮 KV 共享能检验一个位置留给后文的信息何时可用

注意力在每层为前文每个位置保存两组向量，供后续位置定位和读取信息，合称 **KV**。Ouro 解码时采用的一个代表性做法是**共享已完成位置的末轮 KV**。例如前一个词已算完四轮，只留下各层第 4 轮的 KV。处理下一个词时，它的第 1、2、3、4 轮都从那里读取前一个词的信息，每一轮照常计算当前位置自己的 KV。逐轮缓存的基线则让第几轮读取前一个词第几轮的 KV。此前比较 vLLM-RLT 缓存布局时，`shared` 对已完成位置采用末轮语义。正文联合实验明确指定第 2 轮。`last_exited` 按轮保存，只在历史位置提早退出时用退出轮补足更深的读取。还有专门按首轮共享设计的模型，如 Mixture-of-Recursions。[引擎的逐词示例](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/docs/kv_layout_computation.md) · [Ouro，第 5.4.2 节](https://arxiv.org/pdf/2510.25741#page=18) · [Mixture-of-Recursions，NeurIPS 2025](https://arxiv.org/abs/2507.10524)

**已有工作的结果。** Ouro 表 14 专门比较生成阶段。在 GSM8K 上，逐轮保留、只留末轮、只留首轮的准确率依次为 **78.92%、78.85%、18.73%**。MATH-500 上依次为 **82.40%、80.40%、8.43%**。作者另测了读入题目时也复用 KV，在 GSM8K 上损失超过 10 个百分点。因此需要明确共享作用于题目还是已生成的文字。仅保留末轮能接近基线，说明这种读法足以支撑该设定下的作答。它没有测出前几轮的状态是否相同，也没有测出后轮是否在做多跳推理。[Ouro 原文表 14 与读入阶段对照](https://arxiv.org/pdf/2510.25741#page=18)

让所有条件逐词读完整缓存实际写出的同一段解法，再各自预测下一个片段。按题等权，后文只读第 1 轮或第 2 轮 KV 时，两种读法有 **95.36%** 的位置选同一片段。只读第 3 或第 4 轮时提高到 **98.58%**。在这批题上，第 2 轮留下的记录已经能让后文的选词和整题表现接近完整缓存，最后两轮留下的记录仍有可影响个题答案的差异。这项干预始终运行四轮，结论限于后文读取哪一份 KV，也不直接识别某一轮执行了哪一步推理。[逐题原始解法与结果图](study/KV_ROUNDS_zh.md) · [已有上下文深度先导](study/RESULTS_zh.md#额外循环在哪里起作用)

**跨模型能复现到哪里。** 增加 Ouro-1.4B、Parcae-770M 和经过后训练的 Dory-4B，对同一批 128 题测完各自常用范围的每一个共享来源。固定上文后，衡量与完整缓存选同一片段的比例。第 1→2 轮带来的增益比最后一次相邻换轮的增益大，Ouro-1.4B、Ouro-2.6B 和 Parcae 三份基础权重的差额分别为 **4.92、2.42、4.24 个百分点**，按题配对的 95% 区间均在零以上。Parcae 的一致率从第 1 轮的 **89.82%** 升到第 2 轮的 **94.22%**，到第 8 轮仍能升至 **99.13%**，说明后面较小的单次改善可以累积。整题正确率留下了不同的边界。两份 Ouro 只读第 2 轮时都只比完整缓存少答对一题。Parcae 用完整缓存也只答对 **1/128**，只能支撑选词层面的分析。原生两轮的 Dory 只读末轮比只读首轮净多答对三题，差值区间覆盖零。正文可用三份基础权重说明早晚 KV 对后文选词的作用，用两份 Ouro 报告基础模型上的数学解题收益，再用 Inkling 检验这种分工的边界。[四份权重的逐轮结果与区间](study/KV_ROUNDS_zh.md) · [跨模型配对图](study/results/kv_rounds/cross_model.pdf)

**后训练的 Inkling 给出了深轮仍能影响后文的例子。** 让固定三轮版与可变版都算满三轮，读题时保留完整缓存，只改变后文读取哪个生成轮次留下的 KV。固定版从只留第 1 轮换为只留第 3 轮，答对数从 **50/128 升到 115/128**，65 题改对、0 题改错。可变版同一对照从 **100/128 升到 112/128**，15 题改对、3 题改错。两份权重的净收益相差 **41.4 个百分点**（按题配对 95% 区间 **31.25 至 51.56**）。固定版仅从第 2 轮换到第 3 轮也净多答对 **17 题**，但它与完整缓存的逐词首选一致率从 **97.35% 降到 96.47%**。在学生人数题上，两种读法写出同样的算式 6 + 12 + 38，一个算成 46，另一个算出 56。可变版算满五轮时，共享第 1 至第 5 轮分别答对 **96、107、113、112、110 题**，完整缓存答对 112 题。第 4→5 轮净少答对 2 题，配对区间覆盖零。即使逐词选项大多保持，在固定版上末轮留下的记录仍能影响最终答案。先前在固定版观察到的较大末轮位移，与这里的行为结果来自两项不同测量，二者之间的因果联系仍待检验。[Inkling 的同轮数比较和五轮结果](study/KV_ROUNDS_zh.md#inkling-的同轮数对照与最后一轮的作用) · [人数题的原始解法](study/results/kv_rounds/inkling-2-mini/item_918.json)

### 全局检索与逐词早退的相关对照

多保留一轮记录的价值，还取决于后轮需要到哪里找证据。GLM-5.4 的第二轮复用首轮选出的远处位置，可以重新分配对这些位置的注意力，并读取本轮更新的局部记录。智谱报告在此设置下，每轮重选远处位置与复用索引的效果接近。值得检验的预训练设想是，让稀疏模型的中间层从早期训练就运行两三轮，各轮独立选择远处位置、保留各自的全局 KV，并按当轮状态选择专家。若后轮能凭刚找到的实体定位另一条远处证据，收益应体现在确实依赖这两条证据的答案上，同时也要计入额外缓存的成本。[GLM-5.4 的注意力与索引对照](https://z.ai/blog/glm-5.4)

TaH2 用“再算一轮会把原文下一个片段预测得好多少”训练模型逐词决定何时退出。在 Qwen3-1.7B 上，作者比较了两份训练上限分别为 2 轮和 8 轮的权重。测试时各用自己的训练上限，每题抽样 32 次，AIME24–26 平均正确率分别为 **15.5% 和 16.2%**。只看按 8 轮上限训练的同一份权重，把测试上限设为 4、8、12 轮，正确率依次为 **13.4%、16.2%、16.2%**。收益在哪一轮趋平，要结合训练深度来读。只有终局奖励时，模型自由生成的解法缺少逐词参考答案，还要判断较早的一轮计算对后来的纠错有多少贡献。在部署端，TaH2 已在稠密模型上将不同深度的请求合批并测量用时。只循环中间层的稀疏模型还会遇到部分请求进入末段、其他请求继续调用中间层专家的情形。能省下多少时间，需要在相同作答质量和实际批量下计时。[TaH2 的训练方法](https://arxiv.org/html/2609.35748v1#S4.SS2) · [推理轮数对照，表 12](https://arxiv.org/html/2609.35748v1#A2.T12) · [实际批处理与延迟，表 2](https://arxiv.org/html/2609.35748v1#S5.T2)

### 长期收敛、实际工作深度和硬件收益

A separate half-depth control measured all seven checkpoints on 32 GSM8K questions, including prefill in the request time. In the 128-question generated-history cache test, fixed-depth Inkling scored 50/128 with first-loop KV and 115/128 with third-loop KV, versus 111/128 with full KV. The choice of loop matters even for a checkpoint that continues moving at late depth. [Half-depth measurements](study/results/convergence_infra/summary.csv) · [Complete solutions](study/results/convergence_infra/complete_answers.csv)

### FlashLoop on Ouro-1.4B

FlashLoop's published configuration combines sparse updates with cross-loop KV compression. On an L20X with a 4,096-token prompt and 16 output tokens, its KV allocation fell from 3,083 to 561 MiB and request time rose from 0.873 to 1.358 seconds. Full inference and FlashLoop scored 442/512 and 413/512 on ARC-Challenge (paired accuracy difference −5.66 percentage points, 95% interval −9.92 to −1.30). [FlashLoop paper](https://arxiv.org/abs/2609.29812) · [Hardware, settings and paired measurements](study/LOOP_INFRA_zh.md)

## 附录 D　专家权重存储、整题用时与服务吞吐

### 专家权重与工作缓存各占多少空间

权重容量和单步执行时间对应两种预算。稀疏层让每个文字位置只执行少数专家，但同一台设备或同一组设备仍需容纳整套专家库。一个 12 层的中段运行三遍，与三个各有专家的 12 层中段先后运行，可以有相同的专家调用次数。共享权重直接减少的是要存放的专家参数。若相隔 12 层后仍要从显存重新读入专家，每步的读取开销依然存在。若引擎把省下的空间用于保留更多请求的上下文，部署收益则可能首先体现在并发容量上。检验后一项，需要在相同质量和延迟要求下观察随请求到达率变化的服务能力。[推理中的容量与带宽，MLSys 2023](https://proceedings.mlsys.org/paper_files/paper/2023/hash/c4be71ab8d24cdfb45e3d06dbfca2780-Abstract-mlsys2023.html) · [Inkling 的等深度性能模型](https://people.eecs.berkeley.edu/~krishna/kernel/memory-networks-1.html#figure-17) · [DistServe 的延迟约束](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

Inkling 的 24 个语言层中，中间 12 层共享，每层为一个位置从 128 个专家中选 8 个。后轮可以从前轮传来的消息中提取信息，据此改变专家选择。运行一、二、三轮时，模型依次执行 24、36、48 层，每个位置相应调用专家 192、288、384 次。三种设置加载相同的权重。若给中间层额外两次执行各存一份专家，复制发布文件中的打包权重和量化尺度需要额外 **12.81 GiB**，复制本实验解量化后的 BF16 专家矩阵则需要 **45.56 GiB**。训练成本是另一个比较。发布方对未剪枝模型的规模定律外推表明，无循环模型要达到三轮循环版的验证损失，预计需超过后者 1.5 倍的训练计算量。[Inkling 架构与训练对照](https://thinkingmachines.ai/news/inkling-2-mini/#looping-design) · [两种权重表示的字节核算](study/results/inkling_moe/README.md#发布权重中的专家存储)

### 单卡在延迟要求内能完成多少请求

单卡部署同一份三轮 Inkling 时，可以让三轮共享专家权重，也可以为各轮分别存放数值完全相同的副本。两种存法均执行 48 层，700 道留出题逐题得分相同。共享时加载显存从 30.49 GiB 降至 17.64 GiB。单卡预算设为 37.75 GiB，每秒到达 8 条长请求时，各存一套与共享的达标吞吐分别为每秒 2.49 条和 7.73 条。达到延迟要求指首个片段在 3 秒内返回，随后片段平均间隔不超过 100 毫秒。预算放宽至 118.84 GiB 后，两种存法在相同到达率下均有 576/576 条按时完成。[服务回放与质量核验](study/results/inkling_serving/README.md) · [各档逐次记录](study/results/inkling_serving/repetitions.csv)

### 直接作答的整题用时

**同一份专家权重可以支持更深的计算。这笔计算是否划算，取决于正确答案数的增幅能否超过整批推理时间的增幅。** 我们让每种设置重新做完同一组 500 题。每批十题在同一张 GPU 上轮换五种设置，自由写到答案框闭合或停止。把全部批次用时相加，再除以答对题数，答错题所花的时间也计入成本。可变版从一轮到三轮多答对 **38 题**，正确答案数变为 **1.26 倍**，用时从 **53.6 秒**增至 **111.3 秒**，变为 **2.07 倍**。每个正确答案因此从 **0.365 秒升至 0.602 秒**。固定三轮版则从 33 题恢复到 187 题，正确答案数变为 **5.67 倍**，整批用时变为 **2.00 倍**，每个正确答案从 **1.906 秒降至 0.673 秒**。可变版展示了同一份权重在推理时可以换取的精度。固定版展示了训练好的三轮分工被截短时，一轮计算省下的时间可能抵不过丢失的答案。[整题计时与逐批数据](study/results/inkling_moe/README.md#算完全部-500-题的实际成本) · [配对成本区间](study/results/inkling_moe/full_cost_pairs.csv)

![MATH-500 上两份 Inkling 的正确率与整批用时，以及相同三轮内重选专家带来的正确率变化。](study/results/inkling_moe/tradeoff.png)

*左图数字为中间层执行轮数，横轴是相对各自一轮的整批用时，纵轴是全部 500 题的正确率，误差线为 Wilson 95% 区间。同色点线给出维持单轮每个正确答案成本所需的正确率。右图在同样执行三轮的条件下，比较每轮重选专家与沿用指定轮名单的正确率差，误差线为按题配对的 95% 区间。*

固定同一段输入和随后 16 个片段，两份模型在每批八题时，三轮相对一轮的用时分别为 **2.37 倍**（固定版）和 **2.40 倍**（可变版），注意力保存的键和值均从 **186 MiB 增至 372 MiB**。这里固定权重、改变执行深度，增加的缓存和时间都计入多算两轮的代价。若固定 48 次层执行，逐轮独立缓存的共享权重模型和逐层独立权重模型都需保存对应 48 次访问的状态。上面的单卡量化服务回放测量了缓存容量对并发的影响。这批结果来自有其他进程共享的单张 L20X 上的 BF16 实现。[等长工作量与计时](study/results/inkling_moe/hardware_pairs.csv) · [实际注意力缓存](study/results/inkling_moe/hardware.csv) · [vLLM 中的逐轮缓存](https://vllm-project.github.io/2026/11/20/inkling2-mini.html#serving-the-loop-in-vllm)

沿用首轮名单仍须执行全部专家调用，在每批八题的等长测试上，两版用时分别为正常重选的 **0.997 倍**和 **0.999 倍**（可变版、固定版）。[等长计时](study/results/inkling_moe/hardware_pairs.csv)

### 计算轮数相同，重新选择专家有什么用？

在 MATH-500 上，模型读完原题和给定的答案框开头，直接填写最终数学表达式，每个位置都取概率最高的片段。先看在中期训练接触过一至五轮的可变版。只用一轮答对 **147/500**，两轮答对 **167/500**，三轮答对 **185/500**。一轮到三轮有 62 题改对、24 题改错，净增 **7.6 个百分点**，按题配对的 95% 区间为 **4.0 至 11.2**。固定三轮版的对应答对数为 **33、93、187**。这里截成一轮是对三轮发布模型的消融，独立训练的一轮模型还需要自己的对照。[完整测试集与判分口径](study/results/inkling_moe/README.md) · [各轮成对翻转](study/results/inkling_moe/paired.csv)

三轮都算满时，如果第 2、3 轮沿用同一位置、同一层在首轮选出的八个专家，但按当前状态重新计算混合权重，可变版仍答对 **179/500**，固定版答对 **160/500**。允许每轮重新选择名单，分别净增 **1.2** 和 **5.4** 个百分点，配对 95% 区间为 **−1.2 至 3.6** 和 **2.2 至 8.6**。因此，在两份权重上，即便用同一批专家处理更新后的状态，额外两轮仍能提高正确率。固定版还从重选专家中得到可辨认的额外收益。[全部路由条件](study/results/inkling_moe/quality.csv) · [首轮专家与第二轮专家对照](study/results/inkling_moe/paired.csv)

模型开始写答案时，把每层三个名单中的专家编号合并。每层三轮一共调用 24 次专家，在全部 500 题和 12 个中间层上取平均，可变版用到 **11.20 个不同专家**，固定版用到 **14.08 个**。固定版换得更多，也在重新选择专家时多答对了题。在固定名单时，当前状态仍会改变专家的混合权重，注意力和跨轮消息也继续更新，因此保留下来的收益属于整个循环块。这项干预能量出重选专家对终答的贡献，识别具体推理步骤还需要同题的中间结果与后续作答证据。[跨轮专家编号与重合比例](study/results/inkling_moe/routes.csv)

### 只改变生成 KV 时的批大小与吞吐

**同一张卡同时写多份解法时，共享能增加多少吞吐？** 每个模型都关闭草拟，读完三个示例和一道原题后，每个位置算满该模型的全部轮数，由末轮选概率最高的文字片段。每个模型的两种设置使用同一张 L20X，进程分配上限均为 120 GiB，其中给注意力 KV 的预算均为 4 GiB。题文始终逐轮保存。对于已生成的位置，完整缓存保留各轮记录，两份 Ouro 的共享缓存只留第二轮，其余五份权重只留末轮。这套实现逐条读题，再让同一批请求同时解码。每个请求独立作答，整批每秒生成的 token 数是所有请求读题后新生成的文字片段数除以这批请求的解码秒数。首个片段在读题时选出，单列在端到端吞吐里。[批推理条件与复现方法](study/results/batch_kv/README.md)

Ouro-1.4B 给出了相同批大小与相同显存预算的两种比较。这一批的题文区按 384 个位置分配，每条占 288 MiB。再预留 128 个生成位置，完整缓存每条共占 384 MiB，共享后占 312 MiB，4 GiB 里分别能同时放 10 条和 13 条。**同为 10 条请求**，解码吞吐从 **220.5 升至 233.4 token/s**。每个位置仍计算四轮，每一轮仍对完整历史做注意力。共享减少了生成 KV 的保存和写入次数。在这套实现中，批大小相同时提速约 6%。**用足各自的容量**，共享在 13 条时达到 **303.6 token/s**。同为 13 条，完整缓存需要 4.875 GiB，共享需要 3.961 GiB。前者超过预设的 4 GiB 缓存池，需要分批处理。换成每条只生成 32 个片段，两者都能放 13 条，请求中逐轮保存的题文占比更高。再取独立的 64 道题，两种布局分别按选出的批大小写完相同的 8,128 个读题后片段，解码吞吐从 **204.6 升至 293.6 token/s（1.44 倍）**，计入读题的吞吐从 **192.0 升至 267.0 token/s（1.39 倍）**。按每份输出首次结束处评分，最多读 128 个片段，答对数为 **42/64 和 40/64**。[同批大小的实测曲线](study/results/batch_kv/curves.csv) · [相同工作量的复核](study/results/batch_kv/confirmation.csv) · [逐题评分](study/results/batch_kv/confirmation_answers.csv)

同一张卡把 KV 预算放宽到 32 GiB 后，Ouro-1.4B 生成同样长度时可同时放 **85 和 105 条**请求。两种布局都取 85 条，整批解码吞吐为 **1,963 和 2,038 token/s（1.04 倍）**。共享用到 105 条时达到 **2,462 token/s**，比完整缓存的 85 条高 **25%**。额外容量能转化成多少吞吐，取决于是否有足够多的请求一起执行。[32 GiB 缓存池复核](study/results/batch_kv/wide_pool.csv)

![七份权重在 4 GiB KV 预算下的整批解码吞吐曲线，每条请求生成 128 个片段。](study/results/batch_kv/batch_kv_128.png)

*每条曲线在该布局能放下的最大批大小处结束。* 每个点在同一张卡上预热后测两批，按总生成量除以总解码时间计算。下表的同批大小对照取两种布局都能运行的最大批。随后各自取扫参中吞吐最高的批大小，处理同样的 64 道留出题，计入最后一批剩余请求。正确率按这 64 份实际输出逐份截到首次停止或 128 个片段上限后评分。箭头依次表示完整 KV 和共享 KV。[128 片段曲线与 LaTeX](study/results/batch_kv/batch_kv_128.tex) · [32 片段曲线](study/results/batch_kv/batch_kv_32.pdf) · [所有测点和两次独立计时](study/results/batch_kv/curves.csv)

| 权重（共享轮 / 总轮数） | 最大批大小 | 同批大小吞吐比，共享 / 完整 | 64 题解码吞吐（token/s） | 64 题解码吞吐比 | 答对题数 /64 |
|---|---:|---:|---:|---:|---:|
| Ouro-1.4B（2/4） | 10 → 13 | 1.059× | 204.6 → 293.6 | 1.44× | 42 → 40 |
| Ouro-2.6B（2/4） | 5 → 6 | 1.023× | 55.6 → 68.0 | 1.22× | 47 → 45 |
| Huginn（32/32） | 3 → 4 | 1.035× | 46.0 → 64.6 | 1.41× | 18 → 20 |
| Parcae（8/8） | 28 → 34 | 1.008× | 163.5 → 182.9 | 1.12× | 0 → 0 |
| Dory（2/2） | 36 → 40 | 1.004× | 574.9 → 566.1 | 0.98× | 42 → 40 |
| Inkling 固定版（3/3） | 42 → 48 | 0.997× | 246.7 → 246.0 | 1.00× | 54 → 56 |
| Inkling 可变版（5/5） | 28 → 34 | 0.995× | 104.2 → 156.9 | 1.50× | 53 → 53 |

Parcae 两种布局在这 64 题上都得零分，因而只能用于比较吞吐。另在相同批大小下让两种布局各自写完 32 份解法，输出上限放宽到 256 个片段，记录每道题的改对、改错和配对区间。两份 Ouro 的较大样本质量对照还包括 512 道独立题目，两种权重共享后都少答对 13 题。[64 题逐题质量与区间](study/results/batch_kv/confirmation_accuracy.csv) · [32 题自然停止结果](study/results/batch_kv/accuracy.csv) · [512 题质量对照](study/results/supplement_pipeline/RESULTS.md#e2-which-change-affects-accuracy-latency-and-memory)

Dory 的结果说明，最大批大小增加后，给定任务也可能用时相近。完整缓存把 64 题分为 36 和 28 两批，共享后分为 40 和 24 两批，两边都需跑完整的两批解码。实测吞吐为 **574.9 和 566.1 token/s（0.98 倍）**。两版 Inkling 也可直接对照。固定版从 42 条增到 48 条，64 题仍分两批，吞吐比为 0.997。可变版从 28 条增到 34 条，64 题由三批减为两批，吞吐提高到 1.50 倍。两种布局各答对 53 题，其中两题改对、两题改错。[各模型的批次数与耗时](study/results/batch_kv/confirmation.csv) · [逐题质量](study/results/batch_kv/confirmation_accuracy.csv)

## 附录 E　训练与跨轮连接的补充对照

训练时在哪一轮学习，会改变同一模型各轮的表现。固定版 Inkling 从同一份权重出发续训，在固定三轮和混合一至五轮两种安排下，深轮状态回到三轮前附近的频率出现分化。固定训练好的权重，还可以直接检验后轮怎样利用前轮信息。Inkling 的消息门决定当前轮读入多少前轮状态，路由器则根据当前状态从每层的 128 个专家中选出 8 个。[同起点续训](study/results/inkling_schedule/README.md) · [消息门干预](study/results/inkling_schedule/phase_probe/README.md)

Ouro 的后训练、IFM 的短续训及相应成对权重用于说明各自条件下的训练效应。Inkling 改变训练输出轮次的对照只说明这份起始权重对续训的反应。各实验的训练预算、重复数和证据范围分别报告。[Ouro 后训练](study/RL_CHECKPOINT_DYNAMICS_zh.md) · [IFM 对照](study/PRETRAINING_DEPTH_WINDOW_zh.md) · [Inkling 续训](study/results/inkling_schedule/phase_probe/README.md)

### 小型循环语言模型的预训练对照（拟做）

**同样的循环架构，经过语言预训练以后，会不会自发学会把多给的轮数用于更长的链？** 复用项目已有的约 73 万参数循环语言模型和配对初值。一组在自然文本上预测下一片段，另一组在合成的多跳事实链上学习相同的预测目标，作为专门学习组合运算的对照。两组使用相同的模型、分词器、训练轮数上限和计算预算。合成组记录训练见过的最长链，测评时另生成事实表。自然语料中的潜在推理步数未知。给两组同样的格式示例，再用单跳和训练长度内的题确认它们会读题和作答。[已有小模型预训练设置及其状态测量](study/CONVERGENCE_CAUSES_zh.md)

结果用一张图报告。在训练范围内的短链和超出该范围的长链上，分别让两组模型直接作答，横轴为测试时循环轮数，纵轴为终答正确率，标出训练轮数上限，给出跨训练种子的差异。**同一道题超过训练轮数后还能否提高**衡量深度外推。**多给轮数能否帮助答对训练长度以外的链**衡量链长外推。若两组短链都能答对，只有专门训练组持续受益，才支持训练分布塑造这一倾向。若语言预训练组也受益，就报告使它出现的条件。若该组连短链也做不好，长链低分对归纳偏置的解释力有限。已有小模型实验测量的是预训练后的状态变化，以上多跳成绩有待测量。
