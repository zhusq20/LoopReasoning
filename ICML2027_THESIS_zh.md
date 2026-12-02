# 预训练循环语言模型的归纳偏置与逐轮计算

ICML 2027 论文主线

在已经读到的文字上再算一轮，模型会推进一步推理，还是重新衡量已有的答案？本文研究预训练循环语言模型的**归纳偏置**（inductive bias），即同一组共享层在许多新题上反复表现出的计算倾向。**额外轮数偶尔能推进多跳推理，但“一轮多推一跳”没有成为这些模型的一般规律。浅轮对隐藏状态的改动通常较大，多数时候保留或重新排列已有的下一词候选，少数改选足以改变后续解法。晚轮通常较少换词，保留首选时有些预测变得更确定，有些几乎不动。在常用轮数的末段，整题成绩的净收益也可能已经很小。** 这种前后分工在深轮状态仍持续移动的模型上同样可见。

这一倾向让模型在推理时有两种增加计算的方式。多写一步思维链（chain of thought，CoT），可以把中间结果写下来、换一种运算或回头检查。多算一轮 loop，则在写出下一个文字片段前，用同一组参数再更新一次已有状态。两者可以在同一份解答中互补。在 Ouro-1.4B 的 512 道 GSM8K 复核题上，把已生成文字的缓存改为跨轮共享，同时让浅轮草拟、深轮核验，每获得一个正确答案所用的 GPU 时间减少了 41%，整题正确率的点估计下降 2.54 个百分点。

基础预训练权重的主要证据来自两份 Ouro、Huginn 和 Parcae。单列两份经过后训练的 Inkling，区分可变轮数版和固定三轮版。Dory 的常用两轮只提供一次相邻更新。公开成品模型的比较能描述学到的倾向。进一步归因于哪种训练数据、目标或架构，需要成对训练对照。[模型与权重说明](study/README.md) · [成对预训练权重的对照](study/REAL_LOOP_PATHS_zh.md)

## 从专门训练的算法到预训练模型的实际行为

经过大规模语言预训练后，模型是否也会自发地把下一轮用于下一个推理步骤？Fan 等在算术和算法任务上研究能否处理比训练样本更长的输入。Kohli 等在受控训练中展示，增加循环能帮助组合训练时未见的更长事实链。InfiLoop 在数独上把测试时迭代延长到远超训练的范围，仍能提高正确率。对于预训练模型，训练语料中最长的推理链通常不可知。我们直接比较同一道新题在不同轮数下的答案，并检查收益能否随链长稳定延续。[Fan 等，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/25cc3adf8c85f7c70989cb8a97a691a7-Abstract-Conference.html) · [Kohli 等，COLM 2026](https://arxiv.org/abs/2604.07822) · [InfiLoop](https://arxiv.org/abs/2610.11570)

**多给几轮，没有在所测预训练模型上带来稳定的逐跳外推。** 在 MQuAKE 的真实两到四跳问题上，把各模型的参考轮数翻倍，更长的链没有得到一致收益。例如 Ouro-2.6B 从 4 到 8 轮，两跳题准确率持平，四跳题下降 4.1 个百分点。在 714 道数学原题上，按参考解法的算式条数分组，解题步数增加时，多数权重的正确率没有持续到更晚轮次才进入平台。这里的参考轮数按模型确定，Huginn 的 32 轮和 Parcae 的 8 轮是训练平均值，超过均值仍可能落在训练分布内。[真实事实链的逐跳对照](study/KHOP_zh.md) · [数学题按解题步数统计](study/results/loop_roles/summary/exp4_steps.csv)

可变轮数版 Inkling 给出了正例。在 256 条真实两跳链上，从 1 到 5 轮的正确率提高了 12.5 个百分点。原题比直接给出中间实体时多提高 **9.4 个百分点**，配对 95% 区间为 **2.7 至 16.4**。这个增益在中期训练覆盖的 1–5 轮之内。从 5 轮加到 10 轮，发布方的六跳查表题仍从 **32.1% 提高到 43.4%**。我们独立构造的查表题上，同样取六跳、同样从 5 到 10 轮，正确率是 **30% 到 29%**。另一个 1,200 题确认集的各跳等权平均增益为 **0.5 个百分点**（95% 区间 **−1.4 至 2.4**）。深度外推可以发生，其收益也会随题目分布改变。[真实两跳与独立确认集](study/RESULTS_zh.md) · [同跳数比较](study/KHOP_zh.md) · [Inkling 发布方的逐跳结果](https://thinkingmachines.ai/news/inkling-2-mini/#mini-multi-hop-lookup)

**一个与这些结果相符的解释是，下一步是否还要做同一种事。** 六跳查表题里，拿到一个名字就可以去下一张表再查一次。只要后续轮让下一项对应关系更容易读出，就有机会改对终答。在独立的三跳题上，可变版 Inkling 从 1 到 5 轮时，第二、三跳实体都逐渐更容易从答案位置读出，两个读数同时增强。数学题的下一步却可能要换一种运算、改走另一条解法，或者决定可以交卷。加强已有候选，既可能纠正犹豫中的选择，也可能让模型坚持原来的错误。在科学选择题 ARC-Challenge 上，Ouro-2.6B 从 4 到 16 轮正确率由 94.5% 降到 81.2%。这些结果与循环可以重复应用已学运算的解释相符。要确定模型在哪一轮实际利用了哪一跳，还需要看到先前得到的实体怎样影响后来的答案。[中间实体的逐轮读出与干预](study/RESULTS_zh.md) · [通用任务的深度对照](study/results/depth_contrasts.csv)

## 浅轮改动通常较大，深轮仍可能持续移动

模型读到同一段文字时，每轮都会更新一组交给下一轮的向量，即**隐藏状态**。我们用本轮移动的距离除以上一轮状态的长度来衡量改动大小。**不动点**指同一状态再经过一次相同的循环仍保持原样。一次更新从 50% 缩小到 10%，只说明这一步走短了。若以后每轮仍移动 10%，就需要继续追踪它去了哪里。

![Change in the full hidden state on the next loop pass across seven models.](study/results/loop64_fixed_point/loop64_fixed_point.png)

*图中每条线表示固定题文后，再算一轮会移动多远。* 模型读完 8 道 ARC 科学题和 8 道 GSM8K 数学题，停在作答提示处，观测期间不续写。各轮取每题完整状态相对位移的中位数。大点标出常用轮数后再走一步的幅度，Huginn 为 0.80%，固定版 Inkling 为 83.87%。从第 64 轮一直看到第 128 轮，Dory 和 Parcae 各有 16/16 题的每一步都小于 1%，Huginn 有 13/16，两版 Inkling 均为 0/16。[逐轮图与逐题计数](study/results/loop64_fixed_point/README.md)

在 48 道 GSM8K 原题上，每份模型自己生成回答。每个位置的各轮都看相同的已写文字，预测下一个 token，即模型一次处理的文字片段，可短至一个数字或一个词的一部分。比较各轮概率最高的片段，实际续写则按常用末轮的分布抽样。在有至少两次更新可比的六份权重中，**四份基础权重和 Inkling 可变轮数版的末次状态位移中位数均小于首次，六份权重的末次换词率均低于首次**。固定三轮 Inkling 是关键例外，其位移由 47.8% 增至 110.5%，换词率仍从 19.9% 降到 18.5%。这组数据比较各自常用轮数内的首末更新，中间各轮可以起伏。[逐模型的首末更新](study/NATURAL_PROFILE_zh.md)

**为什么两版 Inkling 有时看起来每三轮又接近了？** 仍用图中的 16 题，把每份模型自己的第 64 轮完整状态记为 $H_{64}$。每题用第 1 轮到 $H_{64}$ 的距离作单位，再对题取中位数。固定版在第 **58、59、60** 轮离 $H_{64}$ 的距离依次为 **0.231、0.824、1.209**，第 **61、62、63** 轮又走过 **0.221、0.820、1.204**。可变版在相同六轮分别为 **0.151、0.197、0.160** 和 **0.200、0.152、0.222**。固定版每隔三轮出现的低点确实与可变版处在相近的相对距离，但固定版在中间两轮大幅走远，可变版一直在较窄的范围内波动。两条曲线各有自己的参照状态与距离单位。[逐轮距离与图](study/results/loop64_distance/README.md) · [原始数表](study/results/loop64_distance/curves.csv)

两次离同一参照点一样远，也可能走到了不同位置。直接在每题上比较当前状态与一至五轮前的状态，固定版有 **15/16** 题离三轮前最近，在另抽的题上复现为 **45/48**。可变版在原样本上只有 **2/16**。这给出了固定版在观测范围内近似三轮往返的证据。Blayney 等发现，多份模型反复运行到循环块内的同一层时，其状态会趋稳。固定版 Inkling 每次运行完整个循环块后仍反复走远，构成了将这种不动点解释推广到所有模型的反例。某个更新函数存在不动点、一道实际题能否走到那里，以及深轮是否仍有助于作答，是三个不同的判断。[逐题返回检验与独立复核](study/results/loop64_distance/inkling_summary.csv) · [延长到 128 轮的观测](study/results/loop128_distance/README.md) · [Blayney 等，NeurIPS 2026](https://arxiv.org/abs/2604.11791)

## 早期偶尔推进解法，晚期更多保留并调整已有预测

**浅轮多在已有候选中选择，偶尔可见一步计算。** 让模型读完来自 GSM8K 和 SVAMP 的 714 道数学原题，停在“答案是”后。分别让每个位置只算指定轮数，每次都取概率最高的片段，直到写出完整整数。Ouro-2.6B 在弹珠题上只算 1、2、3 轮时分别答 **120、250、270**。250 是 5 盒各 50 颗的总数，270 再计入新得的 20 颗。该模型有 **27/714** 题先写出参考中间数、随后首次写出终答，打乱同类题的中间数标签后平均有 9.7 题。看全部 714 题的答案首片段，Ouro-2.6B 从第 1 到第 2 轮有 **407** 题保留首选，**273** 题改选第一轮已排前五的片段，仅 **34** 题改选前五以外的片段。七份权重按同样口径统计，保留首选或改选原前五的比例为 70.4%–98.5%。这里的“精化”指下一片段的候选排序。仅看答案的开头会低估后续数字的变化。中间数先出现，也仍需证据说明后轮实际用过它。[完整答案与打乱标签对照](study/LOOP_ROLES_zh.md) · [相邻轮的选词与改对计数](study/results/loop_roles/summary/exp1_transitions.csv)

**额外的早期循环有时会改变模型要不要重新检查已经算出的结果，从而省去整段重复推理。** 可变版 Inkling 在堵车题上已经写出 $x=5$。同一处，第一轮最想接 `But`，第三轮最想接 `Need`。分别接上这两个词，此后都用三轮逐次选概率最高的片段，一条路回头列方程，另一条路准备提交答案，草稿续写相差 **103 个 token**。公交题上的同一做法只相差 **1 个 token**。长度包括接上的词和后续草稿正文，排除题目、正式答复和停止符。看随机抽取的全部 12 题，从每个位置算一轮改为三轮，草稿平均少写 96.5 个 token，其中 61.9 个来自少写已经说过的内容。在 1、3、5 轮三种设置下，这 12 题最终都答对。[分叉续写与逐句统计](study/INKLING_DRAFT_DYNAMICS_zh.md) · [自然生成的完整答案](study/INKLING_REASONING_LENGTH_zh.md)

**晚轮对成绩的边际收益可以很小。** 在 MATH-500 上，Ouro-1.4B 基础模型读完原题，从头写完整解答，每个位置都在指定轮数按完整词表、温度 1 抽样。同一批 500 题，每个位置算 2、3、4 轮分别答对 **196、340、349** 题。多用第三轮净增 144 题，再用第四轮净增 9 题。各深度每题采样一份解答，分别有 1、51、53 题写到生成上限。另在 714 道直接作答的数学题上，每步取概率最高的片段，Ouro-2.6B 从第 3 到第 4 轮有 **33 题改对，17 题改错**。超过常用轮数继续运行，Ouro-2.6B 从 4 轮的 **32.6%** 降到 16 轮的 **26.2%**，固定版 Inkling 从 3 轮的 **64.0%** 降到 12 轮的 **33.1%**。晚轮平均收益小，仍容许个题改对、改错乃至整批退化。[MATH-500 逐轮成绩与生成上限](study/results/rl_checkpoint_dynamics/answers.csv) · [直接作答的完整答案与翻转数](study/results/loop_roles/summary/exp1_transitions.csv)

**“锐化”要说明对什么量、在哪些位置发生。** 在每个自然生成位置，首选保持、其概率上升、整张词表的概率更集中（熵下降），就记为一次输出锐化。下列比例的分母均为各模型在 48 题上的全部实际生成位置，包括生成的停止符。Ouro-2.6B 在第 3→4 轮的全部生成位置中有 **97.8%** 保留首选，**53.5%** 满足锐化，若要求首选概率至少上升 1 个百分点则为 **12.7%**。Huginn 第 31→32 轮三项分别为 **99.6%、46.7%、5.9%**。所以跨模型最稳的结论是“深轮多保留首选，部分位置继续锐化”。“多数深轮都在锐化隐藏状态”仍是更强的假设。若要检验隐藏状态本身，可以固定浅轮的首选和次选，用同一输出读出器测量两者的分差随轮数怎样变化，并在归一化后的状态上复测，以区分状态变长和方向改变。应分别报告分差增大、减小、几乎不动和首选改变的位置比例。现有 Inkling 答案位结果也提示，简单把第一轮分布整体调尖，最多解释第 1 到第 5 轮平均分布差异的 21.2%。[按轮次和位置统计](study/results/natural_profile/by_loop.csv) · [整体调尖的对照](study/CODA_TRAJECTORY_zh.md)

## Loop 与思维链怎样分配推理时的计算

CoT 每写下一步，都能把新的事实、算式或疑问留给后文，解法和长度可以随题改变。Loop 在相同文字上重复计算，省去了写出一步再读回的过程，但能利用的仍是已有文字和上一轮留下的状态。堵车题中，CoT 把算出的结果留在了前文，接下来的 loop 影响模型会不会再写一遍验算。节省下来的文字能抵消多少额外循环计算，取决于每个位置多算的成本。[自然生成时的草稿、答案和选词](study/INKLING_DRAFT_DYNAMICS_zh.md)

**Can a shallow loop write the next token early enough to save time?** After reading a math problem, each checkpoint starts a solution using its highest-probability token at every step. A shallow pass proposes the next token and its own full-depth pass verifies the proposal. The same draft depths transfer from GSM8K to MATH-500. On MATH-500, Dory accepts 95.1% of drafts and gains 1.02× in decode speed. TML-d24-varloop-research accepts 94.6% and gains 1.48×. Writing a token already takes Dory only two loops. How much work remains after a shallow prediction helps explain why similar acceptance can yield different wall-clock savings.

![Final-loop state change during decoding, draft acceptance, normalized output length and decode speedup.](study/results/infra_figures/speculation.png)

*Figure 1. Shallow prediction with full-depth verification.* For each checkpoint we measure the final update it actually executes while writing each token, from loop $T-1$ to loop $T$. The left panel averages the relative state change over 23 post-prefill positions per question and 32 questions per benchmark. Each model keeps the same color in both figures. The other panels report draft acceptance, tokens generated per full-depth budget of sequential loops, and measured decode speedup. [Metric, data and English caption](study/results/infra_figures/README.md#shallow-prediction-on-two-mathematics-benchmarks) · [Dory implementation controls](study/results/dory_decode/README.md)

**Which earlier positions can share the final loop’s keys and values?** Seven checkpoints read the same three examples and 128 GSM8K questions. Keeping each loop’s prompt KV and sharing only the generated history saves 9.7–29.7% of resident attention KV at the observed stopping lengths. Among the six checkpoints with nonzero baseline accuracy, five have a net change of one question in either direction (0.8 percentage points), and TML-d24-varloop-research gains four (3.1 points). On Ouro 1.4B, per-loop KV gives 75.0% accuracy, output-only sharing gives 74.2%, prompt-only sharing gives 4.7%, and sharing both gives 0.0%. TML-d24-varloop-research favors prompt-only sharing on this sample (89.8% versus 82.8% for output-only). Parcae scores zero even with independent per-loop KV. For Ouro 1.4B the paired 95% interval spans −7.0 to +5.5 points, so this sample still allows a practically important loss. [Paired accuracies and memory](study/results/infra_figures/README.md#terminal-kv-sharing) · [Decoded answers and implementation controls](study/results/terminal_kv/zero_audit/README.md)

![GSM8K final-answer accuracy and attention KV memory saved when sharing the prompt, the generated history, or both.](study/results/infra_figures/terminal_kv.png)

*Figure 2. Retaining loop-specific KV for the prompt and the generated solution.* Each layer shares across its own loop visits. Accuracy counts final numerical answers over 128 questions. The right panel reports resident attention KV at the observed stopping length of each run, with a 16-position allocation block for the output. The companion table holds lengths fixed to isolate the saving due to the cache layout. [Figure, caption, data and LaTeX](study/results/infra_figures/README.md#terminal-kv-sharing) · [Terminal-KV reference protocol](https://arxiv.org/pdf/2610.06833)

A separate dual-proposal pipeline reaches 2.61–2.93× on the three checkpoints supported by the frozen local engine. In archived full MATH-500 solutions, Ouro-1.4B reduces mean decode time from 39.47 to 12.53 seconds with 230/500 correct in both arms at a 512-token cap. With both generated-history KV sharing and speculation enabled, an independent 512-question GSM8K run on Ouro-1.4B cuts mean whole-request time from 4.42 to 2.52 seconds, with accuracy changing from 412/512 to 399/512. This misses the prespecified two-percentage-point noninferiority margin. The evidence supports complementary ways of spending test-time compute. CoT can extend the written solution, and a shallow loop can lower the cost of producing it. [Paired full-solution results and stopping limits](study/LOOP_INFRA_zh.md) · [Per-model draft depths and pipeline coverage](study/results/infra_figures/README.md#evidence-behind-the-checkpoint-coverage)

## 小型循环语言模型的预训练对照（拟做）

**同样的循环架构，经过语言预训练以后，会不会自发学会把多给的轮数用于更长的链？** 复用项目已有的约 73 万参数循环语言模型和配对初值。一组在自然文本上预测下一片段，另一组在合成的多跳事实链上学习相同的预测目标，作为专门学习组合运算的对照。两组使用相同的模型、分词器、训练轮数上限和计算预算。合成组记录训练见过的最长链，测评时另生成事实表。自然语料中的潜在推理步数未知。给两组同样的格式示例，再用单跳和训练长度内的题确认它们会读题和作答。[已有小模型预训练设置及其状态测量](study/CONVERGENCE_CAUSES_zh.md)

结果用一张图报告。在训练范围内的短链和超出该范围的长链上，分别让两组模型直接作答，横轴为测试时循环轮数，纵轴为终答正确率，标出训练轮数上限，给出跨训练种子的差异。**同一道题超过训练轮数后还能否提高**衡量深度外推。**多给轮数能否帮助答对训练长度以外的链**衡量链长外推。若两组短链都能答对，只有专门训练组持续受益，才支持训练分布塑造这一倾向。若语言预训练组也受益，就报告使它出现的条件。若该组连短链也做不好，长链低分对归纳偏置的解释力有限。已有小模型实验测量的是预训练后的状态变化，以上多跳成绩有待测量。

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

## 附录 C　推测采样和逐轮 KV 的完整比较

### 长期收敛、实际工作深度和硬件收益

A separate half-depth control measured all seven checkpoints on 32 GSM8K questions, including prefill in the request time. In the 128-question generated-history cache test, fixed-depth Inkling scored 50/128 with first-loop KV and 115/128 with third-loop KV, versus 111/128 with full KV. The choice of loop matters even for a checkpoint that continues moving at late depth. [Half-depth measurements](study/results/convergence_infra/summary.csv) · [Complete solutions](study/results/convergence_infra/complete_answers.csv)

### FlashLoop on Ouro-1.4B

FlashLoop's published configuration combines sparse updates with cross-loop KV compression. On an L20X with a 4,096-token prompt and 16 output tokens, its KV allocation fell from 3,083 to 561 MiB and request time rose from 0.873 to 1.358 seconds. Full inference and FlashLoop scored 442/512 and 413/512 on ARC-Challenge (paired accuracy difference −5.66 percentage points, 95% interval −9.92 to −1.30). [FlashLoop paper](https://arxiv.org/abs/2609.29812) · [Hardware, settings and paired measurements](study/LOOP_INFRA_zh.md)

### 浅轮草拟与深轮核验能呈现哪些位置改变了选词

推测解码让浅轮先提出接下来的文字，再由运行到完整轮数的同一模型核验。Huginn 已讨论少轮草拟、多轮核验，LayerSkip 也在浅层退出模型上实现了这一做法。这里用这一规则衡量在不同作答位置上浅轮预测能被保留的概率。[Huginn，NeurIPS 2025](https://arxiv.org/abs/2502.05171) · [LayerSkip，ACL 2024](https://aclanthology.org/2024.acl-long.681/)

*额外一轮对当前词和后文各有多大作用？* **左图看当前词。** Ouro-2.6B 在同一批 264 道 GSM8K 题上准备写最终答案的第一个数字。只读原题和作答提示时，第 1 轮按自己的概率提出一个片段，第 4 轮按标准推测采样规则接受它的理论概率平均为 **35.0%**。读过参考解法、已经看到末步算式时，同一指标为 **92.6%**。两组各有 264 个位置，每题一个。**右图看留给后文的记录。** 注意力为已经写出的各个位置保存键和值（KV），供后文定位和读取信息。在另抽的 128 道 GSM8K 题上，题文照常保留各轮 KV，生成解法时每个位置都算满四轮、每步取概率最高的片段。只共享已生成位置第 1、2、3、4 轮的 KV，依次答对 **79、111、111、104** 题，保留各轮独立 KV 则答对 **112** 题。换成固定三轮版 Inkling，仅把共享来源从第 2 轮改到第 3 轮就净多答对 **17/128** 题。[图的 PDF](study/results/kv_rounds/loop_reuse.pdf) · [左图的逐位置统计](study/results/token_positions/by_position.csv) · [右图的整题统计](study/KV_ROUNDS_zh.md) · [推测采样规则](https://proceedings.mlr.press/v202/leviathan23a.html)

本节左图与下表采用同一批 264 道 GSM8K 题。补写解法普通词时，模型已经看过题面和参考解法的前半句。直接写答案首片段时，只看到题面和作答提示。每处都让两轮看同一上文。下表按标准推测采样计算单步接受率。对每个候选词取浅、深两轮概率的较小值，把这些值加起来，再按本类所有位置取平均。两轮各自独立抽一次得到相同词的概率是另一个量。[双方分布和位置计数](study/results/token_positions/by_position.csv) · [推测采样的接受规则，ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html)

| Ouro-2.6B 已读到哪里、接着预测什么 | 实际比较位置数 | 第 1 与第 4 轮各取最高概率，首选相同 | 浅轮按概率提出一个片段，第 4 轮接受的理论概率 |
|---|---:|---:|---:|
| 已读题面和部分参考解法，补下一个普通词 | 5,626 | 80.1% | 70.5% |
| 只读题面和作答提示，开始直接写答案 | 264 | 41.3% | 35.0% |

两行同时改变了可见文字和预测目标，差距刻画的是这两种使用情形。另可在模型自己生成的完整草稿上固定上文，比较早、晚两次更新。以 Inkling 可变轮数版自己用五轮写出的 12 份草稿为例，覆盖 2,734 个草稿正文位置，不含题目和停止符。每题等权，第 1 与第 3 轮首选一致率为 93.9%，第 3 与第 5 轮为 97.6%。[各题草稿来源、比较轮次和换词率](study/results/inkling_draft_dynamics/features_by_draft.csv)

本节的单位置概率随模型已读到的文字改变。正文图 1 在七份权重的固定长度解答开头统计实际候选和解码时间。完整解答的停止条件与计时另见 [Ouro 联合实验](study/LOOP_INFRA_zh.md)。

### 末轮 KV 共享能检验一个位置留给后文的信息何时可用

注意力在每层为前文每个位置保存两组向量，供后续位置定位和读取信息，合称 **KV**。Ouro 解码时采用的一个代表性做法是**共享已完成位置的末轮 KV**。例如前一个词已算完四轮，只留下各层第 4 轮的 KV。处理下一个词时，它的第 1、2、3、4 轮都从那里读取前一个词的信息，每一轮照常计算当前位置自己的 KV。逐轮缓存的基线则让第几轮读取前一个词第几轮的 KV。此前比较 vLLM-RLT 缓存布局时，`shared` 对已完成位置采用末轮语义。正文联合实验明确指定第 2 轮。`last_exited` 按轮保存，只在历史位置提早退出时用退出轮补足更深的读取。还有专门按首轮共享设计的模型，如 Mixture-of-Recursions。[引擎的逐词示例](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/docs/kv_layout_computation.md) · [Ouro，第 5.4.2 节](https://arxiv.org/pdf/2510.25741#page=18) · [Mixture-of-Recursions，NeurIPS 2025](https://arxiv.org/abs/2507.10524)

**已有工作的结果。** Ouro 表 14 专门比较生成阶段。在 GSM8K 上，逐轮保留、只留末轮、只留首轮的准确率依次为 **78.92%、78.85%、18.73%**。MATH-500 上依次为 **82.40%、80.40%、8.43%**。作者另测了读入题目时也复用 KV，在 GSM8K 上损失超过 10 个百分点。因此需要明确共享作用于题目还是已生成的文字。仅保留末轮能接近基线，说明这种读法足以支撑该设定下的作答。它没有测出前几轮的状态是否相同，也没有测出后轮是否在做多跳推理。[Ouro 原文表 14 与读入阶段对照](https://arxiv.org/pdf/2510.25741#page=18)

**首轮与末轮有差距，最大的改善出现在第 1→2 轮。** 在随机抽取的 128 道 GSM8K 题上，Ouro-2.6B 读题时保留四轮独立 KV，生成解法时每个位置也算满四轮，每步取概率最高的片段。只让后文读已生成位置的第 1、2、3、4 轮 KV，分别答对 **79、111、111、104 题**，完整缓存答对 **112 题**。主要对照第 1→4 轮改对 31 题、改错 6 题，净增 **19.5 个百分点**（配对 95% 区间 **10.9 至 28.1**）。第 1→2 轮改对 33 题、改错 1 题，净增 **25.0 个百分点**（**17.2 至 32.8**）。第 2→3 轮有 7 题改对、7 题改错。第 3→4 轮有 3 题改对、10 题改错，净变化为 **−5.5 个百分点**（**−10.9 至 0.0**）。第 2、3 轮的正确题数只比完整缓存少一题，这个样本仍不足以判定等效。[实验结果和误差区间](study/KV_ROUNDS_zh.md)

让所有条件逐词读完整缓存实际写出的同一段解法，再各自预测下一个片段。按题等权，后文只读第 1 轮或第 2 轮 KV 时，两种读法有 **95.36%** 的位置选同一片段。只读第 3 或第 4 轮时提高到 **98.58%**。在这批题上，第 2 轮留下的记录已经能让后文的选词和整题表现接近完整缓存，最后两轮留下的记录仍有可影响个题答案的差异。这项干预始终运行四轮，结论限于后文读取哪一份 KV，也不直接识别某一轮执行了哪一步推理。[逐题原始解法与结果图](study/KV_ROUNDS_zh.md) · [已有上下文深度先导](study/RESULTS_zh.md#额外循环在哪里起作用)

**跨模型能复现到哪里。** 增加 Ouro-1.4B、Parcae-770M 和经过后训练的 Dory-4B，对同一批 128 题测完各自常用范围的每一个共享来源。固定上文后，衡量与完整缓存选同一片段的比例。第 1→2 轮带来的增益比最后一次相邻换轮的增益大，Ouro-1.4B、Ouro-2.6B 和 Parcae 三份基础权重的差额分别为 **4.92、2.42、4.24 个百分点**，按题配对的 95% 区间均在零以上。Parcae 的一致率从第 1 轮的 **89.82%** 升到第 2 轮的 **94.22%**，到第 8 轮仍能升至 **99.13%**，说明后面较小的单次改善可以累积。整题正确率留下了不同的边界。两份 Ouro 只读第 2 轮时都只比完整缓存少答对一题。Parcae 用完整缓存也只答对 **1/128**，只能支撑选词层面的分析。原生两轮的 Dory 只读末轮比只读首轮净多答对三题，差值区间覆盖零。正文可用三份基础权重说明早晚 KV 对后文选词的作用，用两份 Ouro 报告基础模型上的数学解题收益，再用 Inkling 检验这种分工的边界。[四份权重的逐轮结果与区间](study/KV_ROUNDS_zh.md) · [跨模型配对图](study/results/kv_rounds/cross_model.pdf)

**后训练的 Inkling 给出了深轮仍能影响后文的例子。** 让固定三轮版与可变版都算满三轮，读题时保留完整缓存，只改变后文读取哪个生成轮次留下的 KV。固定版从只留第 1 轮换为只留第 3 轮，答对数从 **50/128 升到 115/128**，65 题改对、0 题改错。可变版同一对照从 **100/128 升到 112/128**，15 题改对、3 题改错。两份权重的净收益相差 **41.4 个百分点**（按题配对 95% 区间 **31.25 至 51.56**）。固定版仅从第 2 轮换到第 3 轮也净多答对 **17 题**，但它与完整缓存的逐词首选一致率从 **97.35% 降到 96.47%**。在学生人数题上，两种读法写出同样的算式 6 + 12 + 38，一个算成 46，另一个算出 56。可变版算满五轮时，共享第 1 至第 5 轮分别答对 **96、107、113、112、110 题**，完整缓存答对 112 题。第 4→5 轮净少答对 2 题，配对区间覆盖零。即使逐词选项大多保持，在固定版上末轮留下的记录仍能影响最终答案。先前在固定版观察到的较大末轮位移，与这里的行为结果来自两项不同测量，二者之间的因果联系仍待检验。[Inkling 的同轮数比较和五轮结果](study/KV_ROUNDS_zh.md#inkling-的同轮数对照与最后一轮的作用) · [人数题的原始解法](study/results/kv_rounds/inkling-2-mini/item_918.json)
