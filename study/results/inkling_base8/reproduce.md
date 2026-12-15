# Inkling 2 Mini Base 实验记录

用第八份权重检查各项实验，论文、图稿及其排版文件保持原样。运行状态见 [进度表](progress_zh.md)。[发布权重清单](weights.json) 来自第二轮审稿实验，已核查每个文件的 SHA-256。Base、固定三轮后训练版和可变轮数版各占一行。这三份权重均以三轮为本次比较的默认轮数。对 Base 来说，超过三轮的推理都属于外推。

## 计量约定

token 是模型一次处理的文字片段，可短至一个数字或一个词的一部分。数值题读完题目、直接作答要求和 `The answer is ` 后，每次都取概率最高的 token，直到完成数值。候选覆盖率仍用原审稿实验的逐题分数与同组异题基线。合成查表和自然事实链分开评分。事实链读取原题、五个选项与 `Answer:`，每轮从带前导空格的五个字母中选分数最高者。精确率和区间按题或原分组汇总，不能把每轮视为独立的新题。

1. **图 7、15**。给定原文，用当前位置以前的文字预测原文的下一个 token。原文前段、后段、每一层以及整列干预保持原有定义。Base 复用固定三轮后训练版的全部 6,144 条跳过记录对应的文本，其中 3,072 条拆开前后段。后训练前后配对与八模型加三普通模型的共同样本另列。加速实现只复用首个受干预位置以前的层输出。在同一条 GSM8K 文本上逐一对照全部 156 个干预，每个位置的全词表分数逐位相等。详见 [核验](grid/reuse_check.json)。
2. **图 2e、6a–b**。220 条事实链各 128 轮，644 条单事实和 220 条提供桥接实体的题各 6 轮。计算正确率、按题组重抽的区间、连续三次相对位移低于 5% 的停止条件。没有触发停止的组没有停止准确率。跨模型相关性枚举八个模型的全部 40,320 个排列。Base 使用纯文本，后训练模型若使用了聊天格式，就不能把两者差异全部归因于训练。
3. **图 4、5**。模型只读原题和换行，按第 3 轮概率分布抽取下一个 token，一直写到停止符或 128 个 token。每个生成位置记录三轮的首选，用相同前缀重放 32 轮，另存实际生成记录。生成 token 数含停止符、不含题目。状态均值和主成分按原代码汇总。固定提示的 128 轮轨迹用 FP32 递推、FP64 计算距离。FP32 改用兼容的专家算子，初始 BF16 结果同官方模型核对。
4. **图 8**。32 个固定提示各 64 轮，按表 5 比较第 34 至 63 轮到前 1 至 5 轮的中位相对距离，第三个距离严格最小时计一次。使用 `closest3`。门控干预从第 4 轮起每隔三轮使用上轮的消息门。每个训练种子使用相同训练窗口，固定两、三、四轮各评估 96 和 192 次更新，混合一至五轮评估 96 次。测试使用 32 个独立窗口，每个预测 64 个原文 token。发布版和干预版都保留逐题数据。
5. **图 2a、表 3**。沿用 3,000 张表，每张两问。保留问题结束和作答前两个位置。报告作答前状态的共同读出器、逐轮读出器和打乱训练标签对照。训练、开发和测试分别为 2,000、500、500 张表。图 2c 按原输入合并系统说明与题面，追加换行和 `Answer:`。保留 1 至 10 跳和单独的 12 跳扩展，逐题运行 1、2、3、4、5、6、8、10 轮。最多生成 6 个 token，去掉停止符和首尾空白后严格匹配字母。首个 token 命中率及五选一另列。十二跳单独运行。为提速，用不同的卡分担一至十跳扫描的末尾两段，按排好序的批次首题下标分配区间 [4515, 4760) 和 [4760, 5000)。每批样本与补齐长度和顺序运行时相同，主任务跳过已经保存的批次。
6. **图 2b、2d、6c–d、表 2**。共用原 714 题。数学深度扫描对每个深度从头写出答案。原论文扫描同时把题面各位置与答案位置送入输出层。审稿版只送入作答位置。原论文代码取前 10 个候选，审稿代码取前 5 个候选，两者在最高分并列时可能选出不同首位。逐题固定分数、补齐符、候选数和输出位置范围分别核查。后训练前后比较采用原审稿版及其复跑。测量输出部分前后的相对位移时按原 714 题计算。总变差与状态位移的偏秩相关按原 450 题计算，控制题长、步数和数据集。
7. **图 3**。两跳主体替换先在三轮下筛选作答正确的留出题，用原种子抽取至多 150 条。桥接向量使用原开发集锁定的设置，在 88 个留出组的 176 个方向运行，同时比较文字替换和等长正交扰动。审稿版的状态替换和恢复仍单列。
8. **图 10**。Base 缺少后训练版的思考消息边界。采用原缓存实验的三个纯文本示范，把最后的数值句另起一行。读完新题的 `Q: …` 和 `A:` 后贪心写一行草稿，遇到换行、停止符或上限结束。用换行加 `The answer is ` 切换到答案。答案最多 16 个 token，必须结束并能解析为数值。草稿长度不含题目、切换文字和停止符。输入句点数等于该题该深度的实际草稿 token 数。题号、轮数和上限见 [输入与成本核验](budget/protocol.json)。这里的 FLOPs 是理论值，连续复用和重新建立缓存分列。2,048 代表上限，未停止的样本不可称为自然结束。
9. **图 11**。逐位置预测沿用 264 道给定题面与参考文字的数学题。128 题缓存比较使用三例提示和原 256 个 token 上限。硬件评测另用 256 题调并发、512 题验证，每个预算和方法均独立校准。按原优化版做一次确认测量。四种方法是完整缓存、推测解码、共享缓存和二者并用。延迟在 120 GiB 下独立扫描。吞吐统计实际发出的 token，含停止符、不含输入和被拒绝的草拟 token。独占卡采样，检查进程干扰。独立解码核验若有差异，以实际答案计分。保留软件版本和卡号供比较。

## 复跑

以下命令从仓库根目录运行。当前环境为 PyTorch 2.8.0+cu128、Transformers 5.24.1、Python 3.12、L20X。原硬件测量的软件版本见各自 environment.json。逐层数据使用本机 SQLite，备份归档在仓库同级的 experiment-runs，续训参数也保存在该目录。复跑前应使用新的输出目录，或先核对已有记录的版本。按任务设置 CUDA_VISIBLE_DEVICES，服务测量单独使用空卡。运行时让多项计算并行。若顺序复跑，请先在其他终端运行逐层测量，再执行等待归档的命令。前向曾在第 12,776 条提交后遇到显存不足，换卡复用同一数据库和设置续跑。最终核验确认前向和跳过的样本数、各模型配对、原文计分单元和逐层对照均齐全。

```bash
# 激活项目的 Python 环境。W 放置按模型名命名的权重目录。
export W=${W:-/dev/shm/lr2} T=${T:-/tmp/base8}
export BASE=inkling-2-mini-base
export P="$W/$BASE"
export INKLING_BASE_PATH="$P" HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/study:$PWD/vllm-rlt:/tmp/lr2/deps:/tmp/lr2/par:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$T/forward" "$T/skip" "$T/means"
python study/section5_grid_measure.py "$BASE" "$P" forward --cooperate primary --out "$T/forward/$BASE.db"
python study/base8_skip.py "$P" "$T/skip/$BASE.db" --cooperate primary
# 其他空卡可使用相同命令，将 primary 改为 helper。
python study/base8_grid.py "$T" --wait
python study/base8_compare.py --wait

python study/paired_multihop_convergence.py "$BASE" "$P" --batch 8
python study/score_base8.py facts
python study/measure_loop128_distance.py "$BASE"
python study/latent_positions.py "$BASE" --weights "$P" --batch 8
python study/mean_loop_states.py "$BASE" --weights "$P" --states-dir "$T/means"
python study/fit_movement_pca.py "$BASE" --raw-dir "$T/means"
python study/score_base8.py natural
python study/base8_training.py
python study/base8_phase.py states
python study/base8_phase.py outputs
python study/base8_phase_summary.py

python study/inkling_probe_bank.py --model "$BASE" --model-path "$P"
python study/bank_readout.py --model "$BASE"
python study/base8_scores.py probes
python study/base8_lookup.py "$P"
python study/loop_roles.py "$BASE" --batch 8 --verify
python study/base8_math_check.py "$P"
python study/base8_ties.py "$P"
python study/base8_single.py "$P"
python study/base8_math_tables.py
python study/base8_scores.py math
python study/base8_coda.py
python study/base8_controls.py "$P" ../experiment-runs/inkling_base8/MQuAKE-CF-3k-v2.json
python study/base8_scores.py subject
python study/base8_budget.py "$P"
python study/token_positions.py "$BASE" --weights "$P" --batch 4 --with-rollout
python study/base8_scores.py positions
python study/kv_rounds.py --model "$BASE" --init
python study/kv_rounds.py --model "$BASE" --batch 4
python study/score_kv_rounds.py --model "$BASE"
python study/base8_serving.py "$P"
python study/base8_service_scores.py "$P"
python study/base8_status.py "$T"
python study/base8_verify.py "$P"
```
