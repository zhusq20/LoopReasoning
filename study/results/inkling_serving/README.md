# 三轮 Inkling 的专家存储、服务吞吐与非循环 MoE 对照

[论文附录 D](../../../PAPER_STRUCTURE_8_SECTIONS_zh.md#d2-共享专家省下的显存能服务多少请求)使用单卡 NVIDIA L20X 的实测结果。模型处理的一个 token 是一次读入或生成的文字片段，可能是一个数字或一个词的一部分。

## 实测结果

同一份三轮 Inkling 的 700 道留出题逐题得分相同。共享专家的加载显存从 30.49 降至 17.64 GiB。在 37.75 GiB 的软件预算下，长请求三次均通过的最高到达率从每卡每秒 6 条升至 10 条，各自通过档的达标吞吐从 5.71 升至 8.61 条/秒。在相同的每秒 8 条下，达标吞吐从 2.49 升至 7.73 条/秒。118.84 GiB 预算下两种存法长请求均通过每秒 10 条，短请求在两档预算下均通过每秒 20 条。[各部署最高通过档](limits.csv) · [达标率曲线](serving-curves.pdf)

换卡后另取 768 条长请求，以每秒 8 条到达。紧张档两种存法分别为共享 768/768、独立副本 65/768 达标，宽裕档均为 768/768。非循环 Qwen 达到同一留出样本质量门槛。NVFP4 部署在两档预算下分别通过每秒 16 条短请求、4 条长请求。BF16 部署在宽裕档通过每秒 20 条短请求、10 条长请求，MATH-500 答对 311/500，共享 Inkling 答对 215/500。[换卡复核](confirmation.csv) · [留出集质量](quality.csv)

## 运行条件

每套服务占用一张卡，卡间独立推理，节点上同时运行其他实验条件。主回放中紧张档的 A、B 分别使用 6、5 号卡，宽裕档分别使用 3、4 号卡。复核在每一档内对调物理卡。CUDA 对进程报告计算能力 9.0。使用官方 Inkling vLLM 镜像中的 Hopper 模型实现。原镜像编译的 CUDA 扩展在本机首次前向报缺少可执行内核。正式实验统一使用同一组支持 SM90 的官方 nightly CUDA 扩展。镜像摘要、替换的四个扩展、wheel 校验值、模型 revision、权重分片 SHA-256、逐卡日志摘录与试装错误均已记录。[运行清单](deployment.json) · [vLLM 发布说明](https://vllm-project.github.io/2026/11/20/inkling2-mini.html)

三轮均独立保存 KV 和卷积状态。A 的三次中段执行指向同一组重排后的专家矩阵及量化尺度。B 在重排后逐张量复制第二、三套，在加载阶段逐字节核对值、核对三个存储地址互异，执行时按实际轮次选择。各层路由器、工作缓冲和非专家层均与 A 相同。每个中段层每套内核用专家张量占 573,309,952 字节，新增 24 套共 12.8145 GiB。服务端测得加载增量的差为 12.85 GiB。Qwen 的 NVFP4 版使用 Humming 四位路由专家，Qwen 的 BF16 版使用 Triton BF16 专家。各模型使用对应的原生注意力。全部服务关闭草拟和前缀缓存，每次最多调度 32 条活跃序列，单次最多处理 2,048 个输入或生成片段。延迟回放支持单条最长 4,352，质量评测为读完整文档支持 24,576。[布局修改](../../inkling_serving_layout.py) · [预设测试口径](protocol.md)

## 请求轨迹和指标

Azure 对话轨迹提供真实时间戳及输入、输出长度。保留原文件中最早满足筛选条件的 192 条短请求与 192 条长请求，源行号从表头后的第一条记录起计为 0。短、长请求实际平均输入分别为 347.5、2,808.6 个片段，平均输出为 35.4、27.4 个片段。回放用 Qasper 文档切片补足指定长度，各模型按自己的分词器截取指定 token 数。每个输出位置取概率最高的片段，定长回放忽略停止符，直到达到指定输出 token 数。输入排除输出，输出排除输入。到达率按首末请求间的 191 个间隔缩放，保持突发顺序。数据来源为 Stojkovic 等的 DynamoLLM，HPCA 2025。[轨迹切片](azure_trace.csv) · [数据、许可与论文](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)

客户端用单调时钟逐请求记录计划到达、实际发出、每个流式响应块的时间与片段数、最后完成时间。首片段时间包含排队，后续平均间隔为最后与首个片段的时间差除以输出 token 数减一。短、长的首片段上限分别为 1 秒、3 秒，后续平均间隔上限均为 100 毫秒。每次至少 173/192 条同时达到两个目标才算通过，一档负载需三次都通过。有效吞吐为达标请求总数除以各次从首个计划到达到末个请求完成的总秒数。峰值活跃数取引擎指标的采样最大值，抢占数取前后计数器的差。KV 容量为引擎按混合注意力及卷积缓存布局报告的等效 token 数，跨模型比较还应查看各自的块大小和运行曲线。[各次回放](repetitions.csv) · [逐档合计](rates.csv) · [最高通过档及相邻未通过档](limits.csv) · [主图](serving-curves.pdf)

逐请求复核包括两次换卡回放，以及在换卡后对接下来 768 条合格长请求的额外回放。768 条取自同一份原始轨迹，与主实验的长请求行号完全不重叠。各项阈值保持一致。[另取的长请求](azure_long_confirmation.csv) · [换卡和较长回放实测](confirmation.csv)

各档的原始包包含 192 条请求的输入长度、生成片段 ID、流式时间戳、超时或错误及服务端采样。每张卡分别预热短、长输入，并在同一轮重复中以相同的打乱顺序遍历负载。首轮用短请求 8、16、32、64 请求/秒，长请求 2、4、8、16 请求/秒。随后短请求补测 20、24，长请求补测 6、10、12。在同一时间窗口内重复的是相同轨迹，图上竖线给出三次实测最小值与最大值。最高通过档与下一未通过档给出本次测试的到达率分辨率。[逐请求记录](replay)

## 自由作答与评分

每份独立训练或量化的模型先在 20 道独立 GSM8K 题、20 篇 Qasper 训练论文上选择输出上限。B 沿用 A 的上限。全部使用非思考通道，数学要求写出解法和带方框的终答，文档问答要求简答及必要时回答 unanswerable。保留完整输入，不截断论文。留出集为完整 MATH-500 的 500 道数学题及 LongBench Qasper 的 200 道题、148 篇不同论文。非循环 Qwen 另测同一模型的 NVFP4 与 BF16 两种部署精度。每档实际输出记录模型的终止原因，触及上限的题照常进入分母。数学使用本仓库的方框提取与 Math-Verify 判分，文档衡量归一化的答案词汇 F1。质量要求按样本点估计判定。表中同时列出 10,000 次配对重抽的 95% 区间，数学按题、问答按论文抽样。[质量分数](quality.csv) · [相对共享 Inkling 的配对差值](paired_quality.csv) · [逐题输出、预算与开发集结果](quality)

自由作答耗时为按提示长度排序、每批最多 20 题的客户端批次时间之和，包含末条请求的等待时间。平均生成 token 数只计模型输出，包含实际生成的停止符。数学上限选定后，各模型的正确数、触及上限数和自然输出长度可以联合查看。定长轨迹的有效吞吐对应固定长度工作量，两种用时各自保留在结果表中。[评测程序](../../serving_quality.py) · [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) · [LongBench](https://huggingface.co/datasets/THUDM/LongBench) · [Qasper 开发样本来源](https://allenai.org/data/qasper)

## 同形状核验与显存读流量

两套核验服务器关闭图捕获并逐步运行。输入相同的 10 个片段，连续取八次最高概率选项。读题步记录所有输入位置的路由，随后七步记录实际增量位置的路由。每步对 48 层的实际专家 ID 张量和全词表分数的原始字节取 SHA-256。逐层记录还保存 128 个专家各自收到的位置数。A、B 的每个校验值和生成 ID 均一致。[核验摘要](identity.json) · [A 逐层结果](va-routes-logits.json.gz) · [B 逐层结果](vb-routes-logits.json.gz)

固定工作量的硬件计数独占同一张卡，先运行 A，再运行 B。每次从 256 或 2,048 个已读片段开始，同时运行 1 或 4 个请求。在单进程调度器中先入队整批，再执行各步，以保证两种布局的每次内核输入形状相同。每档预热后重复三次，每次包含一次整批读题和四次逐片段生成。CUDA 12.8 CUPTI 在模型输入到输出词表投影的整个前向区间，采集 `dram__bytes_read.sum` 和 `gpu__time_duration.sum`。每个区间只需一次采样，计时覆盖被剖析的 eager 前向。正式服务的首片段时间和后续延迟取自启用 CUDA Graph 的流式客户端。[固定工作量汇总](fixed_work.csv)[120 次前向的硬件计数](hbm.csv) · [固定形状生成 A](a-fixed-outputs.json) · [固定形状生成 B](b-fixed-outputs.json)

## 复算

在可运行上述模型的 vLLM 镜像中，把 `vllm/models/inkling2/nvidia` 指定为源目录。以下命令输出私有源文件副本，分别挂载到对应服务进程的同名文件。用 `--audit` 生成逐层核验版，将客户端和服务均可见的标记文件路径赋给服务进程的 `S6_AUDIT`，只在核验请求期间建立该标记。Qwen 使用原模型实现。

```bash
python study/inkling_serving_layout.py "$VLLM_INKLING_SOURCE" "$SHARED_IMPL"
python study/inkling_serving_layout.py "$VLLM_INKLING_SOURCE" "$EXPANDED_IMPL" --expanded
```

从仓库根目录运行服务。回放的 `gpu_memory_utilization` 分别取 0.27 和 0.85，质量用 0.85。单卡总量取 CUDA 报告值。Qwen 另外设置 `--gdn-prefill-backend triton`。每个客户端只访问一套已就绪、没有其他请求的服务。

```bash
vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" --served-model-name experiment \
  --dtype bfloat16 --max-model-len 4352 --gpu-memory-utilization 0.27 \
  --no-enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
  --max-num-seqs 32 --max-num-batched-tokens 2048 --generation-config vllm
python study/bench_serving_trace.py --name "$ARM" --port "$PORT" --weights "$MODEL" \
  --docs "$DATA/qasper.jsonl" --count 192
python study/bench_serving_trace.py --name "$ARM" --port "$PORT" --weights "$MODEL" \
  --docs "$DATA/qasper.jsonl" --count 192 --short-rates 20 24 --long-rates 6 10 12
```

在两档预算内分别对调 A、B 的物理卡，保持部署参数。对每套换卡后的服务运行以下两项复核。

```bash
benchdir=study/results/inkling_serving
python study/bench_serving_trace.py --name "$ARM" --port "$PORT" --weights "$MODEL" \
  --docs "$DATA/qasper.jsonl" --count 192 --short-rates 20 --long-rates 8 \
  --repeats 2 --out "$benchdir/crossover"
python study/bench_serving_trace.py --name "$ARM" --port "$PORT" --weights "$MODEL" \
  --docs "$DATA/qasper.jsonl" --count 768 --profiles long --long-rates 8 --repeats 1 \
  --trace "$benchdir/azure_long_confirmation.csv" --out "$benchdir/long_confirmation"
```

质量评测的数据目录包含 MATH-500 的 `test.jsonl`（本地名 `math500.jsonl`）、LongBench 压缩包的 `data/qasper.jsonl` 及 AI2 的 `qasper-train-dev-v0.3.tgz`（本地名 `qasper-dev.tgz`）。Inkling 客户端加 `--inkling`，展开版另加 `--budgets-from study/results/inkling_serving/quality/inkling/budgets.json`。预设输出目录和各模型标签见评分脚本。

```bash
python study/serving_quality.py --name "$MODEL_LABEL" --port "$PORT" --weights "$MODEL" --data "$DATA"
python study/score_serving_trace.py
```

固定前向的硬件计数使用 NVIDIA CUDA 12.8 的 CUPTI 样例头文件 `samples/common` 和 `samples/range_profiling`。用 C++17 编译共享库、链接 `libcupti` 和 `libcuda`，设置 `S6_COUNTER_LIB` 为共享库路径，`S6_AUDIT` 为本次测量独用的标记路径。将插入计数器的模型文件挂载到独立进程，分别运行两种专家布局。[CUPTI 计数区间](../../serving_hbm.cpp) · [固定前向程序](../../profile_inkling_serving.py) · [正常服务与逐层核验客户端](../../check_serving_prefix.py)
