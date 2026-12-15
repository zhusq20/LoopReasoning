# Inkling 2 Mini 配对实验复现

从仓库根目录执行，使用[第二轮实验环境](../README.md)与 [checkpoints.json](checkpoints.json) 中两个指定版本的权重。检查点路径和输出目录分开，两个版本共用固定三轮架构适配器。推理从本地加载，按文件核对 SHA-256。Transformer 的 Inkling2Loop 专用加载路径把量化专家权重解码到 BF16。两个模型的原始发布文件均保留，不向聊天模型借用分词器配置。

下载权重时将 W 设为模型根目录。已有对应文件时可跳过下载。

```bash
export PYTHONPATH="$PWD/study:$PWD/vllm-rlt"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - <<'PY'
import json, os
from pathlib import Path
from huggingface_hub import snapshot_download
models = json.loads(Path("study/results/review2/inkling_base/checkpoints.json").read_text())
for checkpoint in models.values():
    repo = checkpoint["repo"]
    path = Path(os.environ["W"]) / repo.split("/")[-1].lower()
    snapshot_download(repo, revision=checkpoint["revision"], local_dir=path,
                      allow_patterns=list(checkpoint["files_sha256"]))
PY
```

用空的逐条输出或同一次未结束的逐条输出运行。实验一支持从已完成的文字继续，完整重测须先另存之前的两个 stability.csv 文件。实验二会替换对应版本的原始数据。选择空闲 GPU，避免与计时实验共用同一块卡。

```bash
for task in math stability; do
  python study/review2_inkling.py "$task" base "$W/inkling-2-mini-base"
  python study/review2_inkling.py "$task" post "$W/inkling-2-mini"
done
python study/check_review2_inkling_format.py base "$W/inkling-2-mini-base"
python study/check_review2_inkling_format.py post "$W/inkling-2-mini"
python study/score_review2_inkling.py
python study/plot_review2_inkling.py
```

汇总读取先前实验一的两款 Qwen 对照和 Inkling 可变版的样本编号，另读取后训练版聊天模板下的逐轮概率，仅作格式参照。原七模型的汇总与本次补充实验分开保存。两份 math.json.gz 分别保存版本、输入校验值、前三轮目标对数概率、首选候选和逐步选最高概率片段的作答。beam.json.gz 保存第一轮搜索和重排，matched.json.gz 保存同题和匹配异题的数值对数概率。
