# Loop 迭代如何改变模型的推理

[论文草稿](ICML2027_THESIS_zh.md) 汇总主要结论。[实验说明](study/README.md) 给出各项实验的运行方法，并链接到逐轮测量、汇总表和图。

**论文补充（2026-12-15）**　[预测精化的定义、频率与逐题数据](study/results/prediction_refinement/README.md)。用完整答案的首轮偏好和后续概率增益衡量精化，比较同一批纠错题里精化迹象与先答出中间数的频率。见[论文规划](PAPER_STRUCTURE_8_SECTIONS_zh.md)第 3.4、4.3 节。

克隆本仓库后，在仓库根目录运行 `git submodule update --init -- vllm-rlt`，即可取得实验所用版本的推理引擎。随后在仓库根目录运行实验说明中的命令。

```bash
git clone --recurse-submodules https://github.com/zhusq20/LoopReasoning.git
cd LoopReasoning
```

[强化学习实验报告](study/RL_CHECKPOINT_DYNAMICS_zh.md)的训练脚本和完整作答评测配置引用同级的 `LoopRL/` 工作区，逐轮统计表保存在本项目内。

## Inkling 续训检查点

固定版和可变版 Inkling 各有四份第 96 次更新保存的权重。`three` 表示训练时每次运行三轮，`mixed` 表示每次运行一至五轮。文件名中的 `117` 和 `519` 是两次重复实验的随机种子。每份文件保存该次训练更新的参数，加载时需要对应的基础模型。[训练设置与测量结果](study/results/inkling_schedule/README.md) · [八份权重的 SHA-256 校验值](study/results/inkling_schedule/checkpoints.sha256)

用有读取权限的 Hugging Face 账号登录后，从本仓库根目录运行以下命令，下载两个模型的检查点并核对校验值。[检查点仓库](https://huggingface.co/zsqzz/AdaptiveLoop-Inkling-checkpoints/tree/b1ffa7cb298b649c5e0f467b58ce6215fa852556)

```bash
hf download zsqzz/AdaptiveLoop-Inkling-checkpoints \
  --revision b1ffa7cb298b649c5e0f467b58ce6215fa852556 \
  --local-dir varloop-fixed-training/inputs/inkling_schedule_weights
(cd varloop-fixed-training/inputs/inkling_schedule_weights && sha256sum -c checkpoints.sha256)
```

要从第 96 次更新继续训练可变版，在 `varloop-fixed-training/` 中运行 `sha256sum --quiet -c SHA256SUMS`，再按[续训计划](varloop-fixed-training/study/VARLOOP_FIXED_TRAINING_PLAN_zh.md)运行训练与评估。
