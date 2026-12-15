# 三轮 VarLoop 与 Inkling 2 Mini Base 的原始测量

两组实验都在每轮的各层记录模型输出，再单独跳过某一层，观察对预测的影响。表中数字是 SQLite 数据库的记录条数。每条记录包含多个位置的测量，不能把记录数当作预测次数。

| 模型 | 常规前向记录 | 跳层记录 | 原始数据 | 汇总表 |
| --- | ---: | ---: | --- | --- |
| VarLoop 三轮 | 20,965 | 3,072 | [压缩分卷与校验值](varloop3/grid/raw/) | [逐轮逐层](varloop3/grid/cells.csv) |
| Inkling 2 Mini Base 三轮 | 20,965 | 6,144 | [压缩分卷与校验值](inkling_base8/grid/raw/) | [逐轮逐层](inkling_base8/grid/cells.csv) |

## 还原数据库

在仓库根目录用 Bash 运行以下命令。每组先合并同一数据库的全部分卷，解压后核对 SHA-256，再按实验脚本使用的目录结构放好。命令打印新建的临时目录，原有实验目录不会被覆盖。

```bash
set -euo pipefail
out=$(mktemp -d)
echo "$out"
for run in varloop3 inkling_base8; do
    raw="$PWD/study/results/$run/grid/raw"
    model=tml-d24-varloop-research
    if [ "$run" = inkling_base8 ]; then model=inkling-2-mini-base; fi
    mkdir -p "$out/$run/forward" "$out/$run/skip"
    for task in forward skip; do
        cat "$raw/$task".db.gz.* | gzip -dc > "$out/$run/$task.db"
    done
    (cd "$out/$run" && sha256sum -c "$raw/SHA256SUMS")
    for task in forward skip; do
        mv "$out/$run/$task.db" "$out/$run/$task/$model.db"
    done
done
```

还原后，[VarLoop 说明](varloop3/README.md)中的 `WORK` 对应 `$out/varloop3`，[Base 说明](inkling_base8/reproduce.md)中的 `T` 对应 `$out/inkling_base8`。两份数据库已含各自的测量结果，可以从汇总步骤开始。

## 其他逐题记录

- [Base 查表原始输出](inkling_base8/lookup/raw.tar.xz)保留各题的生成文本和选项分数。用 `tar -xJf study/results/inkling_base8/lookup/raw.tar.xz -C "$out"` 解包，可与[逐题评分](inkling_base8/lookup/cases.csv.gz)核对。
- [Base 的 KV 对照](kv_rounds/inkling-2-mini-base/)保留全部 128 题的单题文件。[重选并发后的测量归档](inkling_direct_retuned/reproduce.md)提供离线重算与逐表比对命令。
- [VarLoop 自生成解答](varloop_free/README.md)保留生成文本与逐轮读出。[改选分类](varloop_free/changes/README.md)提供逐次改选记录、抽样复核和两个候选各自的后续生成。

仓库保留测量结果、复算脚本和实验配置。模型权重、探针训练使用的隐藏向量缓存、分批计算的临时状态、进程日志和进程编号文件留在实验环境中。
