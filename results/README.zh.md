# 在笔记本上核对分数

[完整成绩表](tables.zh.md) · [逐题数据](per-query/) · [所有实测分数](scores.csv) · [配对比较](paired.csv) · [论文及公开成绩](published.csv)

## 只用 Python 核对

解压核对包，进入包含 `verify.py` 的目录。用 Python 3.10 或更新版本运行下面的命令。全程离线，只用标准库。

```bash
python3 verify.py
```

先看 C 那一行。MS MARCO 的 MRR@10 保留三位小数是 **0.370**，换到 BEIR，13 个数据集的平均 nDCG@10 是 **0.464**。最后应看到 176 组实测结果和 11 组 BEIR 均值通过检查。

[核对脚本](../verify.py)从每个查询的命中名次、相关段落数量和前十的相关性等级重算五项指标，再逐一比对[评测程序及 trec_eval 的存档](checks/)。11 个系统各有 40,311 条结果，包括 MS MARCO 官方 dev.small 的 6,980 条、TREC DL19 的 43 条、DL20 的 54 条和 13 个 BEIR 数据集的 33,234 条。两个引用公开数字的系统单列，核对脚本只检验实测结果。

## 一条结果怎么读

[逐题文件](per-query/)是 gzip 压缩的 TSV。每个数据集的查询都打乱顺序并重新编号。同一数据集内，各系统的编号一一对应，方便做配对比较。没有查询原文、文档正文、原始查询 ID 或文档 ID。

| 字段 | 含义 |
|:--|:--|
| `test`, `query` | 数据集名、数据集内的匿名行号 |
| `first_relevant_rank`, `hit_ranks`, `relevant` | 首个相关段落的名次、前 1,000 名内所有相关段落的名次、全部已知相关段落数。未命中时首个名次记 0，名次列表为空 |
| `gains10`, `ideal10` | 实际前十的非负相关性等级，以及按等级从高到低排出的理想前十。理想列表省略尾部的零 |
| `mrr10`, `ndcg10`, `recall100`, `recall1000`, `success5` | 原评测器保存的五个逐题分数 |
| `in_train` | 仅对 MS MARCO 标记训练集中出现过的规范化查询文本，共 51 条。脚本也核对剔除它们后的结果 |

例如 `hit_ranks` 为 `8,135`，`relevant` 为 2，第一条相关结果贡献 1/8 的倒数排名，前 100 条找回一半，前 1,000 条全部找回，前五条没有命中。TREC DL 的二值指标要求等级至少为 2，其他数据集至少为 1。nDCG@10 保留分级信息，以相关性等级本身为增益，按位置的对数折扣后再除以理想得分。BEIR 先分别算 13 个均值，再等权平均。

## 其他结果

- [原始精度和资源开销](scores.csv)包含每项测试的五个指标、查询时延、索引大小和构建时间。[资源表](resources.csv)另列四个程序在开发阶段和最终重训时的开销。
- [配对差值和 95% 区间](paired.csv)覆盖全部 55 对系统。核对脚本会重算 1,210 个点估计。区间来自原实验各 4,000 次配对 bootstrap 抽样。装好 NumPy 后可运行 `python3 results/significance.py C:BGE-base C:B` 重新抽样。公开行序已打乱，区间端点会有小幅差异。
- [单个系统的复核记录](checks/)包括每个指标的 95% 区间、独立评分和去除重复查询的结果。这里的区间来自 2,000 次抽样。
- [UPS 例子的几个版本](ups.csv)和[词权重例子](terms.csv)来自内部开发阶段。

## 从头运行检索

在完整仓库中可以用 [run.py](../run.py) 下载原始数据、训练、建索引和测试。该流程需要 Linux、编译器、较大的内存和磁盘，以及数小时以上的计算。已保存的数字足以核对计分，无法单凭它们还原原始检索列表或判断标注是否正确。数据由各自提供方分发，使用时请遵守其条款。

```bash
python3 -m pip install -r requirements.txt
python3 run.py data --sets train ms beir13
python3 run.py fit C
python3 run.py test C --sets ms beir13
python3 results/export.py --out work/check-C C
```

换成 A、B、D 即可分别运行其他程序。多线程重训可能造成小幅波动。[七个对照系统和调参记录](../baselines/) · [数据导出脚本](export.py) · [English](README.md)
