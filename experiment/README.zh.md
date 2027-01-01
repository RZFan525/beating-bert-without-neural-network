# Environment and Prompts

四个 agent 各有一份独立的工作目录和 Python 环境。下面的资源配置、中文 prompt 和探索规则都与封存时的文件一致。A 和 B 收到相同的材料，C 和 D 都拿到 BM25 源码。

| Agent | 当时的资源配置 | 原始 prompt | 探索规则 | 起始代码 |
|:--|:--|:--|:--|:--|
| A | [A 的环境](../programs/A/resources.json) | [seed](kit/prompts/seed.md) | [原版](kit/agent/original/explore-policy/SKILL.md) | 空目录 |
| B | [B 的环境](../programs/B/resources.json) | [seed](kit/prompts/seed.md) | [原版](kit/agent/original/explore-policy/SKILL.md) | 空目录 |
| C | [C 的环境](../programs/C/resources.json) | [extended](kit/prompts/extended.md) | [原版](kit/agent/original/explore-policy/SKILL.md) | [BM25](kit/agent/baseline/) |
| D | [D 的环境](../programs/D/resources.json) | [revised](kit/prompts/revised.md) | [修订版](kit/agent/explore-policy/SKILL.md) | [BM25](kit/agent/baseline/) |

每次启动时，我都发了同一句话。

> 请完整阅读并执行当前目录的 prompt.md，实际运行实验，按约定封存后停止。

四组还收到相同的[任务约束](kit/agent/task.md)、[检索接口说明](kit/agent/api.md)和[开发评测工具](kit/agent/tools/)。[英文翻译](prompts-in-english/)方便对照阅读。实验用的背景材料节选自 Jiayi Weng 的 [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/)，仓库用出处链接代替节选。仓库不含 Claude Code 对话、账户文件和运行日志。

## 硬件和软件

每组在 Slurm 上占用 16 个 AMD EPYC 7763 CPU 核和 128 GiB 内存。Claude Code 版本为 2.1.358，模型为 `claude-opus-5-6`，推理强度为 `max`。四份 Python 环境最初完全相同，共用以下构建材料。

| 材料 | 内容 |
|:--|:--|
| [Apptainer 定义](sandbox/agent.def) · [系统包版本](sandbox/image-packages.tsv) | Debian 13、GCC 14.2.0、Python 3.12.16 及 231 个系统包的版本记录 |
| [完整依赖锁](sandbox/python/agent.lock) · [安装清单](sandbox/python/agent.freeze.txt) | 63 个 Python 包，包括 NumPy 2.5.5、SciPy 1.18.1 |
| [精简依赖锁](sandbox/python/small.lock) · [环境构建脚本](sandbox/make_env.sh) | 四个最终检索器都只用 CPU，模型拟合和检索仅需数值库及编译器 |
| [容器启动](sandbox/sandbox.sh) · [Slurm 作业](sandbox/session.sbatch) · [启动设置](sandbox/site.sh) | 各组只读挂载训练数据，独立挂载工作目录、Python 环境和主目录 |

镜像定义沿用实验时的基础镜像标签。重新构建时，基础镜像和系统软件源可能已经更新，可对照原始版本清单检查。公开启动脚本移除了集群专有的 GPU 作业代理和跨节点临时盘迁移。B 曾在探索阶段试用 GPU，最终提交没有用到它。原始配置和 prompt 保留了当时的 GPU 说明。

## 在本地核对输入

从仓库根目录执行下面的命令。第一条用封存清单校验 88 份源码及各组的输入。后两条用合成数据创建四个工作目录，不会启动 Claude Code，也不需要下载检索数据。

```bash
python3 run.py check
python3 run.py data --sets toy --work work/demo
python3 experiment/prepare.py --root work/demo
```

在 `work/demo/sessions/A` 到 `D` 中可以看到每组收到的文件。目录里的 `data/` 是只读挂载点，启动容器后才能看到数据。生成的 `resources.json` 使用当前数据清单和可移植的 CPU 配置，原始硬件说明保留在上表。

## 重新搭建四份环境

在支持 Apptainer 的 Linux x86-64 计算节点上，从仓库根目录运行。实际实验需要单独提供 Claude Code 和账号。只想核对分数的读者可以直接去[笔记本核对指南](../results/README.zh.md)。

```bash
export ROOT="$PWD/work" SANDBOX="$PWD/experiment/sandbox"
python3 -m pip install -r requirements.txt
python3 run.py data --sets train
apptainer build "$ROOT/agent.sif" "$SANDBOX/agent.def"
bash "$SANDBOX/make_env.sh" A B C D
python3 experiment/prepare.py --root "$ROOT"
```

提交前按本地调度器调整分区、账户和时限，检查 [site.sh](sandbox/site.sh) 中的程序路径。每组独立提交，例如 `sbatch -J session-A "$SANDBOX/session.sbatch" A`。运行前检查[容器隔离设置](sandbox/check-inside)。工作目录在已有文件时会停止创建，避免覆盖实验。

开发时只开放 884 万段原文和 502,939 条有标注的训练查询，其中 492,939 条用于拟合，10,000 条用于内部开发。四组封存后，再合并两份训练数据拟合一次。MS MARCO 官方 dev.small、TREC DL 2019/2020 和 BEIR 的 13 个评测集都留到最后使用。详见[评测协议](kit/protocol.zh.md)。

[检索源码](../programs/) · [完整成绩](../results/tables.zh.md) · [English](README.md)
