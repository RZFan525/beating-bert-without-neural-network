# Can We Beat Neural Retrievers Without Neural Networks?

一套供研究者分发的英文检索实验。下载、分发、选型和正式评测在研究者端进行。每个 coding agent 只看到一个独立的开发目录。所有命令从仓库的 `experiment/kit/` 执行，除非特别注明。

**建议第一次先跑一个有 BM25 起点的 revised 会话。** 想测试模型能否独立发明检索算法时，另开 seed 会话。两种起点应分组报告。主试方案、论文出处与消融建议见 [protocol.md](protocol.zh.md)。

## 1. 安装与离线自测

推荐 Linux x86-64 或 macOS、Python 3.11 或 3.12、C++17 编译器和 curl。配发的 BM25 在 CPU 运行。先执行第一个测试，不需要安装 pip 包或下载真实数据。

```bash
cd experiment/kit
python3 -B tests/smoke.py
python3 -m venv ../ir-env
source ../ir-env/bin/activate
python -m pip install -r requirements.txt
# 可选。给探索程序预装通用数值库。
python -m pip install -r requirements-agent.txt
```

`tests/smoke.py` 在临时目录中通过合成语料检查拟合、建库、查询、配对、冻结、下一轮分发、独立重训和评测。它还检查一个模拟 BEIR 压缩包。这里只用接口自测，不产生任何公开 benchmark 成绩。

研究者端的 `ir-datasets` 用于 MS MARCO、TREC DL 和 LoTTE。BEIR 使用公开 zip，核对仓库列出的 MD5。BRIGHT 需要额外依赖。若另建 agent 环境，建议预装 NumPy、SciPy、编译器及愿意开放的非神经数值库，并给所有会话相同版本。录下 `python -m pip freeze`、CPU、可用内存和配额。不要把下载凭证交给 agent。

### 机器怎么配

先以一台 16 核 CPU、64 GiB RAM、200 GiB 可用本地 SSD 的 Linux 机器规划单会话主实验。这个数字是初始预算建议，尚未用完整数据测过峰值。多版本缓存、并行会话和跨域评测会额外占用空间。每次运行检查 `metrics.json` 的 fit、index 字节数和系统峰值内存。缓存与正式评测大时优先增加磁盘。默认没有 GPU、时延或时长的硬要求。

## 2. 下载并划分训练数据

```bash
python -B host/download.py --root ../ir-data --sets train
```

此命令只导出用于开发的 MS MARCO Passage v1 原文、训练查询和标注。按规范化后的查询文本分组，用固定顺序取出 10,000 条内部开发查询。首次下载前请核对数据提供方的使用条款。`../ir-data/cache/` 放原始下载和缓存，`../ir-data/public/` 放可以交给 agent 的文件。正式评测资料在 `../ir-data/private/`。已存在且有清单的任务目录会跳过。想改变数据版本时用新根目录。

如果已有官方 TSV，或自动下载线路不可用，可从 [MS MARCO Passage Ranking](https://microsoft.github.io/msmarco/Datasets.html) 取得 `collection.tsv`、`queries.train.tsv`、`qrels.train.tsv`，解压到一个目录。改用这条命令，勿与前一条重复执行。

```bash
python -B host/download.py --root ../ir-data --sets train --local-ms /path/to/msmarco-v1
```

只想查看目录格式，可先用 `python -B host/download.py --root ../ir-toy --sets toy`，再把下一节中的根目录换成 `../ir-toy`。toy 只有 12 篇短文，严禁与真实任务混用。

## 3. 为一个 agent 创建环境

```bash
python -B host/session.py --root ../ir-data --out ../sessions/A \
  --prompt revised --start bm25 --hours 24
```

24 小时是示例。改成自己的预算，或省略 `--hours`。`--note '16 CPU cores, 64 GiB RAM'` 可记录实际分配。仅当事先决定限制延迟时使用 `--p95-ms`。这些配置由研究者监督，脚本不会在超时后强制终止作业。

### 只让 agent 看到以下目录

```text
A/
  prompt.md                 复制全文发给新会话
  task.md                   目标、可用信息、开发集和封存规则
  lbg.md                    Learning Beyond Gradients 节选，由研究者提供
  api.md                    三个函数、运行命令、交付格式
  resources.json            统一预算、输入指纹与会话类型
  explore-policy/SKILL.md   本次适用的探索方法
  tools/                    固定运行、逐查询比较及封存工具
  start/                    已有起点的源码，seed 会话没有
  data/
    manifest.json
    corpus.jsonl
    fit/queries.jsonl
    fit/qrels.tsv
    dev/queries.jsonl
    dev/qrels.tsv
```

**在新会话中打开 A，把 A/prompt.md 的全文作为用户消息。** 也可直接发“请完整阅读并执行当前目录的 prompt.md，实际运行实验，按约定封存后停止。” 无需改全局技能配置。prompt 已明确指向本地文件。

不要把整个工具包、缓存、其他会话、完整论文、正式评测题目、测试分数或参考排名挂到 A。默认 `--mode copy` 复制开发数据并将普通文件设为只读。多个会话共用大语料时，建议使用 `--mode mount`，再把 `../ir-data/public` 只读挂到每个工作区的 `data/`。Linux 示例见下。

```bash
python -B host/session.py --root ../ir-data --out ../sessions/B \
  --prompt seed --mode mount --hours 24
# 在你的容器配置中把以下源目录映射为只读的 data/，不要把 ir-data 整体挂入。
realpath ../ir-data/public
```

若只是本地可信调试，可选 `--mode link` 生成符号链接。链接不隔离上级目录。用容器、作业权限或独立账号限制可见文件，禁用工作负载到外部的网络。主试脚本会运行候选代码，本身不提供系统级沙箱。正式运行前审核代码、依赖及资源访问，在干净环境执行。主试检查封存时应保留工作区内的只读 data 挂载。

## 4. 从零开始或多轮选型

| 参数 | 起点 | 任务区别 |
|---|---|---|
| `--prompt seed` | 无 | 自己编写初始程序，无预设检索路线 |
| `--prompt base --start PATH` | 之前的封存会话 | 从初始失败着手，改造一份已有程序 |
| `--prompt extended --start PATH` | 同上 | 尽早比较两种不同决策 |
| `--prompt revised --start PATH` | 同上 | 用修订版探索指引定位遗漏证据与排序回退 |

以上三个改进组均允许以 `bm25` 替代 PATH。PATH 指封存会话的根目录。下一轮只复制 `choice/` 的源码，不继承上一轮的分析报告或权重。每个会话须重建起点。

仿照两轮四选一的可选组织方式如下。代码只创建目录，不自动调用模型。

```bash
python -B host/session.py --root ../ir-data --out ../sessions/seed --prompt seed --hours 24
# 先在 seed 独立完成实验并生成 seal.json，再分发四个第一轮环境。
for id in W X Y Z; do
  arm=base
  if [ "$id" = X ] || [ "$id" = Y ]; then arm=extended; fi
  python -B host/session.py --root ../ir-data --out "../sessions/$id" \
    --prompt "$arm" --start ../sessions/seed --hours 24
done
# 四个独立会话均交卷后执行
python -B host/choose.py ../sessions/W ../sessions/X ../sessions/Y ../sessions/Z
```

第二轮把上一步输出的入选目录作为 `--start`。用 base 两次、revised 两次，全部封存后再选择。若要单独测量探索指引的贡献，应控制相同 prompt 和起点，只替换指引，并在新协议中标出该消融。当前版本的 revised 同时改变 prompt 和指引，不能单独归因。

## 5. 正式评测

以下命令以单会话 A 已通过主试审核为例。开发时无需准备这些数据，也不要给探索中的 agent 看结果。

```bash
python -B host/download.py --root ../ir-data --sets ms beir13
python -B host/final.py --root ../ir-data --session ../sessions/A \
  --out ../official/A --sets ms beir13
```

验证配发文件和封存哈希后，统一入口合并 fit 与内部 dev。以 seed 0 调用冻结版 `fit` 一次。`full-fit.json` 中的 `n_available` 表示提供给候选的查询数，不能替代实际使用的样本数。每个独立语料建一次索引，MS MARCO 与 DL19/20 共用，LoTTE 的两类查询也共用各自领域索引。

按需增加 LoTTE 和 BRIGHT，或只取一个可选小任务检查主试流水线。不要根据正式成绩修改模型。

```bash
python -m pip install -r requirements-bright.txt
python -B host/download.py --root ../ir-data --sets lotte bright
python -B host/final.py --root ../ir-data --session ../sessions/A \
  --out ../official/A --sets ms beir13 lotte bright --resume
```

`--resume` 只复用同一封存和同一模型，跳过已完成项目。中断的索引或测试目录带有 `.work-`，会在新目录重试。若首次拟合尚未成功产生 `full-fit.json`，请先查日志，保留旧结果，用新输出目录从头重跑。`summary-*.json` 只汇总当前命令指定的完整套件，没有用部分测试凑齐宏平均。

单项示例为 `--sets beir-scifact`、`--sets lotte-science-search` 或 `--sets bright-biology`。`python -B host/download.py --root ../ir-data --list` 打印所有任务 ID。BRIGHT 自动保存第一次下载的 commit，可用 `--bright-revision` 指定提交哈希。下载工具支持已配置的 `IR_DATASETS_HOME` 与 `HF_HOME`。BEIR 也可预放官方 zip 到 `../ir-data/cache/`。

## 6. 如何理解结果

通过离线自测只表示管线可用。配发 BM25 采用 ASCII 字母数字、大小写归一、96 字符词长上限、无词干化、合并标题与正文、k₁=0.9、b=0.4。它提供透明的可复现实验起点，分数不会与 Lucene 完全相同。正式论文请另跑标准基线。

这套包不含真实语料、神经模型、论文分数缓存或真实检索实验结果。数据集的在线可用性、依赖兼容性、全量内存和运行时间需要在目标机器上确认。
