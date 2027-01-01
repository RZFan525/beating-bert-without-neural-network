# 研究者笔记 · Can We Beat Neural Retrievers Without Neural Networks?

本文件留在研究者端。以下是建议的实验设计，训练和数据限制按本项目设置。未运行真实语料实验。

## 研究问题与对照

**主问题**　在一个检索器的表示、训练、索引和查询阶段全部排除神经网络及梯度下降，允许 coding agent 用开发反馈写算法，它能在多大程度上接近神经检索器？结果中的“非神经”只描述最后运行的学习和检索程序。提出代码的模型具备预训练知识。单独报告用于发现算法的模型、总 token、时间、会话数、失败次数和费用。

建议先预注册开发指标和最终判据。官方分数不能用来挑会话。仅当主要指标、比较对象和评测范围都明确时才使用 beat，并分别说明胜出和落后之处。

| 层次 | 比较对象 | 解释 |
|---|---|---|
| 同一套配发接口 | 配发的 CPU BM25 | 排除额外标注或固定候选集的帮助。 |
| 传统首阶段 | Lucene BM25、仅用内部 dev 调参的 BM25、QL-Dir | 检查收益能否跨实现成立。 |
| 多步非神经 | BM25 + RM3、Rocchio | 单列反馈轮数、额外索引访问和端到端时间。 |
| 监督非神经 | IBM Model 1 词项翻译、IRST | 原始 IRST 用 BM25 召回后重排，需单列。 |
| 算法发现 | RankEvolve | 复用原方案时只在其留出任务上比较。另可按相同内部 dev 重新进化。 |
| 匹配标注的神经对照 | BERT-base 双塔，与候选共享训练查询、标注和非神经负例 | 相同标注仍有预训练知识差距，记录预训练来源。 |
| 稠密与多向量 | Contriever-MSMARCO、BGE-base-en-v1.5、E5、ColBERTv2、Qwen3 Embedding | 固定 checkpoint、query 前缀、最大长度和 ANN 参数。 |
| 神经稀疏 | uniCOIL noexp、SPLADE-v3、SPARSEUP-v2 | 区分学习权重与扩展的贡献。 |

建议加入三个消融。第一，保留检索算法但禁止使用查询相关性标签。第二，只用同一套候选文档比较排序。第三，将检索预算调到相近的延迟或候选访问量，再比较收益。若使用神经负例、蒸馏或生成扩展，另立对照组，不能归入纯非神经主结果。

## 划分与度量

- 拟合和开发只用 MS MARCO Passage v1。将 query 文本 casefold、折叠空白后分组。按 SHA-256 对固定前缀 `ir-v1:0:` 拼接规范化文本的 UTF-8 字节排序，保持同组查询在一起，依次取可容纳的组填满 10,000 条 dev。剩余 492,939 条用于拟合。保留原始文本。无额外隐藏训练子集。
- 开发选型按未取整的 MRR@10、Recall@100、Recall@1000 逐项比较，仍相同则按会话路径的字典序，提交路径应预先固定。若配置统一时延上限，优先检查达标。时间、进程和工作目录的权限由研究者控制。建议对入选的 `choice/` 在研究者端重放，核对排名。多轮反复使用内部 dev 会导致适应性过拟合，保留完整历史。
- MS MARCO dev.small 是公开的 6,980 条查询。报告 MRR@10、R@100、R@1000。TREC DL19 与 DL20 用同一语料，取已判定的 43、54 条查询。nDCG@10 按分级标签的线性增益，二值召回用 grade ≥ 2。其他任务默认 grade ≥ 1，未判定文档在评分时按零增益，分母为空时计 0。单项分数均在 0–1。
- BEIR 主表等权平均 trec-covid、nfcorpus、nq、hotpotqa、fiqa、arguana、webis-touche2020、quora、dbpedia-entity、scidocs、fever、climate-fever、scifact 这 13 项。每项只使用其 test qrels 对应的 query。过滤同 ID 的查询文档对。固定返回深度，过滤前多取一项。各项报告 nDCG@10、Recall@100。监督训练重叠的数据集另行标记。本表与含 CQADupStack 的 14 项或含 MS MARCO 的 MTEB 检索均分不直接横比。
- LoTTE 取五个 test 领域，Search 和 Forum 分别宏平均 Success@5，不加入 pooled。BRIGHT 限定 12 个短文任务，原查询，official excluded_ids 过滤，取 nDCG@10。只提供原查询与短文，禁用 gold reasoning、gold answer 和生成改写。保留数据 commit。发表前核对该版本评测器的判定细节。
- 在未见域仅允许固定程序读取无标注目标文档。明确标注简单语料统计与额外无监督拟合的差别。若要评估完全归纳式迁移，额外给出冻结所有词典和映射、只更新必要索引统计的版本。

## 成本和结论

以查询为单位导出名次及配对结果。比较 MRR、nDCG 和 Recall 时建议给每任务配对 bootstrap 区间，另列任务胜平负。宏平均先在任务内求均值。固定任务集的区间可以在各任务内有放回抽取配对查询后重算宏均值，注明不表示对全新任务的统计外推。多组检验要报告校正方式。

报告源码版本、硬件、线程、批大小、语料字段、精确或近似搜索、索引体积、峰值内存、建库耗时、延迟分位数和 QPS。工具给出单请求串行值，未覆盖并发吞吐量、峰值内存或成本。极小样本的 P95 不作部署依据。挖掘难例、调参和模型生成程序的成本也应记录。

### 评测边界

主试与开发进程必须分开管理。固定 API 在独立子进程运行代码，搜索入口只接收文本和 k。程序哈希只能发现事后改动，不能阻止偷看其他目录或伪造报告。正式评测前审阅源码和输入依赖，使用低权限、无网络、无密钥的隔离环境。敏感任务可把隐藏标签只放在独立评分进程可读的位置。脚本没有内置操作系统权限隔离。抽样对照独立实现或 trec_eval，尤其检查多正例、自匹配、并列顺序与缺失查询。

## 参考资料

以下链接用于研究者核查。任务文案、探索指南和方法说明为本项目重新撰写，未复制博客原文。设计沿用了独立会话、先记录候选、分歧对照、复验简化以及分开重训的结构。检索 API、指标、数据和时延设置均按本任务设计。

- Jiayi Weng 的 [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) 和 [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/)。
- ImageNet 6.3 的 [seed](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.3/seed.md)、[base](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.3/base.md)、[extended](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.3/extended.md)、[revised](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.3/revised.md)、[修订探索指引](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.3/revised/explore-policy/SKILL.md) 与 [第二轮配套说明](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.3/round-2/task.md)。
- [MS MARCO 官网](https://microsoft.github.io/msmarco/Datasets.html) · [ir_datasets 的 MS MARCO](https://ir-datasets.com/msmarco-passage.html) · [LoTTE](https://ir-datasets.com/lotte.html) · [BEIR](https://github.com/beir-cellar/beir) · [BRIGHT](https://huggingface.co/datasets/xlangai/BRIGHT)。
- [Pyserini MS MARCO 复现](https://castorini.github.io/pyserini/2cr/msmarco-v1-passage.html) · [Pyserini BEIR 复现](https://castorini.github.io/pyserini/2cr/beir.html) · [trec_eval 线性增益定义](https://github.com/usnistgov/trec_eval/blob/main/m_ndcg_cut.c)。
- [RankEvolve](https://arxiv.org/abs/2602.16932) · [RepLLaMA](https://arxiv.org/abs/2310.08319) · [SPLADE-v3](https://arxiv.org/abs/2403.06789) · [IRST](https://cs.uwaterloo.ca/~jimmylin/publications/Liu_etal_SIGIR2022.pdf)。
