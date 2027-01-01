# Beating BERT without Neural Network

[English](post.md)

Jiayi Weng 的 blog [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) 带起了这波 Heuristic Learning 的热潮，大家似乎更多的聚焦在CV和Robotics领域，作为NLPer，非常好奇让frontier model不用神经网络，不用梯度下降，能否击败LLM前时代之王BERT。

说到启发式学习，我首先想到的BM25，一个简单的公式可以统治Information Retrieval领域这么多年，所以我觉得IR领域非常有潜力存在一个启发式学习算法来干掉Bert。

果然，我的claude code + opus 5.6跑了35个小时后成功干掉了BERT。

我用4个独立的agent和environment去探索。在 [MS MARCO 段落检索](https://ir-datasets.com/msmarco-passage.html#msmarco-passage/dev/small)上，最高一次的 MRR@10 是 **0.370**。[2019 年 BERT Large 的论文成绩是 0.365](https://arxiv.org/pdf/1901.04085)。当年 BERT 负责给 BM25 挑好的 1000 段文字重新排序。而我们的算法得自己从 884 万段里找。

我又测试了基于BERT改进的算法ANCE ([Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval](https://arxiv.org/abs/2007.00808)) 和 大规模预训练过的 [BGE-base](https://github.com/FlagOpen/FlagEmbedding)。四个Agent都赢了 ANCE（0.330），其中两个还赢了 BGE-base（0.352）。

## Heuristic Learning for Search

先拿个例子，带大家感受一下 Heuristic Learning 在 search 里是怎么用的。

上面那个跑了 35 个多小时的 agent，咱们叫它 B。我翻了翻 B 的实验计划，排在第一位的是这么一条搜索。

> how long does ups ground usually take

UPS 陆运一般要几天？

B 先写了个 BM25。搜出来的第一条，翻译成中文是这样的。

> UPS 预估的送达时间准吗？从加拿大寄到美国，走 DHL 要多久？UPS 寄个包裹通常要多久？

我问了它一个问题，它反过来问了我三个。

再看ground truth，第一句就给了答案。

> Ground shipping via UPS takes 1-5 days depending on your location.

一到五天，取决于你住在哪儿。就这么一句话，排在**第 14,573 名**。

换你来改这个搜索引擎，你会怎么改？

一个很自然的想法是，把 *how long does … take* 这些词去掉。你看，排第一的那段话之所以能拿这么多分，不就因为它把问题又问了一遍吗？

可要是只剩下 *UPS Ground*，我把问题换成“UPS 陆运要多少钱”，搜出来的东西岂不一模一样？

B 在动手改代码之前，先在实验计划里写下了自己的猜想。大意是这样。

**看到问题里的 how long，就去答案里找 days。至于答案里有没有 long，倒没那么重要。**

这事儿说起来挺自然。你问快递小哥“还要多久”，想听到的是“明天”“后天”“再等三天”。谁会等着听他说“多久”呢？

可我们总不能把“多久”配“天”、“多少钱”配“元”一条条写进代码里吧？

我们手上有 49 万多条查询，每条都配了人挑出来的答案。B 先让程序数一数，用户搜了 *long*，有多少答案也写了 *long*？换成 *ground* 呢？这样每个词都能算出一个分数。

怎么知道这招有没有用？B 在另外一万道练习题上试了两种改法，看看跟原来的 BM25 比，有多少道题的标注答案挤进了前十，又有多少被挤了出去。

- **删掉常用词。** 一个词要是在超过 10% 的段落里都出现过，就不要了。这样改，进来 102 道，掉出去 175 道。
- **从问答里学每个词该给几分。** 进来 370 道，掉出去 161 道。

第二个办法留下。接着，B 又让程序从那 49 万多条问答里学，用户没敲进搜索框的词，哪些反倒经常出现在答案里？这样，搜 *how long* 的时候，程序就有机会给 *days* 这样的词加分。

再搜一次 UPS。第 14,573 名变成了第 268 名。

我特意看了一眼第一名。还是那三个问号。

这下 B 有新问题要解决了。答案已经找回来了，怎么把它排到前面？

刚才我们一直在猜，用户搜了 *how long*，答案里可能会写什么？B 又把这件事倒过来做了一遍。

**假如这段passage正是用户要找的答案，那他应该搜索什么？**

我们也来猜一次。我随手编了两句话，每句话里只准选一个词，赌用户搜过它。你会选哪个？

> ① UPS Ground 在美国境内通常需要一到五个工作日。
>
> ② 这款咖啡机售价 99 美元，下单时可选 UPS Ground 配送。

第一句我会圈 *UPS*。第二句，我会圈“咖啡机”。

现在打开搜索框，里面是 *how long does ups ground usually take*。第一句猜中了，第二句没猜中。

两句话里，*UPS Ground* 都出现了恰好一次。可第一句专门在讲 UPS，第二句只是卖咖啡机的时候顺嘴提了一下。**同样命中了 UPS，我更愿意给第一句多加点分。**

启发式学习怎么学会猜？还是用那 49 万多条问答。把问题盖住，让程序给答案里的词挨个打分。一个词出现了几次，第一次出现在哪儿，旁边挨着什么词，都是线索。再揭开问题一看，就知道哪些词猜对了。这样练多了，程序就学会了给每个词估个概率，猜它有多大可能被人敲进搜索框。

B 还专门留了 3 万段文字考自己。去掉怎么猜都对和怎么猜都错的题，每段只许猜一个词。挑 TF-IDF 最高的词，猜中率是 39.4%。用 B 的办法，猜中率到了 **72.5%**。

当然，开头那三个问号里，我也能猜中 *UPS*。光靠这一招，还分不清一段话是在提问还是在回答。所以 B 在排搜索结果时，会看每段话里那些最有把握的猜测跟用户实际搜的词对上了多少，再结合其他线索一起打分。

到最后，标注员挑的那段话排到了第八。那第一名呢？

> 在美国境内，UPS 陆运一般要一到五个工作日。同一个州通常一天，横跨美国要四到五天。

要是我在搜索这个问题，读到第一名已经足够了。所以这个题来说，agent写的启发式学习算法搜出来的比ground truth还好。

这就是这次实验里 agent 在干的活。**读几条搜错的结果，猜哪里出了问题，动手改代码，再拿一批题看看，改对了多少，又改错了多少。** 这一圈跑完，下一步改什么，也由它自己决定。

## 到底能打到什么水平？

先说一个有点扫兴的细节。刚才那道题，满分 1 分，最后只得了 **1/8 分**。

MS MARCO 的计分程序会从上往下找第一段被标为相关的文字。排第一得 1 分，排第二得 1/2 分，排第八得 1/8 分，前十都没找到就得零分。把所有问题的得分平均一下，就是 MRR@10。

在训练集和开发集环境中迭代好，agent正式交卷时，我把四个 agent 的最终算法都锁定，再去用全部 502,939 条训练查询重新训练各自的程序，再拿出 MS MARCO 官方测试集的 6,980 道题去测试，这些题目agent没有见过。

![按 MS MARCO MRR@10 排序，C 得到 0.370，实测 BERT Large 为 0.369，BERT Base 为 0.349。BEIR-13 平均 Recall@100 分别为 0.633、0.654、0.652，四个 agent 中 B 最高，为 0.669。](docs/figures/overview.zh.svg)

*左边看第一条被标为相关的结果排得有多靠前。右边看 Recall@100。假如一道题有 10 篇相关文档，前 100 条结果里找到了 7 篇，这道题就得 0.7 分。我们先在每个数据集内取平均，再对 [BEIR](https://arxiv.org/abs/2104.08663) 的 13 个数据集等权平均。两列都越高越好，分数只在同一列里比。*

看到这个结果，我最先想问的是，BM25 要是好好调一下，能追上来多少？

我们真调了。试了 255 组参数，BM25 从 0.182 涨到 0.192。再让它从搜出来的前几篇里挑点词，带回去重搜一遍，这个办法叫 RM3。又试了 80 组，最后是 0.191。四个 agent 里，分数最低的 A 也有 0.342。

再往图的上半截看。跑了 35.6 小时的 **B 得了 0.365**，超过了我们实测的 [ANCE](https://huggingface.co/sentence-transformers/msmarco-roberta-base-ance-firstp) 和 [BGE-base](https://huggingface.co/BAAI/bge-base-en-v1.5)。跑了 63.9 小时的 **C 得了 0.370**，比 2019 年 BERT Large 的论文成绩高 0.005。

那把当年的 BERT 拉回来，跟四个 agent 一起跑呢？BERT Base 得了 **0.349**，BERT Large 得了 **0.369**。B 和 C 都显著超过了 Base。至于 Large，C 只领先了 0.001，B 落后了 0.004，两个差距都没有达到统计显著。再往上还有 SPLADE-v3 的 0.400 和 RankLLaMA-13B 的 0.452。

*ANCE 用的是 RoBERTa-base。我们用 [BERT Base 和 Large](https://arxiv.org/pdf/1901.04085) 的公开权重，给默认 BM25 的前 1,000 条重新排序。原论文用的是 MS MARCO 官方提供的候选段落。[SPLADE-v3](https://castorini.github.io/pyserini/2cr/msmarco-v1-passage.html) 和 [RankLLaMA-13B](https://arxiv.org/pdf/2310.08319) 引用公开成绩。RankLLaMA 也做了重排。它的 BEIR-13 Recall@100 没有可用的公开分数，图里用「—」表示。*

顺着 C 那行往右看。换了一批文档，改看前 100 条能找回多少相关文档，C 从四组里的第一变成了最后一名。这回 B 最高，0.669，超过了两个 BERT。

这次每个程序都可以读新文档、重建索引，但不给新的标注，也不重新训练。13 个数据集上，四个程序的平均分都超过了 BM25 和 ANCE，也都输给了 BGE-base。只有一个数据集，四个程序全赢了 BGE-base。

我去看了眼那个数据集，叫 Touché。第一名是 D（0.593）。有意思的是，连没调过参数的 BM25（0.583）也赢了 A、B 和 C。

[查看完整成绩，包括 TREC DL 和 13 个 BEIR 数据集](results/tables.zh.md)

## 四个 agent 各自想了什么办法？

我开了四个独立的environment和 Claude Code 会话。A 和 B 拿到的文件一字不差，从空目录开始写。C 和 D 拿到同一份 BM25，做实验的要求略有不同。每个会话我只发了一句话。

> 请完整阅读并执行当前目录的 prompt.md，实际运行实验，按约定封存后停止。


### A 把 BM25 里的 IDF 换掉了

1. **用标注重估词权重。** A 比较一个查询词在对应答案里和在全库里出现的概率，用两者的对数几率差替代 IDF。*much* 和 *cost* 在全库里差不多一样少见，搜它们时，答案也用这个词的比例却分别是 18% 和 82%，所以 *cost* 权重更高。
2. **两路召回。** 用新权重跑 BM25，取前 1 万段，再用统计翻译模型 IBM Model 1 补找最多 2,000 段。后者用 EM 算法从问答里学出词语的对应关系，搜 *dog* 也能找到只写了 *canine* 的段落。
3. **线性排序。** A 把词序、命中位置、相邻词等特征加权求和。它还对词共现矩阵做截断 SVD，用得到的词向量计算问题和段落的相似度。
4. **按问法重新加权。** 第二层把第一层的分数按特征拆开，连同 BM25 和翻译得分一起重新加权。权重随开头的疑问词、实词个数而变。
5. **伪相关反馈（PRF）。** 先假定前 20 段都相关，从中挑 30 个词加入原查询，再搜一遍。新找到的段落也交给前面两层排序器打分。
6. **局部重排。** 两批结果合并排好后，A 固定此时的前十，只给第 11 名及以后的段落按反馈词的匹配程度加分。

### B 从问题猜答案，再从答案猜问题

1. **查询改写。** B 用编辑距离找拼写变体，再用岭回归从单词和相邻词对预测答案用词。比如搜 *altitude*，就补上 *feet*、*sea*、*level*。
2. **加权 BM25 召回。** 根据原词在标注答案中出现的比例给它们分配权重，带上扩展词一起查倒排索引，留下前 6 万段。
3. **用广义可加模型（GAM）粗排。** 查询词命中了几个、彼此隔多远，各有一条从数据里学出来的打分曲线。把各项分数加起来，留下前 1 万段。
4. **加入反向预测做精排。** 第二个可加模型用上了前面猜 *UPS* 的办法，看每段话猜中了哪些查询词。它还参考相似问题的答案和其他候选段落，再用岭回归拟合的残差表修正排序器常犯的错误。

### C 用原词和相关词一起搜，再逐词对齐打分

1. **统计纠错。** 按编辑距离给罕见词找几个拼写相近的常用词，再看它们有多常见、跟其他查询词一起出现过多少次，决定要不要改。
2. **联合召回。** C 把原词匹配和 IBM Model 1 的翻译得分加在一起，在全库排一次，普通短查询取前 2 万段。
3. **词语对齐打分。** C 把查询和段落里对应的词放在一起，查表看这种搭配该加几分、扣几分。搜 *week six*，写成 *week 6* 是换个写法，写成 *week 7* 就很可能答错了。
4. **按文本重叠补找段落。** C 从前 300 段出发，借助两段话共有的连续 8 个词，找出可能来自同一页的其他段落。把它们也加进来打分，留下前 100 段。
5. **重排前 100 名。** C 换一组专门为前 100 名学的权重，参考每段话在其他训练查询中入围和被选为答案的次数。对前 40 名里几乎相同的段落，还会单独比较那几处不同的文字，看哪段更切题。

### D 先分题型，带着两组新词再搜一遍

1. **规则分类。** D 根据疑问词和少量名词把常见问题分成 22 类。问谁、问地点、问价钱，用的打分参数各有不同。
2. **首轮翻译检索。** 用 IBM Model 1 从训练问答中学出的词和短语查倒排索引，取前 1,000 段。比如搜 *temperature*，就去找 *Fahrenheit* 和 *degrees Celsius*。
3. **伪相关反馈和近邻检索。** D 从首轮前 20 段里提取一组词，再用余弦相似度找出相近的训练问题，从它们的标注答案里提取另一组词。带上两组词再搜全库，取前 2,000 段。
4. **合并去重，用可加模型排序。** D 把词语匹配、答案形式等 64 个特征分别代入分段线性函数，再把分数相加。
5. **重排前 20 名。** D 在训练时专门挑出排进前 20 的候选，另学一组权重。最后用它修正这 20 段的得分，决定谁排第一。


---

## 致谢

感谢 Jiayi Weng。读完他的 [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)，我就想把他这套方案搬到 search 场景试试。让几个 agent 各自做实验、选出自己最满意的版本，等代码封存后再统一测试，这些做法都借鉴了他的实验设计。四个 agent 开工前还都拿到了一份 [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/) 的节选。

看完四份代码，我觉得最有意思的是，A、C、D 不约而同地把检索做成了翻译。[Berger 和 Lafferty](https://doi.org/10.1145/312624.312681) 早在 1999 年就提出了这个思路。后来，[Leonid Boytsov](https://arxiv.org/abs/2012.08020) 也在 MS MARCO 的**文档检索**榜单上展示过，传统方法能跟神经网络一较高下。我们这次做的是段落检索。

也谢谢 [MS MARCO](https://ir-datasets.com/msmarco-passage.html#msmarco-passage/dev/small)、[TREC Deep Learning](https://trec.nist.gov/data/deep.html) 和 [BEIR](https://arxiv.org/abs/2104.08663) 背后的作者们。前面那道 UPS 的题，我和 ground truth 选的答案不一样。可 B 能把「看答案猜问题」这个游戏玩上几十万遍，恰恰是因为有人读了几十万道这样的问题，一道一道挑出了答案。

## 引用

如果这篇文章或代码对你的研究有帮助，可以用下面的 BibTeX 引用。

```bibtex
@misc{fan2026beating,
  title  = {Beating BERT without Neural Network},
  author = {Run-Ze Fan},
  year   = {2026},
  url    = {https://rzfan525.github.io/beating-bert-without-neural-network/}
}
```

## 附录

### 1. Environment and Prompts

[四组实验环境与配置](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/experiment/README.zh.md) · [A 和 B 的 Prompt](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/experiment/kit/prompts/seed.md) · [C 的 Prompt](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/experiment/kit/prompts/extended.md) · [D 的 Prompt](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/experiment/kit/prompts/revised.md)

### 2. Code

[Agent A 源码](https://github.com/RZFan525/beating-bert-without-neural-network/tree/main/programs/A/program) · [Agent B 源码](https://github.com/RZFan525/beating-bert-without-neural-network/tree/main/programs/B/program) · [Agent C 源码](https://github.com/RZFan525/beating-bert-without-neural-network/tree/main/programs/C/program) · [Agent D 源码](https://github.com/RZFan525/beating-bert-without-neural-network/tree/main/programs/D/program) · [运行说明](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/README.md)

### 3. 在笔记本上核对分数

[下载核对脚本和逐题数据](https://github.com/RZFan525/beating-bert-without-neural-network/raw/main/verify.zip) · [核对说明](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/results/README.zh.md) · [完整实验结果](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/results/tables.zh.md)

### 4. 四个 agent 是怎么一步步改进算法的？

**中文**　[Agent A（86 条）](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/A/iterations.zh.md) · [Agent B（96 条）](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/B/iterations.zh.md) · [Agent C（225 条）](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/C/iterations.zh.md) · [Agent D（109 条）](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/D/iterations.zh.md)

**English**　[Agent A (86)](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/A/iterations.md) · [Agent B (96)](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/B/iterations.md) · [Agent C (225)](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/C/iterations.md) · [Agent D (109)](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/D/iterations.md)
