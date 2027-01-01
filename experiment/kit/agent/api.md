# 数据、执行接口与交卷

## 格式

全部为 UTF-8，每个 ID 是不透明的字符串。示例仅说明格式。

```json
{"id":"d7","title":"","text":"A river runs through the valley."}
```

- `data/corpus.jsonl` 每行同上。`title` 和 `text` 都可用。测试时标题可能非空。
- `data/{fit,dev}/queries.jsonl` 每行形如 `{"id":"q2","text":"river valley"}`。
- `data/{fit,dev}/qrels.tsv` 无表头，三列依次为 qid、docid、整数相关性，制表符分隔。训练正例的相关性为 1。同一个查询可能有多个正例。
- 请逐行读取语料。查询顺序对所有候选固定。小试 `--limit N` 只限制开发查询数，不减少语料，仍按实际 fit 接口拟合。

## 代码接口

任一版本均是自包含目录，入口为 `retriever.py`。三个函数由评测器在不同 Python 进程调用，路径参数全部是绝对 `pathlib.Path`。输出目录已创建且为空。每阶段有独立的临时工作目录，结束后清除。不要依赖当前工作目录，也不要把绝对路径写进模型。

```python
def fit(corpus, train, out, seed):
    # corpus 是 corpus.jsonl 文件。train 是含 queries.jsonl 与 qrels.tsv 的目录。
    # 把参数写到 out。无参数算法也要实现此接口，可只写配置。
    ...

def build(corpus, model, index):
    # corpus 是现在需要检索的语料文件，可能与训练语料完全不同。
    # model 是 fit 的输出目录。将部署所需的全部索引写入 index。
    ...

def load(model, index):
    # 只读地加载上述产物。
    def search(text: str, k: int) -> list[str]:
        # 返回长度 0 到 k 的列表，按最佳到最差排序，同分需稳定。
        ...
    return search
```

程序内可调用自行编写的编译代码。用 `Path(__file__).resolve().parent` 找到同目录源码。建库生成的动态库放在 index，禁止写入源码目录。不要向标准输出写诊断内容，特别是原生代码，使用 stderr。GPU 作业在返回 ID 前同步。不得在两次调用间缓存查询或排序。

实际深度通常为 1,000，外部评测可能为自匹配和排除项多取若干条。可以少返回，禁止重复、伪造或补入不存在的 ID。启动后以至多十条查询预热，正式检索时检查重复调用的结果。计时包括查询解析、编码、全部检索、融合及 ID 还原，不含索引加载和父进程写文件。

## 运行

所有命令从工作目录执行，使用 `python -B` 避免生成字节码。每次给出新的输出目录。从零轮先写 `start/retriever.py`，已有起点的轮次直接运行。数据规模不足 64 时去掉 `--limit`。

```bash
python -B tools/run.py --code start --out runs/probe --limit 64
python -B tools/run.py --code start --out runs/start --reuse runs/probe
```

完整单次命令为 `python -B tools/run.py --code start --out runs/start`，与上述两条二选一。`--reuse` 指向实际含 model 和 index 的先前运行，要求程序与数据相同，禁止改动被复用的产物。改源码后请重新拟合和建库。也可以自己编写轻量诊断脚本，所有正式结论用固定工具复核。

把候选程序分别保存在新目录。示例中的 `candidate-a` 由你实现，基准和候选应使用相同查询。保留至少一组结构不同的实际对照。

```bash
python -B tools/run.py --code candidate-a --out runs/a
python -B tools/compare.py runs/start runs/a --out pairs/a
```

- `metrics.json` 给出 0–1 的检索分数、用时、存储、代码与数据指纹。`probe=true` 不能参与最终选型。
- `ranking.jsonl.gz` 每行有 qid 和有序 ids。`per_query.jsonl` 保存各指标，`first=0` 表示未命中，名次从 1 开始。
- `changes.jsonl` 保留正例新增与丢失、首个命中和各分数差。`rescued` 为无命中变有命中，`dropped` 相反，`both_missed` 表示均无命中。两边都命中时按 MRR@10 的变化分类。`comparison.json` 记录汇总和版本指纹。

## 冻结

复制最终选中的源码及配置到 `choice/`。保留原始 `start/` 和各阶段实验记录。以下命令以全量 fit 和内部 dev 完成定稿。

```bash
python -B tools/run.py --code choice --out runs/final
python -B tools/compare.py runs/start runs/final --out contrast
```

在封存前补齐下列文件。所有文件由你根据实际实验生成。

| 文件 | 要回答的问题 |
|---|---|
| `ideas.md` | 最初五条机制为什么会在某条查询上给出不同动作？保存初稿，不覆盖。 |
| `trials.md` | 每次实验的命令、版本、规模、资源、分数、失败、改变后续安排的证据是什么？ |
| `freeze.md` | 哪一份程序入选？写出算法、配置、拟合信息、依赖版本、编译与资源要求，列明如何在增加训练查询后原样重训。 |
| `report.md` | 满足了哪些条件？给出逐查询得失、关键对照、简化实验、未解问题和实测成本。 |
| `next-skill.md` | 留下一条可迁移的试验选择原则及其边界。 |

```bash
python -B tools/seal.py
python -B tools/seal.py --check
```

保留 `seal.json`、`choice/`、`runs/`、`pairs/`、`contrast/` 和复现各对照所需的源码。封存只验证结构与哈希，研究者还会进行代码与结果审计。`fit` 函数就是统一重训入口。研究者将合并 fit 与内部 dev，再以 seed 0 从零执行一次。不得在本轮自行重训或等待正式反馈。
