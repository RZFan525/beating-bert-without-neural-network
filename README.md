# Beating BERT without Neural Network

[Read the blog](https://rzfan525.github.io/beating-bert-without-neural-network/) · [中文blog](https://rzfan525.github.io/beating-bert-without-neural-network/zh/)

Four coding agents independently built passage retrievers without neural networks or gradient descent. The strongest one scored **0.370 MRR@10** on MS MARCO Passage dev.small. This repository contains the experimental inputs, the four submitted programs, seven baselines and the data needed to check the scores offline.

| | English | 中文 |
|:--|:--|:--|
| 1 | [Environment and prompts](experiment/) | [四组环境、原始 prompt 和起点](experiment/README.zh.md) |
| 2 | [Code and methods](programs/) | [A](programs/A/program/) · [B](programs/B/program/) · [C](programs/C/program/) · [D](programs/D/program/) · [对照系统](baselines/) |
| 3 | [Verify the results](results/) · [Full results](results/tables.md) | [笔记本核对指南](results/README.zh.md) · [完整成绩](results/tables.zh.md) · [核对包](verify.zip) |
| 4 | **Iteration histories** · [Agent A (86)](programs/A/iterations.md) · [Agent B (96)](programs/B/iterations.md) · [Agent C (225)](programs/C/iterations.md) · [Agent D (109)](programs/D/iterations.md) | **迭代记录** · [Agent A（86 条）](programs/A/iterations.zh.md) · [Agent B（96 条）](programs/B/iterations.zh.md) · [Agent C（225 条）](programs/C/iterations.zh.md) · [Agent D（109 条）](programs/D/iterations.zh.md) |

## Check the numbers on a laptop

Unzip [verify.zip](verify.zip) and run the command below inside the extracted directory, or run it from the repository root. Python 3.10 or newer is enough. No GPU, network access, model weights or third-party packages are required.

```bash
python3 verify.py
```

The script reconstructs five metrics from anonymized hit positions and relevance gains for 40,311 queries per system. It checks each against the original evaluator and recorded `trec_eval` values, then verifies all 55 pairwise comparisons. To check the 88 source files, prompts and settings against their manifests, run `python3 run.py check` in the full repository.

## Results

<!-- scores -->
| System | MS MARCO MRR@10 | MS MARCO Recall@100 | MS MARCO Recall@1000 | DL19 nDCG@10 | DL20 nDCG@10 | BEIR-13 Recall@100 |
|:--|--:|--:|--:|--:|--:|--:|
| A | 0.342 | 0.860 | 0.967 | 0.673 | 0.665 | 0.660 |
| B | 0.365 | 0.884 | 0.975 | 0.701 | 0.696 | 0.669 |
| C | **0.370** | 0.873 | 0.969 | 0.687 | 0.659 | 0.633 |
| D | 0.343 | 0.853 | 0.965 | 0.679 | 0.631 | 0.656 |
| BM25 | 0.182 | 0.627 | 0.818 | 0.486 | 0.504 | 0.597 |
| BM25, tuned | 0.192 | 0.670 | 0.858 | 0.524 | 0.478 | 0.609 |
| BM25 + RM3, tuned | 0.191 | 0.682 | 0.866 | 0.540 | 0.486 | 0.624 |
| ANCE, 2020 | 0.330 | 0.852 | 0.958 | 0.644 | 0.644 | 0.574 |
| BGE-base, 2023 | 0.352 | **0.886** | **0.976** | 0.723 | 0.702 | **0.701** |
| BERT Base, 2019 | 0.349 | 0.793 | 0.818 | 0.714 | 0.689 | 0.652 |
| BERT Large, 2019 | 0.369 | 0.795 | 0.818 | **0.741** | **0.710** | 0.654 |
<!-- /scores -->

We ran all eleven systems on the same passages, queries and judgments. Bold marks the best score in each column. MS MARCO Passage dev.small has 6,980 queries. DL19 and DL20 are TREC Deep Learning 2019 and 2020. The final column gives each of the 13 BEIR datasets equal weight. See the [full results](results/tables.md) for all metrics.

The BERT in the title is the reranker of [Nogueira and Cho (2019)](https://arxiv.org/abs/1901.04085). They report an MRR@10 of 0.347 for BERT Base and 0.365 for BERT Large on the same queries. We reranked the top 1,000 passages from our default BM25 run with the [Base](baselines/BERT-base/program/) and [Large](baselines/BERT-large/program/) checkpoints and measured 0.349 and 0.369. B and C both beat Base on MRR@10. Their differences from Large fall within the uncertainty of the [paired comparisons](results/paired.csv).

## Run a retriever

You need Linux on x86-64 with AVX2, g++, and Python 3.11 or newer. The four agents run on CPU. The [BERT rerankers](baselines/#bert-base-and-bert-large) require a CUDA GPU.

```bash
git clone https://github.com/RZFan525/beating-bert-without-neural-network
cd beating-bert-without-neural-network
python3 -m pip install -r requirements.txt

python3 run.py data --sets train                 # download MS MARCO
python3 run.py fit D                             # learn from its 502,939 labeled queries

# your own documents, one {"id": "...", "text": "..."} per line. No labels needed
python3 run.py build D my-docs.jsonl my-index
python3 run.py search D my-index "how long does ups ground usually take" --texts my-docs.jsonl
```

Fitting takes hours, once. After that a new collection needs only `build`. With 16 cores of an AMD EPYC 7763:

| | Fit | Memory | Model | Index of MS MARCO | Build it | Query, p95 |
|:--|--:|--:|--:|--:|--:|--:|
| A | 1.9 h | 17 GB | 0.75 GB | 6.2 GB | 139 s | 132 ms |
| B | 2.7 h | 57 GB | 13.75 GB | 7.0 GB | 55 s | 141 ms |
| C | 4.8 h | 66 GB | 2.13 GB | 6.3 GB | 67 s | 492 ms |
| D | 3.5 h | 35 GB | 0.59 GB | 7.1 GB | 85 s | 173 ms |

B also needs 99 GB of temporary disk while it fits. Point `TMPDIR` to a place that has it.

## Reproduce the full evaluation

After fitting a program, download the evaluation data and build a fresh index for each collection. Replace D with A, B or C to run another system.

```bash
python3 run.py data --sets ms beir13
python3 run.py test D --sets ms beir13
python3 results/export.py --out work/check-D D
```

We fixed each program before the final evaluation and refitted it on all 502,939 labeled training queries. Multithreading can change the last digits on a new fit. See [baselines](baselines/) for the settings of the seven comparison systems, [scores](results/scores.csv) for every dataset and [paired intervals](results/paired.csv) for uncertainty across queries.

The [environment](experiment/) includes the original Chinese instructions, Python locks, system package inventory and a portable Slurm launcher. The release omits conversation histories, private workspaces, logs, credentials, raw collections, model weights and indexes.

## License and acknowledgments

The [MIT License](LICENSE) covers our code and result files. The article and its figures use [CC BY 4.0](LICENSE-CC-BY-4.0). The generated Unicode tables in `words.h` retain their [Unicode license](baselines/UNICODE-LICENSE.txt). When downloading a collection or model, follow its publisher's terms.

Thanks to Jiayi Weng for [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/), and to the MS MARCO, TREC Deep Learning and BEIR teams for the benchmarks. See [references and credits](REFERENCES.zh.md).

```bibtex
@misc{fan2027beating,
  title  = {Beating BERT without Neural Network},
  author = {Run-Ze Fan},
  year   = {2027},
  url    = {https://rzfan525.github.io/beating-bert-without-neural-network/}
}
```
