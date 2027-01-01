# Full retrieval results

We evaluated nine systems using the same procedure. The four systems marked † use published scores. Bold marks the highest score we measured in each column. A dash means the source reported no result. We compare unrounded scores and display three decimal places. We also tuned BM25+RM3.

MS MARCO uses the official development set. DL19 and DL20 are the passage tasks from the 2019 and 2020 TREC Deep Learning tracks. R stands for Recall. BEIR-13 weights all 13 datasets equally.

## Main results

| Method | MS MARCO MRR@10 | MS MARCO nDCG@10 | MS MARCO R@100 | MS MARCO R@1000 | DL19 nDCG@10 | DL19 R@1000 | DL20 nDCG@10 | DL20 R@1000 | BEIR-13 nDCG@10 | BEIR-13 R@100 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Agent A | 0.342 | 0.404 | 0.860 | 0.967 | 0.673 | **0.901** | 0.665 | 0.900 | 0.483 | 0.660 |
| Agent B | 0.365 | 0.429 | 0.884 | 0.975 | 0.701 | 0.896 | 0.696 | **0.921** | 0.482 | 0.669 |
| Agent C | **0.370** | **0.431** | 0.873 | 0.969 | 0.687 | 0.874 | 0.659 | 0.896 | 0.464 | 0.633 |
| Agent D | 0.343 | 0.404 | 0.853 | 0.965 | 0.679 | 0.857 | 0.631 | 0.885 | 0.470 | 0.656 |
| BM25 default | 0.182 | 0.225 | 0.627 | 0.818 | 0.486 | 0.716 | 0.504 | 0.752 | 0.431 | 0.597 |
| BM25 tuned | 0.192 | 0.239 | 0.670 | 0.858 | 0.524 | 0.757 | 0.478 | 0.791 | 0.423 | 0.609 |
| BM25+RM3 | 0.191 | 0.240 | 0.682 | 0.866 | 0.540 | 0.775 | 0.486 | 0.821 | 0.431 | 0.624 |
| ANCE | 0.330 | 0.388 | 0.852 | 0.958 | 0.644 | 0.754 | 0.644 | 0.781 | 0.413 | 0.574 |
| BGE-base | 0.352 | 0.416 | **0.886** | **0.976** | **0.723** | 0.853 | **0.702** | 0.853 | **0.550** | **0.701** |
| BERT Base † | 0.347 | — | — | — | — | — | — | — | — | — |
| BERT Large † | 0.365 | — | — | — | — | — | — | — | — | — |
| SPLADE-v3 † | 0.400 | — | — | 0.987 | 0.726 | 0.879 | 0.752 | 0.904 | 0.518 | 0.673 |
| RankLLaMA-13B † | 0.452 | — | — | 0.994 | 0.760 | — | 0.779 | — | 0.565 | — |

## nDCG@10 by BEIR dataset

| Method | TREC-COVID | NFCorpus | NQ | HotpotQA | FiQA | ArguAna | Touché-2020 | Quora | DBpedia | SciDocs | FEVER | Climate-FEVER | SciFact | Mean |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Agent A | 0.713 | 0.352 | 0.453 | 0.685 | 0.301 | 0.451 | 0.319 | 0.797 | 0.387 | 0.154 | 0.781 | 0.190 | 0.695 | 0.483 |
| Agent B | 0.664 | 0.359 | 0.460 | 0.679 | 0.280 | 0.405 | 0.361 | 0.781 | 0.398 | 0.162 | 0.803 | 0.209 | 0.702 | 0.482 |
| Agent C | 0.652 | 0.357 | 0.464 | 0.675 | 0.284 | 0.309 | 0.308 | 0.793 | 0.393 | 0.155 | 0.788 | 0.153 | 0.698 | 0.464 |
| Agent D | 0.638 | 0.351 | 0.444 | 0.654 | 0.276 | 0.454 | 0.352 | 0.779 | 0.378 | 0.163 | 0.731 | 0.189 | 0.703 | 0.470 |
| BM25 default | 0.582 | 0.305 | 0.306 | 0.625 | 0.232 | 0.385 | **0.530** | 0.726 | 0.289 | 0.145 | 0.659 | 0.163 | 0.661 | 0.431 |
| BM25 tuned | 0.556 | 0.315 | 0.301 | 0.625 | 0.238 | 0.407 | 0.381 | 0.788 | 0.310 | 0.146 | 0.611 | 0.143 | 0.680 | 0.423 |
| BM25+RM3 | 0.586 | 0.330 | 0.308 | 0.614 | 0.239 | 0.436 | 0.414 | 0.780 | 0.314 | 0.148 | 0.603 | 0.152 | 0.682 | 0.431 |
| ANCE | 0.654 | 0.236 | 0.444 | 0.451 | 0.295 | 0.420 | 0.240 | 0.852 | 0.281 | 0.122 | 0.666 | 0.200 | 0.511 | 0.413 |
| BGE-base | **0.779** | **0.374** | **0.541** | **0.726** | **0.406** | **0.641** | 0.257 | **0.887** | **0.408** | **0.217** | **0.863** | **0.312** | **0.740** | **0.550** |
| SPLADE-v3 † | 0.730 | 0.363 | 0.584 | 0.688 | 0.380 | 0.487 | 0.309 | 0.814 | 0.448 | 0.157 | 0.801 | 0.263 | 0.714 | 0.518 |
| RankLLaMA-13B † | 0.861 | 0.284 | 0.667 | 0.764 | 0.481 | 0.508 | 0.406 | 0.817 | 0.487 | 0.191 | 0.862 | 0.292 | 0.730 | 0.565 |

## Recall@100 by BEIR dataset

| Method | TREC-COVID | NFCorpus | NQ | HotpotQA | FiQA | ArguAna | Touché-2020 | Quora | DBpedia | SciDocs | FEVER | Climate-FEVER | SciFact | Mean |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Agent A | 0.135 | 0.329 | 0.889 | 0.850 | 0.611 | 0.962 | 0.554 | 0.974 | 0.543 | 0.359 | 0.948 | 0.496 | 0.923 | 0.660 |
| Agent B | 0.135 | **0.337** | 0.906 | 0.848 | 0.596 | 0.962 | 0.574 | 0.981 | **0.554** | 0.392 | 0.960 | 0.518 | 0.933 | 0.669 |
| Agent C | 0.122 | 0.310 | 0.881 | 0.832 | 0.579 | 0.758 | 0.560 | 0.979 | 0.524 | 0.365 | 0.952 | 0.451 | 0.917 | 0.633 |
| Agent D | 0.123 | 0.309 | 0.871 | 0.824 | 0.571 | 0.947 | **0.593** | 0.976 | 0.527 | 0.395 | 0.929 | 0.518 | 0.939 | 0.656 |
| BM25 default | 0.097 | 0.237 | 0.736 | 0.787 | 0.493 | 0.906 | 0.583 | 0.940 | 0.426 | 0.338 | 0.918 | 0.413 | 0.885 | 0.597 |
| BM25 tuned | 0.103 | 0.244 | 0.744 | 0.792 | 0.535 | 0.926 | 0.570 | 0.970 | 0.466 | 0.342 | 0.899 | 0.398 | 0.926 | 0.609 |
| BM25+RM3 | 0.109 | 0.303 | 0.759 | 0.788 | 0.545 | 0.950 | 0.586 | 0.971 | 0.472 | 0.354 | 0.903 | 0.440 | 0.930 | 0.624 |
| ANCE | 0.100 | 0.235 | 0.837 | 0.575 | 0.581 | 0.935 | 0.458 | 0.987 | 0.320 | 0.270 | 0.901 | 0.447 | 0.819 | 0.574 |
| BGE-base | **0.141** | 0.337 | **0.941** | **0.873** | **0.741** | **0.993** | 0.486 | **0.997** | 0.530 | **0.495** | **0.972** | **0.637** | **0.967** | **0.701** |
| SPLADE-v3 † | 0.141 | 0.298 | 0.944 | 0.822 | 0.667 | 0.982 | 0.513 | 0.986 | 0.570 | 0.367 | 0.955 | 0.574 | 0.936 | 0.673 |

Published scores come from the [BERT reranking paper](https://arxiv.org/pdf/1901.04085), Pyserini’s results for [MS MARCO and TREC DL](https://castorini.github.io/pyserini/2cr/msmarco-v1-passage.html) and [BEIR](https://castorini.github.io/pyserini/2cr/beir.html), and Tables 1 and 2 of the [RankLLaMA paper](https://arxiv.org/pdf/2310.08319). BERT reranks BM25 results. RankLLaMA-13B reranks RepLLaMA results. The papers use different candidate sets and training procedures.

[Download measured scores](scores.csv) · [Download published scores](published.csv) · [Per-query data](per-query/) · [Paired differences and intervals](paired.csv)
