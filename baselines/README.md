# What the four programs are compared with

Everything here went through the same evaluation as the four programs: same passages, queries and judgments, the same search depth, each test set scored once. Settings were fixed before the scores were known.

<!-- systems -->
| Name | What it is | Runs on |
|:--|:--|:--|
| `BM25` | The kit's reference program, also the starting point of C and D. `k1 = 0.9`, `b = 0.4`, no stemming, no tuning. | CPU |
| `BM25-tuned` | BM25 with stemming, `k1 = 0.55` and `b = 0.62`, the best of 255 settings on 10,000 held-out training queries. | CPU |
| `BM25-RM3` | The tuned BM25, then a second search with words from its best passages: 3 passages, 20 words, 0.9 of the weight stays on the question. The best of 80 settings on the same queries. | CPU |
| `BERT-base`, `BERT-large` | The rerankers of [Nogueira and Cho](https://arxiv.org/abs/1901.04085) of 2019, trained on MS MARCO. Released weights, on the first 1,000 passages of `BM25`. | GPU |
| `ANCE` | Dense retriever of 2020 on RoBERTa-base, trained on MS MARCO. Released weights, exact inner product. | GPU |
| `BGE-base` | BGE-base-en-v1.5 of 2023, a general text encoder trained on far more than MS MARCO. Released weights, exact inner product. | GPU |
<!-- /systems -->

## Tuned BM25 and RM3

BM25 without tuning is an easy opponent, so we tuned it. We tried 85 pairs of `k1` and `b` for each of three ways to split text into words, on the 10,000 internal development queries that the sessions used too:

| Words | Best `k1`, `b` | MRR@10 | Recall@100 | Recall@1000 | MRR@10 at 0.9, 0.4 |
|:--|:--|--:|--:|--:|--:|
| as in the kit | 0.50, 0.55 | 0.167 | 0.611 | 0.809 | 0.161 |
| **the same, with Porter stems** | **0.55, 0.62** | **0.175** | 0.649 | 0.854 | 0.169 |
| Lucene's English analysis, with stop words removed | 0.65, 0.70 | 0.172 | 0.651 | 0.853 | 0.167 |

The rule was fixed before the first run: take the highest MRR@10, look at Recall@1000 only if two are equal, then score each test set once.

RM3 went on top of the winner, with 3 to 20 passages, 5 to 40 words and 0.9 to 0.5 of the weight on the question. More feedback finds more passages and ranks the first ones worse, so the rule picked a setting that changes the question very little:

| | MRR@10 | Recall@100 | Recall@1000 |
|:--|--:|--:|--:|
| without RM3 | 0.1751 | 0.649 | 0.854 |
| **3 passages, 20 words, 0.9** | **0.1752** | 0.661 | 0.864 |
| 10 passages, 40 words, 0.5: highest Recall@1000 | 0.1552 | 0.672 | 0.883 |

The scorer is our own C++ in [`BM25-tuned/program/`](BM25-tuned/program). It gives the kit's rankings exactly (600 of 600 queries), and it agrees with Lucene through Pyserini on 500 queries over 198,000 passages: the same first ten in the same order, the same first thousand, with and without RM3. The scripts and every result are in [`tuning/`](tuning). They keep the folder names of our experiment, so read them as a record, not as a tool.

## BERT Base and BERT Large

Both rerankers score the top 1,000 passages returned by the default BM25 implementation. This fixes Recall@1000 at BM25's value. The 2019 paper used the candidates supplied by MS MARCO. Our candidate list differs, so the numbers can differ even with the same model.

The [Base](BERT-base/program/settings.json) and [Large](BERT-large/program/settings.json) settings record the exact revisions of the NBoost and Castorini conversions. The download script fetches all four neural baselines. Run the following commands from the repository root on a machine with a CUDA GPU.

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install torch transformers==5.27.1 tokenizers==0.23.3 safetensors==0.8.0
bash baselines/get_weights.sh

# Try both rerankers on the built-in 12-passage example.
python3 run.py data --sets toy --work work/bert-toy
for model in BERT-base BERT-large; do
    python3 run.py fit "$model" --work work/bert-toy
    python3 run.py test "$model" --sets toy --work work/bert-toy
done
```

For the full run, use a separate work directory. The shared runner expects the training split for `fit`. For these two systems, that step copies the weights and sets the BM25 parameters. It never updates the weights.

```bash
python3 run.py data --sets train ms beir13 --work work/bert-full
for model in BERT-base BERT-large; do
    python3 run.py fit "$model" --work work/bert-full
    python3 run.py test "$model" --sets ms beir13 --work work/bert-full
done
```

For the reported runs we split scoring across GPUs and assembled the scores before evaluation. The released runner scores the candidates directly. Both use the same input format and ranking rule. Hardware and precision can change the order of passages with nearly identical scores. We omit the timing of the score lookup from the [measured results](../results/scores.csv).

## ANCE and BGE-base

```bash
pip install torch transformers==5.27.1 tokenizers==0.23.3 safetensors==0.8.0
bash baselines/get_weights.sh            # 2.7 GB from Hugging Face, fixed revisions
python3 run.py fit ANCE                  # only copies the weights
python3 run.py test ANCE --sets ms beir13
```

- Passages are given as title, space, text, up to 512 tokens. BGE-base queries get the prefix from its model card.
- The vector is the output of the first token. ANCE adds its linear layer and layer norm. BGE-base vectors have unit length. Encoding is in half precision, storage and search in single precision.
- ANCE must see lower-case text. Our first wrapper missed that line of the release and scored 0.313 on MS MARCO. We found the reason in `sentence_bert_config.json`, fixed it and ran ANCE again: 0.330, the published value.
- Against published scores the repeated ANCE run differs by at most 0.005 on the main measure of any test set. BGE-base differs by at most 0.006, except on TREC DL 2019 and 2020 with their 43 and 54 queries, where ours are 0.022 and 0.025 higher.
- Times of the neural methods cannot be compared with the others because they ran on a GPU.
