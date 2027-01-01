# Verify the results on a laptop

[中文](README.zh.md) · [All tables](tables.md) · [Check package](../verify.zip) · [All scores](scores.csv) · [Queries](per-query/) · [Paired intervals](paired.csv)

Run `python3 verify.py` in the repository root, or unzip the check package and run it there with Python 3.10+. The program uses only the standard library. It reconstructs MRR@10, nDCG@10, Recall@100, Recall@1000 and Success@5 from numerical rank information. It also checks each set of saved scores against the separate trec_eval evaluation, the 13-dataset BEIR macro averages and the MS MARCO scores excluding 51 queries also seen in training. It does not train a model or re-run retrieval.

Each compressed TSV has one row per query. The key `(test, query)` is shared by all systems. Query numbers are shuffled within each dataset. We omit source IDs, passage text and search strings. `hit_ranks` contains the positions of relevant passages within the top 1,000. `first_relevant_rank` is zero for a miss. `gains10` and `ideal10` retain actual and ideal ranked gains for nDCG, with trailing zeroes omitted in the ideal list. `in_train` marks the MS MARCO overlap. [export.py](export.py) builds the same format from fresh runs.

[Individual checks](checks/) include the original 2,000-sample bootstrap intervals. [All 55 paired comparisons](paired.csv) use 4,000 samples. The offline check verifies point estimates. Freshly sampled intervals may differ slightly after anonymization changes the row order. [Published figures](published.csv) are external comparisons and are outside the offline check.

## nDCG@10 on BEIR

<!-- beir -->
|  | A | B | C | D | BM25 | BM25, tuned | BM25 + RM3, tuned | ANCE | BGE-base | BERT Base | BERT Large |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| arguana | 0.451 | 0.405 | 0.309 | 0.454 | 0.385 | 0.407 | 0.436 | 0.420 | **0.641** | 0.506 | 0.506 |
| climate-fever | 0.190 | 0.209 | 0.153 | 0.189 | 0.163 | 0.143 | 0.152 | 0.200 | **0.312** | 0.260 | 0.298 |
| dbpedia-entity | 0.387 | 0.398 | 0.393 | 0.378 | 0.289 | 0.310 | 0.314 | 0.281 | 0.408 | 0.411 | **0.413** |
| fever | 0.781 | 0.803 | 0.788 | 0.731 | 0.659 | 0.611 | 0.603 | 0.666 | **0.863** | 0.792 | 0.832 |
| fiqa | 0.301 | 0.280 | 0.284 | 0.276 | 0.232 | 0.238 | 0.239 | 0.295 | **0.406** | 0.361 | 0.372 |
| hotpotqa | 0.685 | 0.679 | 0.675 | 0.654 | 0.625 | 0.625 | 0.614 | 0.451 | 0.726 | 0.720 | **0.736** |
| nfcorpus | 0.352 | 0.359 | 0.357 | 0.351 | 0.305 | 0.315 | 0.330 | 0.236 | **0.374** | 0.336 | 0.343 |
| nq | 0.453 | 0.460 | 0.464 | 0.444 | 0.306 | 0.301 | 0.308 | 0.444 | 0.541 | 0.546 | **0.560** |
| quora | 0.797 | 0.781 | 0.793 | 0.779 | 0.726 | 0.788 | 0.780 | 0.852 | **0.887** | 0.812 | 0.762 |
| scidocs | 0.154 | 0.162 | 0.155 | 0.163 | 0.145 | 0.146 | 0.148 | 0.122 | **0.217** | 0.163 | 0.162 |
| scifact | 0.695 | 0.702 | 0.698 | 0.703 | 0.661 | 0.680 | 0.682 | 0.511 | **0.740** | 0.719 | 0.719 |
| trec-covid | 0.713 | 0.664 | 0.652 | 0.638 | 0.582 | 0.556 | 0.586 | 0.654 | **0.779** | 0.671 | 0.672 |
| webis-touche2020 | 0.319 | 0.361 | 0.308 | 0.352 | **0.530** | 0.381 | 0.414 | 0.240 | 0.257 | 0.219 | 0.270 |
| **mean** | 0.483 | 0.482 | 0.464 | 0.470 | 0.431 | 0.423 | 0.431 | 0.413 | **0.550** | 0.501 | 0.511 |
<!-- /beir -->

Bold is the best of a row. The mean gives every collection the same weight.

## How the test was done

- Settings and source were fixed before the test. Each program was fitted once on all 502,939 training queries of MS MARCO with seed 0, then scored once on each test set. Nobody changed a program after seeing a score.
- Every query searches the whole collection and returns up to 1,000 passages, one query at a time. On BEIR a program indexes the new collection. It gets no labels from it.
- MRR@10 and Recall count passages with a judgment of 1 or higher, on TREC DL of 2 or higher. nDCG uses the grades as they are.
- The evaluator is [`core.py`](../experiment/kit/agent/tools/core.py). We scored every ranking a second time with `trec_eval` and got the same numbers.
- On BEIR a passage with the same id as the query is left out, as in BEIR's own evaluator. It matters for ArguAna, where the queries are passages of the collection.
- 51 of the 6,980 queries of MS MARCO dev have the same text as a training query. That comes with the data set. Without them no program's MRR@10 changes by more than 0.001.
- The same fitted program gives the same scores elsewhere. With another compiler and NumPy version we saw neighbours with almost equal scores trade places, from rank 452 on, in 3 of 300 queries.
- Times were measured on shared nodes while other jobs were running. They show the order of magnitude. The neural systems ran on a GPU, so their times mean nothing next to the others. The BERT rerankers were scored in parts on many cards, so they have no times.

## Is a difference real?

```bash
python3 results/significance.py C:BGE-base C:B
```

It draws the queries again 4,000 times and prints the difference with a 95% interval. The intervals cover the choice of queries. They do not cover how a second session with the same prompt would have ended; for that, compare A and B.

- On MS MARCO, C has a higher MRR@10 than BGE-base by 0.018, and lower Recall@100 by 0.013. Both intervals exclude zero.
- C and B differ by 0.005 in MRR@10. That can be chance.
- Tuning adds 0.010 to BM25's MRR@10 on MS MARCO and takes 0.008 from its mean nDCG@10 on BEIR. RM3 raises Recall, not MRR@10. All four programs stay ahead of both on every measure in the main table, by 0.15 or more in MRR@10 and by 0.03 or more on BEIR.
- On BEIR, BGE-base is ahead of all four by 0.067 or more in nDCG@10. A and B are ahead of C, and D cannot be told apart from C.
