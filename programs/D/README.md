# D · Which words prove a word?

D learns one table: a word in the question can be proven by which words in the answer? It searches the whole collection for that proof, twice, and turns 64 kinds of evidence into one score. It was the quickest of the four to finish and has the smallest model.

| Source | Model | Fit | MS MARCO index | Query, p95 |
|:--|--:|--:|--:|--:|
| 22 files, 5,542 lines | 0.59 GB | 3.5 h, 35 GB of memory | 7.1 GB | 173 ms |

## What it learns

Picked from the 14 strongest entries of each word. The full lists also hold noise such as names of people and drugs.

| Word in the question | Proven by |
|:--|:--|
| cost | average price, total cost, costs between, 15.00 |
| long | 6 weeks, 10 days, seven years |
| die | died of, died from, death was |
| dog | canine, pooch, in dogs |
| temperature | Fahrenheit, degrees Celsius, temperature range |
| invent | inventor, invented the, Farnsworth |

Farnsworth invented electronic television.

## What happens to a query

1. **What kind of question is it?** One of 22 kinds, by question word and a few nouns: *how much*, *who*, *where*. Each kind has its own parameters.
2. **First search.** Every word is expanded into its proofs, and an inverted index scans the whole collection for 1,000 passages. Where a proof stands, what is next to it and how long the passage is all change its strength.
3. **Second search.** Topic words come from the top 20 passages and from the answers of similar old questions. With them it searches again, for 2,000 passages.
4. **Score.** The two lists are merged. Each passage gets 64 numbers, each number goes through a piecewise-linear curve, and the curves add up. The top 20 are corrected once more.

Training has almost no statements, no whole paragraphs and no questions that look for questions. D made its own tasks for these three from the passages and labels and fitted a set of parameters for each. The program picks a set by the form of the query and of what it finds.

## How it learns

- Table of proofs: IBM Model 1 by EM on questions and their marked passages.
- Everything else: conditional logit by Newton's method with the full Hessian.
- Training questions are split into four folds. A question is scored only by tables that never saw it.

A new collection needs a new index and no labels. Rarity, words that go together and spelling variants are estimated again.

## What helped

On 9,757 held-out training questions, except the first row:

| Change | Effect |
|:--|:--|
| proofs instead of the words themselves (300 queries) | Recall@1000 0.86 → 0.94, MRR 0.17 → 0.24 |
| tell "about it" from "mentions it" | reranking MRR 0.223 → 0.247 |
| train on real candidate lists | MRR 0.228 → 0.261 |
| topic words of the second search | Recall@1000 0.932 → 0.947 |

The first stage alone reaches 0.272 on internal development, with a model of 48 MiB and 61 ms at p95. That is about three quarters of the gain. If you want the simplest version of the idea, it is this one.

## Six faults that development did not show

D built more than a dozen tasks of its own, among them long documents, statements and questions that look for questions. They exposed six faults that internal development had not shown, and a few of these put the program below BM25. Its explanation: where a model has no data it still gives a default answer, and that answer is usually wrong.

## Judgment calls

- There are four sets of parameters and each query uses one. You may call it an ensemble.
- D uses the labels of other questions: answers of similar old questions, and whether a passage already belongs to another question. Without the second, MRR@10 falls by about 0.003. Without all evidence of this kind, by 0.0074. This part depends on MS MARCO marking a passage for one question only.
- `kinds.py` has short hand-written lists of English question words and auxiliaries.

## Files

`program/retriever.py` holds the three entry points, `train.py` the fitting and `attach.py` what happens on a new collection. `model.py` is the table of proofs and the two searches, `rank.py` the scorer, `tasks.py` the extra tasks, `kinds.py` the kinds of question, `lib.py` shared parts. The C++ files do the counting and scanning.
