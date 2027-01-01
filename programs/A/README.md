# A · What is a matched word worth?

BM25 values a query word by how rare it is. A asks the labels instead: when people type this word, how often is it really in the passage that answers them? On top of that it learns about 43 million small rules about where a match falls and what stands next to it. A passage scores the sum of the rules it meets.

| Source | Model | Fit | MS MARCO index | Query, p95 |
|:--|--:|--:|--:|--:|
| 9 files, 3,626 lines | 0.75 GB | 1.9 h, 17 GB of memory | 6.2 GB | 132 ms |

## What it learns

These four words are about equally rare. They are far from equally likely to appear in the answer.

| Query word | Rarity (IDF) | Also in the marked passage | A's weight |
|:--|--:|--:|--:|
| much | 3.4 | 18% | 1.9 |
| long | 3.4 | 24% | 2.3 |
| average | 3.3 | 78% | 4.6 |
| cost | 3.4 | 82% | 4.9 |

For a word that is missing, a translation table looks for other evidence. For *temperature* it accepts *fahrenheit*, *celsius* and *°*. For *tall*, *height* and *centimetres*. The table has noise too. Its strongest evidence for *die* is *publicist*.

## What happens to a query

1. **Candidates.** BM25 with the learned word weights finds 10,000 passages. The translation table adds 2,000 that share few or no words with the query.
2. **First scorer.** A linear model over the hashed rules: which query phrase goes with which passage word, what stands left and right of a match, whether neighbouring words stay together, what the most answer-like sentence says. Two bilinear forms compare the average word vectors of query and passage.
3. **Second scorer.** The first score is split into 64 parts. With eight kinds of translation evidence and BM25 that makes 73 numbers, weighed again depending on the query's first word, length and rarity.
4. **A second look.** Thirty words from the top 20 passages go into one more search for 2,000 more candidates. The same model scores the added candidates. After merging, the feedback bonus only reorders candidates from rank 11 onward.
5. **Long documents** over 160 words are read in windows of 100. The score is the average of the best window and the whole.

## How it learns

| Part | Method | From |
|:--|:--|:--|
| word weights, function words | counts with shrinkage, closed form | labeled pairs |
| word vectors, 120,000 words in 160 dimensions | co-occurrence counts and a truncated SVD | the passages, no labels |
| first scorer | conditional logit by dual coordinate ascent, no learning rate | labeled pairs and the wrong passages it ranks highest |
| translation table | IBM Model 1, five rounds of EM | 520,000 labeled pairs and 4.47 million pairs of a sentence and the rest of its passage |
| second scorer | conditional logit by Newton's method | about 50,000 queries the first scorer never saw |

A new collection needs a new index and no labels. Word statistics and passage vectors are computed again, and the translation table is extended with sentences of the new collection.

## What helped

MRR@10 on the 10,000 internal development queries:

| Version | MRR@10 | Recall@100 | Recall@1000 |
|:--|--:|--:|--:|
| its own BM25 | 0.161 | 0.607 | 0.809 |
| rules and word vectors | 0.303 | 0.823 | 0.939 |
| second look, more wrong passages in training | 0.305 | 0.838 | 0.954 |
| translation table, weights that depend on the query | 0.310 | 0.849 | 0.963 |
| final: word weights and function words from labels | 0.310 | 0.853 | 0.963 |

More than twenty trials after the translation table brought nothing more for MRR@10, so A stopped.

## A shortcut it refused

A passage is usually marked for only one question. Pushing down passages that already answer another training question gave another 0.0065. A replaced those passages with nearly identical copies, and the gain was gone. The trick recognised passages that had been labeled, not what they said. A left it out (trial 45).

## Judgment calls

- The two bilinear forms are the closest thing to a neural network here. They are linear in the fitted matrix, with no hidden layer. Without them and the word vectors, MRR@10 on internal development fell by 0.001 to 0.002.
- Fitting is multithreaded and not bit-for-bit repeatable. Two complete fits of this source gave 0.3108 and 0.3102. A handed in the second.
- Hand-written language knowledge: English suffix rules, five exceptions and a table of accents. No synonym list.
- Long queries and long documents are slow, up to 1.45 s at p95 on Climate-FEVER.

## Files

`program/retriever.py` holds the three entry points and the fitting. `text.hpp` reads and splits text, `store.hpp` is the collection on disk, `phi.hpp` the rules, `rank.hpp` the linear model and its solver, `trans.hpp` the translation table, `cooc.hpp` the co-occurrence counts, `core.cpp` candidates and online search.
