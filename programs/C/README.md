# C · What stands in the place of the missing word?

C scores the whole collection through a translation table, then looks closely at 20,000 candidates. Its favourite question is what a passage has where a query word is missing. Ask for *week six* and a passage about *week 7* is evidence against itself. A near-synonym is evidence for it. C worked longest of the four and has the highest MRR@10 on MS MARCO.

| Source | Model | Fit | MS MARCO index | Query, p95 |
|:--|--:|--:|--:|--:|
| 40 files, 2,544 lines | 2.13 GB | 4.8 h, 66 GB of memory | 6.3 GB | 492 ms |

## What happens to a query

1. **Spelling.** For a rare word, decide whether a frequent word with a similar spelling was meant.
2. **Score the whole collection** with the query's words and their translations, and keep 20,000 passages.
3. **Collect the evidence** for each of them:
   - where a match stands, what is next to it, and whether the passage is about it. BM25's first result for *who is virginia governor?* is a list of colonial governors that says *Virginia* five times. The marked answer says it once;
   - what replaces a missing word: another member of the same class counts against, a near-synonym counts for;
   - four large tables of what the wording of a question goes with: sentence patterns, how the passage treats each word, how it connects two words, and how much each kind of evidence should count;
   - whether other passages of the same web page have the missing words.
4. **Two sets of weights.** One decides who gets into the top 100, the other orders the top 100.
5. **The top 40 are compared with each other.** Among near-duplicates, does the part that differs have anything to do with the question?
6. **The record of the top 100.** See below.
7. **Long documents** over 120 words are cut into windows of 80 and the best one counts.

## How it learns

- Translation tables: IBM Model 1 by EM on the labeled pairs, forwards and backwards.
- Word vectors and word classes: counts of neighbouring words, an eigendecomposition and k-means, no labels.
- Weights: conditional logit with Newton-type updates. A smoothed reciprocal rank is part of the objective. Adding it took MRR@10 from 0.3314 to 0.3360 on held-out training queries.
- Training queries are split into four folds. Each is scored by tables that never saw it. Another 20,000 never enter any table and are used only for the last 12 weights.

## It uses the labels of other questions

A passage is usually marked for one question, and the collection was gathered question by question. C takes three kinds of evidence from that:

- **Ownership.** Is this passage the answer to another training question? Without it, −0.0038.
- **Ownership of near-duplicates.** Without it, −0.0007.
- **The record.** Every training question scores its own candidates. How often was a passage wanted, and how often chosen? One that another question wanted badly and did not take was probably collected for that question. With it, +0.0024.

A tested the first one and refused it, B avoided it, D uses it. All three are zero on any other collection, so they play no part in the BEIR scores.

## The breakthrough that was not one

In trial 125 C let training questions compete for passages, and a score on training questions jumped from 0.352 to 0.41. It went looking for the reason. The labels had come back in a circle: another question's score for a passage already knew that the passage belonged to the current question. With the labels taken out, the gain was almost zero. What was left of it became the record above (trials 125 and 189 to 200).

## What helped

C's own measurements on 10,000 held-out training queries:

| Version | Change | MRR@10 |
|:--|:--|--:|
| start | BM25 | 0.1654 |
| 1 | translation over the whole collection, evidence per word, first two tables | 0.3262 |
| 3 | tables fitted to convergence, two more tables | 0.3314 |
| 4 | smoothed reciprocal rank in the objective | 0.3360 |
| 5 | where the substitute of a missing word stands | 0.3389 |
| 6 | rare words borrow evidence from their class | 0.3409 |
| 7 | another member of the class counts against, a near-synonym for | 0.3422 |
| 8 | four folds, 480,000 questions for the weights | 0.3430 |
| 9 | corrected scale, comparison of the top 40 | 0.3423 |
| 10 | words of similar form in the translation table | 0.3442 |
| 11 | neighbours from the same page | 0.3444 |
| 12 | the record | 0.3468 |

From version 8 on the steps are smaller than the error of this measure, about 0.001. C judged them on a cross-validated set of 460,000 questions. The final program has 0.336 on the internal development queries, which are other questions.

Taking out all four tables costs 0.031. No other single piece costs more than 0.004, because they overlap.

## Judgment calls

- The four tables are bilinear: no hidden layer, no nonlinearity, but the closest thing to a neural network here and the most useful part.
- The evidence from other questions' labels remembers the dataset. It does not understand the text. For the record C uses scores of its own program on training queries, which it does not count as a teacher model.
- C also uses broken words and stuck-together punctuation in MS MARCO passages. They say how the dataset was made. Without ownership, near-duplicate ownership and these traces, MRR@10 falls by 0.0063.
- A whole paragraph as a query is its weak spot. On ArguAna and Climate-FEVER it is below BM25.
- Fitting is not bit-for-bit repeatable. On a collection with words it never saw, neither is the index: rebuilding SciFact changed the order from rank 189 on in 7 of 300 queries.

## Files

`program/retriever.py` holds the three entry points and `pipeline.py` the fitting in order. `stage.py` is the first search, `evidence.py` the evidence, `tables.py` the counted tables, `blocks.py` the four large tables, `company.py` and `record.py` the last two steps, `spelling.py`, `forms.py` and `page.py` what their names say. The C++ is in `native/`.
