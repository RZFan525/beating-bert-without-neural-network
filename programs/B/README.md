# B · A price for every kind of evidence

B learns from the labels what each kind of evidence is worth and adds it all up in two rounds of ranking. A matched word is only one kind. Others are the words around the match, what the passage would be asked about, and whether other good candidates agree with it. Questions and statements get different prices.

| Source | Model | Fit | MS MARCO index | Query, p95 |
|:--|--:|--:|--:|--:|
| 17 files, 2,054 long lines | 13.75 GB | 2.7 h, 57 GB of memory, 99 GB of temporary disk | 7.0 GB | 141 ms |

## What happens to a query

1. **Rewrite it.** Each word is weighted by how often words like it appear in marked answers. Up to 25 related words are added: *feet*, *sea* and *level* for *altitude*; *homeowner*, *association* and *condo* for *hoa*. Misspelled words are traced back over one or two keystrokes.
2. **Score the whole collection** with these words and keep 60,000 passages.
3. **How much does it look like a question?** The answer sets the mix of two sets of coefficients, one for questions and one for any text.
4. **First ranking.** An additive model scores the 60,000 and keeps 10,000.
5. **Second ranking**, with more expensive evidence:
   - the words before and after a match, priced by the form of the question;
   - which words people would use to ask about this passage, read off its full text;
   - which word of the passage somebody most likely typed. On 30,000 examples it had not seen, its first guess was right 73% of the time, against 39% for TF-IDF;
   - how much the passage resembles the marked answers of similar old questions;
   - how far the candidates support each other;
   - three tables of what the ranking so far still gets wrong for each kind of question.
6. **Long documents** over 130 words are cut into overlapping pieces of about 80 when the index is built.

## How it learns

The tables are counts and ridge regressions in closed form. Both rankings are additive conditional logit models, fitted by iteratively reweighted least squares. Before a training query is scored, its own contribution is taken out of every table. B also cuts statements out of marked passages by a fixed rule and trains on them as queries, so it has seen queries that are not questions.

A new collection needs a new index and no labels.

## What helped

Each row has its own starting point, so the rows do not add up. All on the internal development queries.

| Change | Effect |
|:--|:--|
| word weights from labels | MRR@10 0.170 → 0.192 |
| related words | Recall@1000 0.890 → 0.912 |
| words around the match | MRR@10 0.244 → 0.269 |
| which words would ask for this passage | MRR@10 0.277 → 0.288 |
| tables of remaining errors | MRR@10 0.310 → 0.323 |
| more candidates, 60,000 and 10,000 | Recall@1000 0.966 → 0.971, MRR@10 unchanged |

With steps 1 and 2 alone MRR@10 is 0.194, and 0.327 with all of it. B built and measured ten different mechanisms and kept eight.

## Judgment calls

- Two sets of coefficients are mixed per query. B reads this as one model whose coefficients vary with the query, scored once. You may call it an ensemble.
- B handed in version 14 (0.3274) although version 11 scored a little higher on internal development (0.3289). The gap is within the error, and version 14 has the better recall. Its report says so.
- A few constants were chosen between internal development and 17 test collections that B made itself.
- It left out on purpose: boosted trees, random forests, self-training, and evidence that a passage already belongs to another question.

## Files

`program/retriever.py` holds the three entry points and `learn.py` the fitting. `gam.py` and `gam.hpp` are the additive model, `residual.py` the tables of remaining errors, `rank.cpp` and `rank.hpp` the search itself, `events.hpp` what surrounds a match, `variants.hpp` spelling relatives, `store.cpp` and `index.hpp` the collection and its index, `text.hpp` text handling, `train.cpp` and `stats.cpp` code used only by fitting.
