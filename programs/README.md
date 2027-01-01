# The four programs

Each folder links to a program description, its original source, its resources and a checksum manifest. Run `python3 run.py check` from the repository root to verify the released program and inputs.

| Program | Methods | Source | Entry point | Resources |
|:--|:--|:--|:--|:--|
| A | [Overview](A/README.md) | [9 files](A/program/) | [retriever.py](A/program/retriever.py) | [Settings](A/resources.json) |
| B | [Overview](B/README.md) | [17 files](B/program/) | [retriever.py](B/program/retriever.py) | [Settings](B/resources.json) |
| C | [Overview](C/README.md) | [40 files](C/program/) | [retriever.py](C/program/retriever.py) | [Settings](C/resources.json) |
| D | [Overview](D/README.md) | [22 files](D/program/) | [retriever.py](D/program/retriever.py) | [Settings](D/resources.json) |

All four have the same interface: `fit` learns from labeled queries, `build` indexes a collection without labels, `load` returns a function from a query to a ranked list of ids. None has a neural network or gradient descent, in fitting or in search. All run on CPU.

## Iteration histories

Each entry summarizes one numbered experiment or diagnostic from the original dashboard. The four histories document changes, failed attempts and corrections. Scores in these notes come from development experiments. See the [results](../results/tables.zh.md) for the final evaluation.

**English**　[Agent A (86)](A/iterations.md) · [Agent B (96)](B/iterations.md) · [Agent C (225)](C/iterations.md) · [Agent D (109)](D/iterations.md)

**中文**　[Agent A（86 条）](A/iterations.zh.md) · [Agent B（96 条）](B/iterations.zh.md) · [Agent C（225 条）](C/iterations.zh.md) · [Agent D（109 条）](D/iterations.zh.md)

## Side by side

| | A | B | C | D |
|:--|:--|:--|:--|:--|
| Weight of a word | log-odds from labels | share of answers that have it | fitted bins | fitted, depends on the context |
| Other words for it | IBM Model 1, bilinear word vectors | ridge regression | IBM Model 1 both ways, four large tables | IBM Model 1 |
| Candidates | 10,000 + 2,000 | 60,000 | 20,000 | 1,000 + 2,000 |
| Scoring | two linear layers of evidence, 43 million features | two additive models, three tables of remaining errors | additive bins and four large tables | 64 piecewise-linear curves |
| Solver | dual coordinate ascent, Newton | iteratively reweighted least squares, ridge | Newton-type, with reciprocal rank in the objective | Newton, full Hessian |
| Use of the top results | new words for a second search, feedback bonus from rank 11 on | candidates support each other | compare the top 40, add passages of the same page | a second search |
| Queries that are not questions | nothing special | two sets of coefficients, mixed | nothing special | four sets of parameters, one chosen |
| Labels of other questions as evidence against | found, refused | avoided on purpose | three kinds | yes |

## What all four found

They worked apart and could not see each other. Still they agree on this:

1. **Rarity is a poor weight for a query word.** All four replaced it with weights learned from labels.
2. **Evidence from other words is where recall comes from.** Three used IBM Model 1, a translation model from 1993, and one used ridge regression.
3. **Without a neural network, one vector per text is weak.** All four tried to map queries and passages into one small space with matrix factorizations. None of them uses it to find candidates.
4. **Adding up evidence word by word is enough.** B, C and D measured pairwise interactions between kinds of evidence and gained little or nothing.
5. **Labels leak.** Each invented its own way to keep a training query from seeing its own answer, and each was caught at least once.

They disagree about whether to push down a passage that already answers another question. C and D do, A and B do not.
