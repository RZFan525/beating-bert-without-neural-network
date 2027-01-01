# Agent B · 96 iterations · Could you guess the query from the answer?

Read a passage and pick the word you think someone typed into the search box. B tried this in **T14**. By **T89** it had found an exception. When the whole collection consists of questions, the searcher may want another way to ask the very same thing.

[中文](iterations.zh.md) · [Method](README.md) · [Final code](program/) · [Full results](../../results/tables.zh.md) · [All four histories](../README.md#iteration-histories)

**How to read the scores**
B compared versions mainly on the internal development set. It also tested smaller candidate lists and tasks it built from the training collection. A score means MRR@10 unless another metric is named. The earlier the first labeled answer appears, the higher the score. Compare numbers within each experiment, since the queries, collections and shortlist sizes change.

**Final scores**
Agent B scored 0.3274 on internal dev and **0.365** on the 6,980 MS MARCO Passage dev.small queries used in the blog.

The IDs follow the original experiment dashboard, including diagnostics, failed attempts and reruns. Follow-up notes appear under the original ID.

## T0–T13 · Find more answers, then put the best one first

- **T0** BM25 with stemming scored 0.1699 on internal dev. Almost every missed answer shared at least one word with the query.
- **T1** Weighting each query word by how often it appeared in labeled answers raised the score to about 0.192.
- **T2** Ridge regression predicted which other words to expect in the answer. Adding those words lifted recall at 1,000 from 0.890 to 0.912, though too many spoiled the ranking.
- **T3** B separated candidate retrieval from ranking. An additive model learned how much each signal was worth, and the text surrounding a match proved particularly useful.
- **T4** B counted which contexts tended to go with each way of asking a question. Adding this pattern table lifted the reranking score from 0.244 to 0.269 on the first 3,000 dev queries.
- **T5** More sentence patterns and information about the topics of plausible wrong answers quickly reached diminishing returns.
- **T6** Widening the shortlist from 1,000 to 5,000 recovered more answers without disturbing the top ten. B started sampling training negatives from further down the list too.
- **T7** B pooled evidence for each query word and built tables of errors the ranker kept making. The topic-level correction table cost the most to compute and helped the least, so B removed it.
- **T8** Canonical correlation analysis compressed questions and passages into 512-dimensional vectors for a full scan. Query expansion already recovered most misses, so B turned to ranking.
- **T9** Near-duplicates revealed a scoring problem. When several passages say almost exactly the same thing, content alone gives little clue which one the annotator picked.
- **T10** B checked whether several candidates pointed to the same answer. Agreement helped retrieve more relevant passages but rarely identified the one the annotator picked.
- **T11** On 364 queries, a near-copy outranked the labeled passage. Longer and shorter copies both won often enough to rule out a simple length preference.
- **T12** Allowing pairs of signals to contribute jointly raised the score from 0.2911 to 0.2946. B kept those interactions.
- **T13** B used 300,000 questions to identify combinations the ranker consistently overvalued or undervalued. Correcting those residual errors gained 0.0126 on this version.

## T14–T27 · Given just the passage, what would you type into search?

- **T14** B ranked the words within each passage by how likely someone was to type them. Comparing that guess with the actual query lifted the score from 0.2772 to 0.2806.
- **T15** B looked up similar past questions and compared their labeled answers with each candidate. Even a different passage could help if it resembled those answers.
- **T16** B ran ridge regression in reverse, using all the words in a passage together to predict the query words. That reduced the risk of counting the same clue several times.
- **T17** B checked whether a passage better answered a different known question. A small early gain looked like it might depend on this particular collection.
- **T18** Refitting the residual tables still gained about 0.006. Reverse prediction had already fixed some of the errors those tables used to catch.
- **T19** A second attempt at correcting errors by topic also failed. Most useful patterns now linked question openings to the words around a match.
- **T20** B automatically selected 40 pairs of features. Training loss fell, yet the dev score slipped from 0.3019 to about 0.299.
- **T21** On the same queries, switching from a sample to all 1,000 leading candidates erased the advantage. Sampling too often missed high-scoring wrong answers.
- **T22** B split ranking into two stages. To train the second, it kept the first ranker's top 30 and sampled the rest according to their first-stage scores.
- **T23** Removing one feature group at a time showed that passage quality added nothing independently. Agreement among candidates improved recall at 100.
- **T24** The extra training queries did more good in the residual tables than in the second ranker.
- **T25** With sampling fixed, automatically selected feature pairs helped. The stronger model no longer benefited from T17's bank of other questions, so B dropped it.
- **T26** B picked another 60 pairs. Each looked weak in isolation, but together they still improved the score.
- **T27** B merged the experimental code into the retriever and checked the vocabulary, features and candidate counts. The two implementations gave similar results.

## T28–T48 · Was the ranker fixing mistakes or getting a peek at the answer?

- **T28** When the exact query word was missing, a spelling variant turned up far more often in the answer than in a convincing wrong passage. That warranted a separate check.
- **T29** B learned which words predicted one another from the whole collection without labels. Using context to account for a missing query word helped a little.
- **T30** B grouped words by the company they kept, letting rare words borrow context from their peers. The small early gain needed a cleaner test.
- **T31** A second pass over the errors improved the holdout but hurt dev. Scores from the first pass had indirectly carried labels from the held-out fold into the second pass.
- **T32** B scored similar word forms separately. The old model often underrated passages that used a variant in place of the exact word.
- **T33** Combining reverse prediction with co-occurrence statistics helped most on missing words. For exact matches there was little extra benefit.
- **T34** Context helped predict whether a particular word would appear in the answer. More accurate word predictions didn't improve retrieval.
- **T35** B let the weight of each signal depend on the wording of the question. One extra term per feature gained about 0.0043.
- **T36** Tuning regularization separately for each type of residual gained only about 0.0005 over a shared setting. B chose 300 for all of them.
- **T37** For each held-out fold, B ran both passes of error correction entirely within the other folds. With that leak closed, the second pass helped too.
- **T38** B added spelling variants, context predictions and joint evidence for missing words to the first ranker. With 5,000 candidates, recall at 1,000 reached 0.9503.
- **T39** A search on a small collection through the actual interface kept returning the previous passage's ID. Fixing the order of reads and writes exposed a remaining weakness on long queries.
- **T40** B trained second-stage residual tables on roughly 490,000 questions. A third pass added little, so B kept two.
- **T41** A test of vocabulary from similar past questions accidentally counted the current question's own answer. Subtracting that contribution left too little benefit to keep the feature.
- **T42** B expanded the pattern table and tried adding word classes on the query side. Seven types of pattern survived, while query word classes added nothing.
- **T43** B learned feature interactions before counting the remaining errors. Adding 100 interactions took the score from 0.3224 to 0.3234.
- **T44** Extending the scoring curves beyond the range seen in training gave inconsistent results. B kept the value at the nearest boundary.
- **T45** A full rehearsal of v10 on saved training examples scored 0.3265. The residual tables made the biggest individual contribution, about 0.0126.
- **T46** Loading that same model from disk yielded just 0.3192. A column-by-column comparison revealed that the program initialized word classes and numeric bins in the wrong order, which B corrected and retested.
- **T47** B widened the shortlist through the actual search interface. Beyond 20,000 passages the top ten barely changed, but recall at 1,000 kept rising.
- **T48** Increasing first-stage training from 20,000 to 60,000 questions and adding 60 interactions raised the first-stage score from 0.280 to 0.288.

## T49–T68 · What if someone pastes a whole paragraph into the search box?

- **T49** B retested v10 on seven changes in text or query format. The residual tables helped on all seven, and agreement among candidates hurt on all seven.
- **T50** B replaced absolute passage length with length relative to the collection average. Mixed results gave little reason to switch.
- **T51** Given several answers to one question, B used a passage or sentence from one as a query for the others. Randomly thinning the collection also gave the model practice on smaller indexes.
- **T52** With these extra queries and features describing the candidate list, the second ranker matched or beat the first on every test. Agreement among candidates started helping again.
- **T53** More auxiliary examples helped statements but cost a little on ordinary questions in the first stage. The second stage recovered some of that loss.
- **T54** B ran fitting, indexing and search from scratch on a small collection. This run checked the new training procedure.
- **T55** B joined passages into articles and watched its lead over BM25 shrink as the articles got longer. It built another test with passages on the same topic to see if splitting them would help.
- **T56** At indexing time, B cut long documents at sentence boundaries and attached the title to each piece. Several long-document tests improved through the actual search interface.
- **T57** B settled on splitting documents longer than 130 words. It cost about 0.0006 on ordinary queries and helped on all four long-document tests.
- **T58** Edge cases sometimes yielded only a handful of candidates. When the list came up short, B tried again with a small floor on word weights.
- **T59** Raising the query length limit increased latency for a score change within the margin of error. The cap stayed at 40 words.
- **T60** B tested treating the title as a sentence of its own. Two tests had overwritten each other's temporary index, so B reran them in separate directories.
- **T61** Sending more passages to the second ranker gained about 0.0083 in recall at 1,000. B settled on 4,000 for now.
- **T62** B ran the retrieval-only baseline through the common evaluator. It brought 598 previously missed answers into the top 1,000 and lost 64 that the starting system had found.
- **T63** B launched the full v11 evaluation and used the wait to check unfamiliar words, small collections and remaining mistakes.
- **T64** Swapping familiar terms for new ones stripped away learned vocabulary knowledge. Relearning co-occurrence patterns in the new collection looked unlikely to recover much.
- **T65** B shrank the collection to about 4,000 passages, half the size of the smallest training collection. Ranking still worked.
- **T66** Hiding half the vocabulary during training gave the ranker practice with unfamiliar words. Adjusting weights alone couldn't replace the lost knowledge.
- **T67** An inspection of earlier failures turned up ambiguous names and similar answers. Compared with the starting system, v11 brought 2,695 answers into the top ten and pushed 260 out.
- **T68** The full version struggled with statements again. Auxiliary examples accounted for about 35% of a small trial but just 11% of the full fit, a difference worth testing.

## T69–T95 · Separate weights for questions and statements

- **T69** B fixed the auxiliary share of training weight at 36% in both stages and let some features depend on query form. These changes went into v12.
- **T70** Deeper lists barely moved the top ten but improved recall further down. With time to spare, B kept 60,000 passages for the first ranker and 10,000 for the second.
- **T71** B combined the new training mix and deeper lists in v12. A small test passed, so the full evaluation began.
- **T72** B mined question and answer pairs from the collection. Removing the question from each answer biased the estimated frequency of query words in answers downward.
- **T73** Giving seemingly reliable labels more weight helped a little in-domain. In small collections, it discounted exactly the queries the model struggled with most.
- **T74** Letting the main signals depend on collection size recovered some of the loss on ordinary questions. Label confidence then added little.
- **T75** B trained a separate model just to order the leading results. Fewer training queries qualified, and ranking failed to improve.
- **T76** Letting coefficients vary linearly with query features pushed them too far on long queries. B kept the bounded curves.
- **T77** In the full evaluation, v12 did better on statements and long queries but lost 0.0057 to v11 on ordinary questions. Ten of eleven question types declined.
- **T78** B fit separate weights for typical questions and other text, then blended them according to how much the query looked like a question. This helped balance the two tasks, though finding similar questions still suffered.
- **T79** B swapped components between v11 and v12. The first ranker, the starting scores for the residual tables and the second ranker all needed their own question-specific weights.
- **T80** Splitting questions again by length brought no clear gain. B kept a single blend based on how much the input resembled a question.
- **T81** B ran v13 on a small sample, verified that scores matched the intended blend of the two weight sets and tested edge cases.
- **T82** B used the more accurate second-stage scores to recalculate support among candidates. A gain on the first 2,000 queries disappeared over all 10,000.
- **T83** Adding more feature interactions failed to improve first place. B stopped expanding the model.
- **T84** B checked which weights short claims and strings of keywords received. Short statements fell in a gray area, but the existing blend held up overall.
- **T85** Misses beyond rank 1,000 included many typos. B allowed one or two edits depending on word length, favoring common spellings in the collection.
- **T86** Compound words and numbers joined to units affected about 0.5% of queries. B left the word-level scorer alone.
- **T87** B checked predicted probabilities against actual hit rates. Popular topics with many similar past questions were harder, but no consistent calibration error explained why.
- **T88** Compared with the starting system, v13 recovered 1,193 answers from beyond rank 1,000. Its small top-ten loss relative to v11 was spread across question types.
- **T89** When most documents were questions, users often wanted another way of asking the same thing. Reducing the weight of the answer-finding model improved similar-question retrieval.
- **T90** B checked candidates too far down the list to appear in training. They rarely affected the leaders, so adding hours to training for a deeper list made little sense.
- **T91** For v14, B added spelling correction and adjusted weights by the fraction of questions in the collection. B set the criteria for replacing v13 before the full run.
- **T92** B sampled 36 queries with answers at ranks 101 through 1,000. When several passages answered equally well, their wording rarely revealed which one had been labeled.
- **T93** Weighting labels by confidence only for ordinary questions in large collections still failed to improve first place. Queries trained on smaller samples helped full-collection search too.
- **T94** Tests on long questions and two questions in one found no reliable threshold for switching weights.
- **T95** The top-ten score met the preset criterion for v14, and recall at 100 held up. B froze v14 at 0.32743 on internal dev.
