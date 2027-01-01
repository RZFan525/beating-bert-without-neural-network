# Agent D · 109 iterations · Can the same rules handle a question and a whole paragraph?

Suppose you ask two questions at once and most of the top results answer the first one. What happens if you let those results vote? **T65** explains how the second answer gets pushed down. In **T85**, voting made a comeback for statements.

[中文](iterations.zh.md) · [Method](README.md) · [Final code](program/) · [Full results](../../results/tables.zh.md) · [All four histories](../README.md#iteration-histories)

**How to read the scores**
D initially used 419,218 queries to learn word correspondences, 63,964 to learn ranking and 9,757 for validation. Later it used cross-fitting to enlarge the training sample. A score means MRR@10 unless another metric is named. The earlier the first labeled answer appears, the higher the score. Compare numbers within each experiment, since the queries, collections and shortlist sizes change.

**Final scores**
Agent D scored 0.3102 on internal dev and **0.343** on the 6,980 MS MARCO Passage dev.small queries used in the blog.

The IDs follow the original experiment dashboard, including diagnostics, failed attempts and reruns. Follow-up notes appear under the original ID.

## T1–T18 · Get the answer onto the list

- **T1** Tuning BM25's frequency and length parameters on the holdout moved the score from 0.1644 to 0.1686. There was little to gain there.
- **T2** Porter stemming brought the score to just 0.1687 but put more answers within reach.
- **T3** D grouped the misses and found few exact query terms in those answers. Bridging the vocabulary gap came first.
- **T4** The common evaluator put the starting BM25 system at 0.1606 on internal dev.
- **T5** D learned word correspondences from labeled questions and answers with IBM Model 1. Scanning the full collection for 300 queries raised recall at 1,000 from about 0.86 to 0.938.
- **T6** D used an inverted index for translations and kept only pairs occurring together far more often than chance. A roughly 25-fold speedup made it practical to mine hard negatives in bulk.
- **T7** D reestimated how often an ordinary passage would supply each clue. That gave translation matches a better baseline.
- **T8** Shuffling the document order left translation estimates unchanged. It also made random sampling easier.
- **T9** D adjusted the translation table by the ratio of observed counts to predicted counts. With stems alone the score went from 0.2067 to 0.2115.
- **T10** Adding more than 80,000 common phrases and context features lifted the score from 0.2227 to 0.2467 after three rounds, with gains still coming.
- **T11** At full scale the score peaked at 0.2537 in round four and then fell. The translation table had memorized its training pairs.
- **T12** Before scoring a training question, D subtracted that question's own counts. The score rose to 0.2582 and still hadn't fallen by round six.
- **T13** Changing how strongly rare word pairs were pulled toward the average mattered little. Updating one ratio at a time was slow, so D looked for a way to fit many parameters together.
- **T14** Searching the full collection with the new model scored 0.2459 on the holdout and 0.2463 on internal dev. The two sets agreed closely.
- **T15** D used iteratively reweighted least squares to fit context, word-class and other parameters together. This beat updating the individual ratios.
- **T16** About one in ten wrong answers in the top ten had been chosen for another question. That happened less often to the current question's right answer, a clue to revisit later.
- **T17** More queries helped on training data and hurt on the holdout. D moved the fit for structural parameters to questions that had never helped build the translation table.
- **T18** Predicting more than 10,000 query word pairs as an extra target tripled computation for a small improvement in probability estimates.

## T19–T42 · Why did better training scores lead to worse search?

- **T19** D forced one answer into each training list alongside 30 negatives. The second stage improved on training data while its held-out score fell from 0.2431 to 0.2275.
- **T20** D switched to the actual top 200 from full-collection search and trained only on lists that contained the answer. The same 52 features now raised the score from 0.2342 to 0.2611.
- **T21** Refitting the structural parameters this way showed no benefit from T18's extra word-pair prediction target. D dropped it.
- **T22** An additive ranker gave each new piece of word evidence its own score and summed the scores. The result rose from 0.2479 to 0.2745.
- **T23** D compared agreement among candidates, memory of similar questions and labels from other queries. Agreement improved the probability estimates most.
- **T24** D used retrieval lists from 200,000 past questions to see which passages might better answer another question. The gain justified extending the test to all training queries.
- **T25** D adjusted word pairs only on lists where the correct passage still qualified after removing its own contribution. The correction worked once training faced the same kind of candidates as search.
- **T26** Several ways of protecting rare word pairs scored similarly. D chose a middle setting that was stable and less prone to overfitting.
- **T27** Canonical correlation analysis mapped questions and passages into 256 dimensions. It scored only 0.059 alone and recovered few extra answers when combined with the main search.
- **T28** D checked whether several translations occurred in the same small window and varied how strongly candidates supported each other. Estimated probabilities improved more than the top ranks did.
- **T29** D searched again with two sets of topic words, one from the top 20 passages and one from labeled answers to similar old questions. Recall at 1,000 rose from 0.9320 to 0.9473.
- **T30** Adding the classes of the words to the left and right let the same query word carry different weights in different phrases. D kept the change.
- **T31** D tried nine question types, then 22. The same clue really did deserve a different weight for *who*, *where* and *how much*.
- **T32** D carried question type into the ranker and computed past-question signals from all training queries. The benefit survived the second stage.
- **T33** Letting each question type's scoring curves stray a little from the common curves lifted the score from 0.2892 to 0.2898.
- **T34** D added common word combinations from unlabeled text to the translation table. The in-domain top ten held steady, so D kept the counts for recall and new-domain tests.
- **T35** A lower pruning threshold retained more translations and raised the first-pass score from 0.2584 to 0.2695.
- **T36** D learned which words and phrases were common in labeled answers. Separate counts for the 22 question types beat shared counts.
- **T37** Using T27's vector similarity as a ranking feature still helped too little to justify it. D removed it.
- **T38** Automatically picking the strongest 12 or 40 feature pairs hurt held-out scores. D stuck with adding individual contributions.
- **T39** Scores were still rising as D fed the ranker more real candidate lists. D planned to expand training through cross-fitting and examine the first few ranks separately.
- **T40** D counted nearby query terms and checked whether they formed a phrase or shared a sentence. Since these features required the current query, they went into the second stage.
- **T41** D recorded which answer words counted for or against each common query word. The extra table helped too little to keep.
- **T42** D used EM to discover 40 or 100 question types. Neither beat the 22 hand-written categories, so D kept the rules.

## T43–T59 · Searching with questions, statements and whole paragraphs

- **T43** D tested fitting, indexing and search in separate processes on a small collection. After fixing the loading order and other issues, D began four-fold training.
- **T44** The first full development fit finished. Models that had never seen a fold's queries generated its lists, and the statistics agreed with the independent holdout.
- **T45** D let candidates vote using the ranker's own scores and refit once. It helped on a small sample, so D added the extra pass.
- **T46** The training score jumped from 0.761 to 0.878 while independent queries sank to 0.583. Labels had leaked through other queries, so D used a preliminary ranker blind to those labels to calculate competition.
- **T47** D mined questions and the text following them on web pages for extra translation training. The in-domain score didn't improve.
- **T48** D replaced literal phrases with patterns such as a number followed by *years*. Another round of translation training uncovered no new useful evidence.
- **T49** D built four tasks, including finding similar questions and retrieving a passage with a sentence. The first stage matched or beat the starting system on all four, though by less than on ordinary questions.
- **T50** D cut a sentence or half a paragraph out of each passage and used it to retrieve the rest. Training for this task raised one statement-query score from 0.216 to 0.268.
- **T51** D removed other passages containing the exact query sentence. Specialized weights still helped on three tests.
- **T52** Using all 22 question types in the first search gained little. Ordinary questions kept shared retrieval parameters.
- **T53** The second stage helped on long documents. When the collection itself consisted of questions, rules for finding answers got in the way of finding similar questions.
- **T54** D paired questions that shared a labeled answer and trained specifically for finding similar questions. The score rose from 0.206 to 0.247.
- **T55** D tightened the rules for detecting statements using capitalization, periods and opening words. The fraction of in-domain queries taking that route fell from 0.66% to 0.11%.
- **T56** D built a separate translation table for statements by using one sentence to predict the other sentences in its passage. Recall improved on three tasks.
- **T57** D switched to a specialist collection of about 10,000 medical passages. Both questions and statements still beat the starting system.
- **T58** D let high-scoring candidates vote for numbers or names they shared. The effect was within the noise, so D left those features out.
- **T59** After reformatting the code, D repeated fitting, indexing and search on the small collection. The cleaned-up version completed the full run.

## T60–T88 · When does voting among candidates backfire?

- **T60** Version 5 trained on 120,000 ranking lists. With features derived from other queries' labels turned off, it scored 0.3008 on the holdout, with no sign of T46's anomaly.
- **T61** Adding memory of past questions, competition from other queries and answer form lifted the holdout to 0.3095. The gap between training and held-out scores stayed the same.
- **T62** D joined two questions with *and* and counted an answer to either half as relevant. A second ranking pass hurt the small model, prompting a closer look at each step.
- **T63** At full scale the extra vote scored 0.3093, down from 0.3095 on the previous pass. The gain from T45 vanished, so D cut that pass.
- **T64** D trained on 32,000 examples for statements and 24,000 for similar questions. Both branches helped and fit within the storage budget.
- **T65** Turning off scoring curves one group at a time revealed what went wrong on compound questions. Voting rewarded the majority and crowded out passages answering only the other half.
- **T66** D compared four ways of handling candidate agreement. Ordinary questions barely changed, and turning agreement off worked better on other tasks, so D removed those features for now.
- **T67** D tested feature groups one at a time on 104,000 lists. Seven features measuring repetition and concentration came out, while competition from other questions and the remaining groups stayed.
- **T68** On a mix of short and long documents the original model scored just 0.334 nDCG@10. Extending the learned length penalty along its existing trend brought that to 0.454.
- **T69** With a query of over 100 words, all the leading candidates landed beyond the range of the scoring curves. Nearly identical scores left the model little way to order them.
- **T70** For evidence that accumulated with query length, D measured the gap from the best candidate in the current list. Long queries came back within the training range and ordinary queries held steady.
- **T71** D tried four more ways to choose voters and handle missing votes. Across all eight variants including T66, none improved the top ranks on ordinary questions.
- **T72** With whole paragraphs making up 40% of statement training, nDCG@10 on long queries rose from 0.369 to 0.462. Single sentences suffered, so D split their training.
- **T73** D checked how often evidence in a small collection fell in bins with too few training examples. Just 0.17% did, too few to warrant a fix.
- **T74** Version 9 combined the length correction, gaps from the best score and a separate branch for whole paragraphs. A small run passed, and full training began.
- **T75** On documents over 4,000 words long, the final length bin broke down again. Extending the correction beyond 600 words raised this test's score from 0.212 to 0.275.
- **T76** Window, proximity and sentence features had covered only the first 512 words. Reading the full text lifted the very-long-document score from 0.275 to 0.305.
- **T77** Combining repeated feature computations reduced time per row from 17.0 to 3.9 microseconds. The outputs matched exactly.
- **T78** Extra title weight and measuring positions from the start of the body did little better than treating the title as the first sentence.
- **T79** D mixed many fragments of three to ten words into the collection to see if they would crowd out full passages. Results still beat the baseline, so D made no adjustment.
- **T80** Version 10 combined the long-document and long-query changes. Greater consistency across tasks cost about 0.002 on ordinary held-out questions relative to v5, bringing the score to 0.3076.
- **T81** D compared 26,000, 52,000 and 104,000 training lists. Extra data did little for first place, so D kept the planned training size.
- **T82** Recalibrating word-pair probabilities on top of the preliminary ranker's scores gained at most 0.0011. The result was too uncertain to keep.
- **T83** Version 10 beat the starting system on 12 of 13 synthetic tests and tied on the forum collection.
- **T84** For statements alone, v10 had slipped behind an earlier version. D traced the loss to the final ranker and decided to retest candidate voting.
- **T85** D brought voting back one branch at a time. It helped single-topic statements and whole paragraphs but hurt similar-question retrieval, so D kept it only where it helped.
- **T86** D checked training size for the three auxiliary tasks. The learning curves had nearly leveled off, so D left the sample sizes alone.
- **T87** D built the index for v11 and compared actual searches with training-time evaluation. Across 9,757 held-out queries the scores differed by only 0.0002.
- **T88** D widened the first search from 1,000 to 2,000 passages and the second from 2,000 to 5,000. Few extra answers climbed high enough to matter, so D kept the original depths.

## T89–T101 · What if the text in the search box is also in the collection?

- **T89** Using titles directly as queries beat the starting system. The existing rules for choosing a query type worked well enough.
- **T90** D ran both the reformatted full program and a first-stage-only baseline on the small collection. Both passed fitting, indexing and search checks.
- **T91** Restoring the source text used to make the query dropped nDCG@10 for whole paragraphs from 0.4348 to 0.4034. Its unusually high score changed the reference point for every other candidate.
- **T92** Removing both memory of old questions and the labels of other queries cost about 0.0056. Both signals helped even when the right answer had never been labeled for another query.
- **T93** D excluded the original paragraph from both the reference score and the vote. After refitting, nDCG@10 on this test recovered to 0.4276.
- **T94** For the three auxiliary tasks, D put an exact copy of the query first and ranked the other candidates as if the copy were absent. The paragraph test recovered to 0.4354.
- **T95** Retuning regularization for the ranker and the adjustment to the top results changed little. D kept the original settings.
- **T96** D checked for overfitting in second-stage feature groups and adjustments by question type. There were signs of it in training, but tuning the penalty barely helped on fresh queries.
- **T97** D used separate questions to fit second-stage evidence and train the ranker. Likelihood improved a little without a clear change at the top.
- **T98** D used statements to search passages with titles. Having a title helped the starting BM25 and the full program by similar amounts.
- **T99** Queries whose answers were also labeled for other questions scored poorly. Only a small share of predicted probability needed correction, so D added no features.
- **T100** D tried four-fold cross-fitting on all three auxiliary tasks too. Average nDCG@10 gained just 0.0004, so the previous version stayed.
- **T101** D repeated T38's pairwise interaction test on all training lists. Different settings moved the score in opposite directions, so the model stayed additive.

## T102–T109 · Can the model search medical text without seeing medical questions in training?

- **T102** D withheld medical content in a small training run. It still beat the baseline on medical queries, but the second stage barely helped, prompting a stricter test of transfer.
- **T103** D removed medical content from both training questions and training documents, then searched only medical passages. On nDCG@10, the baseline scored 0.304, the model trained without medical content scored 0.427 and one trained with it scored 0.440.
- **T104** Keeping only answer patterns weakly tied to topic helped one set of medical questions. The gain disappeared on the stricter test.
- **T105** D learned extra translations from sentences in the new collection. The extra adaptation gave no consistent gain, though existing word co-occurrence statistics helped in the unfamiliar domain.
- **T106** On the entire internal development set, the common evaluator scored the first stage alone at 0.2722 and both stages at 0.3102. D selected the full program.
- **T107** D rechecked the auxiliary tasks with the final model. All three sets of parameters worked as expected and still clearly beat the starting system.
- **T108** D removed memory of old questions and labels from other queries separately. Both helped mainly by demoting passages that better answered a different question.
- **T109** A final query-by-query comparison across five synthetic tasks showed an average nDCG@10 gain of 0.0721 over the first stage alone. That confirmed the decision to keep the second stage.
