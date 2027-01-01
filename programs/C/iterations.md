# Agent C · 225 iterations · When does a missing word count against a passage?

Ask about week six and get a passage about week seven. In **T119**, C realized that a very similar word could give away a wrong answer. A second clue kept C busy from **T28** to **T200**. How often had a passage looked like the answer to an earlier question, only for a different passage to get the label?

[中文](iterations.zh.md) · [Method](README.md) · [Final code](program/) · [Full results](../../results/tables.zh.md) · [All four histories](../README.md#iteration-histories)

**How to read the scores**
C set aside 10,000 training queries for routine comparisons and used cross-fitting to detect small changes. T200 cross-validated the final weights within that holdout. T222 reports the finished program's score on a separate set of 10,000 internal development queries. A score means MRR@10 unless another metric is named. The earlier the first labeled answer appears, the higher the score. Compare numbers within each experiment, since the queries, collections and shortlist sizes change.

**Final scores**
Agent C scored 0.3362 on internal dev and **0.370** on the 6,980 MS MARCO Passage dev.small queries used in the blog.

The IDs follow the original experiment dashboard, including diagnostics, failed attempts and reruns. Follow-up notes appear under the original ID.

## T00–T25 · Can a passage answer the question without using its words?

- **T00** C ran the starting BM25 system on the entire internal development set and scored 0.1606.
- **T01** C compared three approaches to indexing words. Between keeping every spelling and applying a full stemmer, C chose to merge only inflections such as plurals and past tenses.
- **T02** Other passages overlapping the answer contained about a quarter of its missing query words. C made a note to try using those neighbors.
- **T03** Among 6,000 training questions, 84% of answers lacked at least one content word. C would look both at the role of the matches and at what could explain each missing word.
- **T04** Forcing missed answers into training lists taught the model to favor low BM25 scores. Keeping only positives that retrieval found and correcting for sampling lifted the score from 0.1386 to 0.2177.
- **T05** An exact line search for Newton steps raised the score from 0.2741 to 0.2800 with the same features. C repeated earlier comparisons that hadn't converged.
- **T06** C added word translations and sentence patterns separately to the top-200 reranker. Together they scored 0.2802, better than either alone.
- **T07** C factored word co-occurrence counts into vectors and searched the whole collection for nearest neighbors. Even a supervised mapping reached only 0.321 recall at 1,000.
- **T08** Trying vector similarity in the ranker exposed an overlap between the queries used to learn the mapping and train the ranker. After splitting them, topic similarity did little for the top 200.
- **T09** Borrowing answers from similar past questions added about 0.002. C kept the idea in reserve.
- **T10** Widening the initial list from 200 to 1,000 helped little by itself. C turned to distinguishing the candidates already in hand.
- **T11** Distinguishing rare matches, ordinary matches and passage openings made the pattern features much stronger on their own. They added almost nothing to the combined model.
- **T12** C taught a table to recognize sentence patterns the current ranker often misjudged. This first table of residual errors lifted the score from 0.2678 to 0.2886.
- **T13** Word prominence and the best matching sentence helped distinguish a passage about a subject from one that mentioned it in passing.
- **T14** C added the neighboring text identified in T02. It filled in missing words but seldom changed which of the top 200 passages was best.
- **T15** A second residual table learned how to match a word depending on how the question used it. This complemented the passage-level pattern table.
- **T16** Shrinking singular values left just a few dozen dominant directions in the residual tables. Ridge regression worked better.
- **T17** C grouped words into 1,000 classes by co-occurrence so rare words could borrow evidence. Adding the classes directly to the correction table gave no gain.
- **T18** Under a strict definition of near-duplicates, a close copy outranked the labeled answer on 594 of 7,387 queries.
- **T19** Training on all 200 leading passages per query instead of a sample of 40 lifted the score from 0.2963 to 0.2978.
- **T20** C tried consensus among candidates, pairs of features and different weights for different question forms. None beat simply adding the signals.
- **T21** Doubling the training set for the passage-level table from 70,000 to 140,000 questions raised the score from 0.2885 to 0.2908. More data still looked promising.
- **T22** C learned which words in a passage a person was likely to use in a question. Adding those probabilities raised the score from 0.2954 to 0.2987.
- **T23** Dropping training negatives that almost duplicated the right answer barely changed the ranking.
- **T24** C looked for translations within a small window and used word vectors to find substitutes for missing words. Both helped a little, so C kept both.
- **T25** Each half of the training queries supplied translation and question-word probabilities for the other half. Fitting the two residual tables in sequence suggested smaller correction steps would work better.

## T26–T49 · When several passages answer correctly, which one gets the label?

- **T26** C read 45 ranking failures and 45 retrieval misses. Many first-place passages also answered the question, prompting a closer look at the labels themselves.
- **T27** C checked which training question had already claimed a passage as its answer. Penalizing it when that question was very different from the current one raised the score from 0.3012 to 0.3060.
- **T28** For unlabeled passages, C used BM25 to guess which past question each one answered best. A gain of just 0.0003 called for another trial with a stronger model.
- **T29** Even C's best ranker couldn't improve on using the known labels alone. C dropped the guesses.
- **T30** Passing a known label to similar passages via shared sequences of eight words didn't help either.
- **T31** Fitting the residual tables to convergence made the predicted probabilities more accurate. The order of results barely changed.
- **T32** A first-stage model trained on BM25's top 200 could win on that shortlist. Against the whole collection its recall at 1,000 fell to 0.702, well below BM25's 0.857.
- **T33** C repeatedly mined hard negatives from the full collection, keeping the top 100 and sampling the rest. On the same 2,000 queries, recall at 1,000 rose to 0.911.
- **T34** C retrained the ranker on those new shortlists. Reranking 200 scored 0.3121, and reranking 1,000 scored 0.3132.
- **T35** Reverse translation, predicting answer words from the query, added about 0.0014.
- **T36** Fitting separate weights just for the top 20 or top 50 failed to improve either ranking.
- **T37** With a broader definition of near-duplicates, 3,199 of 10,000 queries had a variant of the answer in the top 50. The earlier count understated the problem.
- **T38** A question mark in a query was associated with how often words ran together in its answer after web extraction. The formatting on each side might reveal which batch the text came from.
- **T39** Pairing capitalization, punctuation and other details of query and passage formatting raised the score to 0.3165.
- **T40** C used AVX2 to score in parallel and precomputed a length table. Time per query under concurrent load fell from 30 to 4.9 milliseconds, making it practical to rerank 5,000 passages.
- **T41** The lookup table for similar past questions included the training question's own answer. C discarded the result.
- **T42** C learned when to correct rare spellings from labeled pairs. Of 73 edits across 10,000 held-out questions, 52 produced a word in the answer.
- **T43** With two-fold cross-fitting, C generated the top 1,000 candidates for about 380,000 queries so the residual tables could learn from the new lists.
- **T44** C tried inferring a passage's extraction batch from the format of the other high scorers. The query's own punctuation and casing already gave as much information.
- **T45** C picked a group of similar passages first, then chose a version within that group using separate weights. Picking the labeled version was still hard.
- **T46** After reading 14 groups of near-duplicates, C compared their distinct beginnings, endings and words. Accuracy within groups rose from 45.0% to 46.7%.
- **T47** C considered splitting probability among close copies. More common content also attracted more labels, undermining the case for a blanket penalty.
- **T48** C merged the experimental code into one retriever and tested fitting, indexing, repeated searches and empty queries on a small sample.
- **T49** C added 36 features describing differences within each group and the labels of other versions. The regular ranker gained little from them.

## T50–T79 · Where did the gains go when C put the pieces together?

- **T50** C fixed each group's total probability and let the features from T49 divide it among the members. Both halves of the test gained about 0.0019, so C kept the step.
- **T51** Giving less weight to questions where the model could barely find the answer produced inconsistent gains. C kept equal weights.
- **T52** C regenerated hard negatives from the raw collection with the integrated retriever. Its first stage matched the experimental version, so subsequent trials used the new code.
- **T53** C relearned the link between question wording and sentence patterns on the new hard negatives. Adding the table helped straight away, while discounting the hardest queries still didn't.
- **T54** C doubled the number of passage features from 30,000 to 60,000 and singled out the sentence covering most of the query. The score reached 0.3166.
- **T55** Several ridge penalties for the residual tables looked equally good. A larger sample at T69 would overturn that conclusion.
- **T56** Refitting the word-level correction table on top of the sentence patterns raised the score to 0.3197. The smaller vocabulary was enough.
- **T57** Version 1 reranked 5,000 passages and then handled near-duplicates, scoring 0.3262 on held-out queries. Deeper lists helped mainly with recall.
- **T58** C compared training-time scores with actual indexing, loading and search. Only three of 1,500 queries differed, owing to spelling correction and numerical precision.
- **T59** C built tasks in several search styles from the training collection. All beat the starting system, with much smaller gains when the inputs looked less like questions.
- **T60** Giving the final ranker more questions helped more than further tuning regularization. C planned to reserve 120,000 queries for it.
- **T61** C split both residual tables by types of query or passage feature and learned weights for each part. The original scores for the two whole tables worked better.
- **T62** C redid T41 using a completely separate bank of past questions. The 50 closest questions added no benefit, so C dropped that approach.
- **T63** C estimated how often web pages supplied usable question and answer pairs or joined and split spellings mattered. Neither looked worth adding.
- **T64** C separately evaluated translation over the full collection and reranking by word roles. Each rescued hundreds of queries the other missed, so C combined them.
- **T65** Cross-fitting let questions used to build tables also train the ranker. Going from 38,000 to 118,000 queries helped, but going on to 439,000 added just 0.0002.
- **T66** Giving more weight to signals that replicated across two halves improved likelihood but barely moved the ranks. C switched to measuring rank changes directly on 400,000 cross-fitted queries.
- **T67** On the larger sample, C tried all 435 pairs of features. Together they gained only about 0.0011, so the model stayed largely additive.
- **T68** A second correction pass appeared to add 0.0025, yet every coefficient was negative. The first pass had carried excluded labels back in, so C discarded the result and trained each fold from scratch.
- **T69** Running the solver to convergence on the larger sample improved both the pattern and word-level tables. T31 and T55 had called it too soon.
- **T70** C split each fold again so the starting pattern scores for the word table came from a model that had never seen that question. That added about 0.0005.
- **T71** A third table compared how the question and the passage connected adjacent content words. Considering every possible word pair added nothing further.
- **T72** C added rare-word classes, neighboring words and first-sentence information to the pattern table. Cutting query features from 6,335 to 2,063 preserved the gain.
- **T73** C read 45 pairs with unexplained missing words and tested spelling similarity and acronyms. Neither clearly improved the ranking.
- **T74** Version 2 put those changes together and scored 0.3269. Individual trials had predicted a gain of about 0.005, but the full run gained only 0.0007.
- **T75** The difference between sampled and complete lists was too small to explain the gap. Skipping the final refit brought back the gains from the preceding tables.
- **T76** C added tests for finding similar questions and searching with a whole paragraph. BM25 won one of the paragraph tests.
- **T77** Relearning weights from scratch at the last step erased some of the earlier gains. Regularizing the fit toward the existing solution and using more questions brought them back.
- **T78** Choosing a separate regularization strength for each of 61 feature groups slightly improved probability estimates without improving ranks. C dropped it.
- **T79** A new table of query words paired with passage words duplicated much of the translation table's evidence. The score fell slightly.

## T80–T94 · Why did changing the query format produce such a big jump?

- **T80** C used a whole paragraph to search for another answer to the same question. Selecting the 24 most distinctive words by frequency and rarity gave the best first-stage results here.
- **T81** Several ways of choosing training candidates for the final ranker scored within 0.001 of each other. C let the strongest available model pick the hard cases.
- **T82** Keeping the same features but relearning their weights for paragraph queries sent the score from 0.1003 to 0.1702. A jump that large deserved a closer look.
- **T83** Training the pattern table on 120 passages per query instead of 50 moved the score from 0.3347 to 0.3353. That hardly justified doubling memory and runtime.
- **T84** C took a single statement from an answer and used it as the query. Another big gain from refitting prompted a search for what the two tasks had in common.
- **T85** Restricting candidates to passages with a label somewhere in the collection shrank T82's huge advantage to about 0.013. The model had learned what a previously selected answer looked like.
- **T86** Special weights learned among labeled passages still helped find other answers to the same question. They transferred poorly to other kinds of similarity.
- **T87** Mixing several synthetic tasks in training looked highly effective. Then C found that the model could tell which passages had been edited.
- **T88** C rebuilt the index to search for the second half of a passage using the first, and for a related answer using a whole passage. Specialized weights helped only one task, so C went back to shared weights.
- **T89** A fourth table learned what each kind of evidence was worth for a particular way of asking. It added about 0.005 before the final refit.
- **T90** Version 3 combined the four tables with a refit centered on the existing solution. The held-out score reached 0.3314, finally delivering the gain expected in T74.
- **T91** C repeated the consensus test with more precise measurements. The resemblance between top candidates still added little.
- **T92** Extending reverse translation from individual words to adjacent pairs barely beat simply refitting the original single-word feature.
- **T93** C changed capitalization and added or removed punctuation to see how much the format features relied on the original spelling. Scores held up under common edits.
- **T94** C tested long documents assembled from passages on the same topic. It settled on splitting documents longer than 120 words into 80-word windows and keeping the best score.

## T95–T103 · Can we reward putting the answer first?

- **T95** Directly optimizing a smooth approximation to reciprocal rank helped at first, then overfit as training continued.
- **T96** C kept the likelihood objective and added a bonus for ranking the answer near the top. This limited extreme weight changes and made the ranking gains more consistent.
- **T97** All four residual tables benefited from the same combined objective.
- **T98** Even after the last refit, the gain was still about 0.0036. This time it survived the full ranking process.
- **T99** C retried T79's word-pair table with the new objective. A gain of just 0.0001 to 0.0002 left it out again.
- **T100** On 80,000 queries excluded from training the within-group selector, handling near-duplicates added about 0.0008. C kept that step.
- **T101** Version 4 used the combined objective for both the four tables and the final ranker. It scored 0.3360 on the full holdout.
- **T102** C used likelihood to choose the top 100, then reordered those 100 with weights that rewarded high ranks. The combination preserved the better recall of one model and top-ten score of the other.
- **T103** Even with the new objective, the best set of pairwise interactions gained just 0.0003. More interactions led to overfitting, so the model stayed additive.

## T104–T132 · When a similar word gives away a wrong answer

- **T104** Increasing the final ranker's training set from 58,000 to 115,000 questions appeared to add just 0.0007. C held off on allocating more data and revisited the decision in T136.
- **T105** The new objective emphasized candidates close to the answer in score. Widening the training list still gained only about 0.0005, too little for the cost.
- **T106** For each missing word, C located the passage word that best explained it. The word and word-pair tables could use that position, while the passage-level table gained nothing.
- **T107** C checked whether inflated training scores from one table misled the next. Removing the discrepancy barely affected the later tables.
- **T108** Encoding the position of the substitute directly in the word and relation tables improved the score without increasing model size.
- **T109** C added word classes to the query so rare terms could borrow evidence from their peers. With the original regularization strength there was almost no gain.
- **T110** Version 5 combined substitute positions with the two ranking steps. Reranking 5,000 passages scored 0.3374.
- **T111** Once the ranking weights were fixed, C let the tables train on the 120,000 queries previously reserved for ranking. The score rose to 0.3388.
- **T112** Word classes finally helped the word-level table when C increased regularization at the same time. A larger vocabulary alone couldn't reproduce the gain.
- **T113** C tried the same change in the sentence-pattern table. Stronger regularization erased the earlier loss, with little extra benefit.
- **T114** C gave the evidence-weight table both broad and narrow word classes. The version with stronger regularization won.
- **T115** Adding classes to word pairs and describing the text between them yielded no clear improvement in any combination.
- **T116** Version 6 combined three levels of word classes with the revised evidence-weight table. Reranking 10,000 passages scored 0.3409 on the holdout.
- **T117** C built and loaded the index and ran actual searches. Reranking 10,000 scored 0.3413, close to the rehearsal.
- **T118** C checked whether 80-word windows hurt ordinary passages. The score changed by only about 0.0001, so C kept the setting that helped long documents.
- **T119** C read 52 cases where the answer ranked second through tenth. One user asked about *week six* and got *week 7* first, a reminder that words in identical positions can mean quite different things.
- **T120** C combined the substitute's position, similarity and translation probability. A word in the same class that rarely translates to the missing word can be a clue that the answer is wrong.
- **T121** After comparing window lengths and ranking depths, C kept 80-word windows and widened the shortlist to 20,000 passages.
- **T122** Version 7 taught the word table about same-class substitutes and rival words next to a match. It scored 0.3422 when reranking 10,000.
- **T123** C reran the synthetic tests. Questions and keyword queries still improved, while whole paragraphs remained difficult.
- **T124** Empirical Bayes estimates of regularization strength came out similar across feature groups. C kept a shared setting.
- **T125** Letting other questions score the candidates sent the score from 0.352 to over 0.40. The labels had leaked back through those other questions, so C discarded the jump and found only a tiny gain after isolating them.
- **T126** C expressed each signal relative to the rest of the candidate list. The apparent advantage disappeared after refitting the full model.
- **T127** In a sample of queries where the labeled answer ranked mid-list, about four in five top hits also answered the question. Some labels looked wrong.
- **T128** Comparing five to ten words on either side of a match did little to disambiguate it beyond the existing neighboring-word features.
- **T129** C compared the current question more closely with the one a passage had answered before. Whole-sentence vectors and similarities between the differing words added about 0.0001.
- **T130** C favored passage words likely to appear in a question when learning the translation table. A small consistent gain merited another test alongside other changes.
- **T131** C learned a second translation table by taking one sentence from each of 1.63 million passages as a query and the rest as its answer. Other signals already covered most of those relationships.
- **T132** C ran the small-collection test from scratch without cached results. Fitting, indexing and repeated searches all behaved as expected.

## T133–T163 · Which earlier conclusions survive a larger sample?

- **T133** A hidden Markov model tracked where each query word might correspond to a word in the passage. The coherence of that path added information beyond individual translations.
- **T134** C estimated expected answer words in local windows of several lengths. All did slightly worse.
- **T135** C reduced T130's weighted translations and T133's positional alignment to eight features for the next version.
- **T136** With more precise measurements, going from 58,000 to 115,000 questions still gained about 0.0015. T104 had too much noise to tell when more data stopped helping.
- **T137** Stronger regularization and smoother weights across neighboring bins both fell short of what extra training queries could do.
- **T138** C implemented positional alignment and a more memory-efficient Newton solver. It checked scores and losses against the previous code before the next rehearsal.
- **T139** Another sample of close calls turned up many passages differing by just a few sentences. C decided to check which passage gave the subject of the question more prominence.
- **T140** Reusing curvature from the first Newton step cut a small fit from 150 seconds to 6. C also halved the within-group model's step whenever the loss rose.
- **T141** C revisited web extraction artifacts among the other candidates. The higher the fraction of passages with such traces, the more often the label went to a version with them, a pattern T44 had missed.
- **T142** C distinguished missing initial letters from missing spaces after periods, excluded false positives from URLs and combined these clues with passage length.
- **T143** About 1.12 million passages had a near-duplicate with a known label. The question answered by that other version looked informative enough to revisit T30.
- **T144** Only extremely similar past questions offered much of a clue. A separate search for previous answers still looked unnecessary.
- **T145** Two questions with identical text shared the same labeled passage only about 6% to 8% of the time. C tried excluding just the current training record by ID.
- **T146** The score jumped again even after C removed label ownership from scoring. Labels could also leak through which passages made other questions' shortlists, and fixing candidate selection erased the big gain.
- **T147** Cached training data used a different window length from a fresh run. C specified training and indexing lengths separately and reproduced all 11 arrays from the rehearsal byte for byte.
- **T148** Four-fold cross-fitting let version 8 train ranking weights on about 470,000 questions. With positional alignment and weighted translation, the holdout score reached 0.3430.
- **T149** On a larger sample, C compared the final refit with simply adding the scores. None of the refit settings won.
- **T150** The new objective needed a wider spread of scores. Letting thousands of independent bin weights shift together amplified chance differences in training.
- **T151** C widened the initial score range, kept the bin weights near their original values and let other signals adjust more freely. The final refit helped again.
- **T152** C added the share of candidates with extraction artifacts to the full model. It beat giving those artifacts the same bonus in every list.
- **T153** C checked whether the four residual tables would also benefit from rescaling their initial scores. They didn't, so the starting values stayed unchanged.
- **T154** Six times as many questions improved the base model in isolation. Its lead largely disappeared once the correction tables came into play.
- **T155** C revisited near-duplicate selection with about nine times the data. The within-group model still used the old score scale, which no longer matched the rest of the ranker.
- **T156** Of three clues from past questions, the label of a near-duplicate helped by about 0.0007. Identical queries and the answers to similar questions added little.
- **T157** C compared the words unique to each version and how each signal differed within the group. With more data and the right scale, features discarded at T49 finally helped.
- **T158** After testing each component separately, C settled on about 116 weights to compare candidates. Comparison with near-duplicates helped, while comparison with the whole list's average did little.
- **T159** Letting the final ranker choose the hardest rivals for the residual tables cost about 0.0007.
- **T160** C checked whether sampling gave the labeled answer an unfair advantage. The gain of about 0.003 from comparing candidates persisted under a different sampling scheme.
- **T161** A third test of candidate consensus focused on numbers and names repeated across passages. It still produced no consistent ranking gain.
- **T162** C tested four changes, including varying the list weights by question wording and length. None earned a place in the model.
- **T163** C trained the final ranking weights on complete lists of top candidates. The results still gave little reason to fit separate weights just for the leaders.

## T164–T186 · How do you bring answers back into the top 100?

- **T164** C checked whether inflated training scores from the previous stage biased comparisons within a list. Separating the training queries made almost no difference.
- **T165** C split the questions in two and looked for signals the model misjudged in both halves. The remaining word-level clues were scattered, while differences between old and new questions looked promising.
- **T166** C compared which words appeared only in the current question or only in the question a passage had answered before. Probability estimates improved appreciably, but ranks improved only slightly.
- **T167** Just 32 weights for the number of missing words on each side and overall similarity matched over a thousand weights. That brought the list comparison to 148 weights in total.
- **T168** On the holdout, version 9 scored 0.3423, just below version 8's 0.3430. All four larger folds favored list comparisons, and C found no discrepancy in the deployed search code.
- **T169** C confirmed the small gain from the table of question differences and settled on the 148 weights. It left out the other scattered signals.
- **T170** Many answers missed by the very first search contained spelling variants of query words. T73 had looked only at passages that made the shortlist and missed precisely those cases.
- **T171** C collected word pairs with shared prefixes, similar spellings or different word boundaries and learned how readily one could substitute for the other. First-stage recall rose about 0.2 percentage points.
- **T172** Reestimating the entire translation table lowered the score. Keeping existing entries fixed and filling in only missing spelling variants produced a gain in the full pipeline.
- **T173** C counted unexplained words by answer rank and checked abbreviations separately. Beyond spelling variants, it found no clear gap worth a special fix.
- **T174** Adding spelling variants to the retriever reproduced the earlier gain. Words with similar usage but different spellings added little more.
- **T175** When choosing the top 100, C rewarded rankings that put the answer inside that cutoff. Recall at 100 grew by about 0.001.
- **T176** C examined answers that made the first 5,000 but missed the reranked top 100. Many top hits were also correct, and the most obvious remaining spelling problems already had a fix in progress.
- **T177** C went back to passages from the same web page. A nearby occurrence of the rarest missing word often helped recover an answer, a benefit easy to miss when looking only at the top ten.
- **T178** Moving from individual words to adjacent pairs for forward translation yielded little extra. The downstream relation table already saw much of that information.
- **T179** C aligned overlapping passages, then used the words around the overlap and any substitutions to explain missing terms through the translation table. Recall at 100 rose about 0.0012.
- **T180** For 22 answers outside the first 10,000 results, a neighbor already ranked in the top 300. C added neighbors of the leading passages to the pool.
- **T181** Previously only the top 40 could use what a near-duplicate had answered before. Making that evidence available to all candidates also improved recall.
- **T182** C tried three overlap lengths and a second hop through the neighbors. They gave similar results, so C chose 12 shared words and one hop.
- **T183** C retested on stitched documents and actual pages. Neighbor evidence had little impact on long documents, and 80-word windows still worked well.
- **T184** C checked recall for several features it had discarded. Translation from adjacent pairs gained just 0.0004 in recall and required another 7.4 million entries, so it stayed out.
- **T185** Version 10 combined spelling variants with weights learned specifically for making the top 100. The held-out score rose to 0.3442.
- **T186** A large paired comparison between versions 9 and 10 measured a gain of about 0.00186. The improvement in recall was larger.

## T187–T205 · How many questions wanted this passage, and which picked it?

- **T187** Combining the scattered vocabulary features revealed an unexpected winner. Long word sequences at either end of a passage could almost identify the passage itself.
- **T188** C checked whether label leakage explained the gains from those long sequences. Removing some leakage left a difference worth investigating.
- **T189** C counted how often other queries seemed likely to select a passage. The more often a passage looked promising yet went unselected, the less likely it was to be labeled for a new question.
- **T190** C compared three ways of counting. Scores that used which question owned each answer again produced a huge gain on the training fold that vanished on independent queries.
- **T191** Version 11 introduced same-page text and the labels of near-duplicates into ranking, scoring 0.3444 on the holdout. Most of the benefit was still in recall.
- **T192** C hid all ownership information and reranked the top 300 for about 480,000 past questions. The statistic still behaved differently on a training fold and a completely independent query set.
- **T193** C broke the counts down by query similarity, rank and strength of competition. The final weights needed questions that had never contributed to the tables.
- **T194** In five-fold validation on held-out training queries, C combined six types of passage history with counts grouped by query similarity. The gain of about 0.0033 survived the check for T125's leak.
- **T195** Finer distinctions about which passage the other query chose and whether the formats matched added little. C used this information only on the last pass over the top 100.
- **T196** Another table linking query wording to the weight of each signal hurt across the settings tested. Four tables were enough.
- **T197** Varying hash table size and regularization changed the score far less than the measurement uncertainty. C picked the simpler implementation.
- **T198** A larger comparison of versions 10 and 11 also detected about 0.0005 in top-ten gains. Recall still accounted for most of the improvement.
- **T199** C checked whether matched words or their substitutes appeared in the most prominent part of a passage. One more residual table gained about 0.0001 at best.
- **T200** Version 12 used each passage's history of predictions and selections. C cross-fitted the last 12 weights on two halves of the 10,000 held-out queries, raising the score from 0.3444 to 0.3468.
- **T201** Ranking weights had learned from tables built on three folds, while the deployed tables used all the data. Rescaling their scores exposed no mismatch worth fixing.
- **T202** C added position on the page and page popularity. Neither improved ranking.
- **T203** Sharing a relevance label across near-duplicates lowered the score. Which version got the label was partly predictable after all.
- **T204** Passages extracted in the same batch shared writing conventions. Apart from extraction artifacts already in use, the associations were too weak to help.
- **T205** C built the index and ran searches with version 12. Scores, timing and passage histories agreed with the training-time checks.

## T206–T224 · What can we cut before freezing the code?

- **T206** C followed same-page links another hop or two to see which questions more distant passages answered. The extra reach added little beyond the near-duplicate features.
- **T207** C reversed the task, letting one passage choose among competing queries. The model learned that task better, yet the original search ranking stayed the same.
- **T208** A small end-to-end test from raw text revealed that a run without cached data computed ranking examples twice. C saved the first result for reuse.
- **T209** C measured how strongly the model remembered a training answer. This failed to predict whether the model would overrate it for other questions.
- **T210** C investigated why passages with known owners appeared to score too highly. Rewarding high ranks changed the probability scale, with no ranking error apparent.
- **T211** C replaced one-off counts with an iterative solver. The large tables could readily memorize labeled passages, and the extra work brought no usable gain.
- **T212** C applied the learned pattern weights to each sentence separately. Knowing where the evidence was concentrated added little to its total across the passage.
- **T213** C grouped queries by how often their rarest term had occurred in training questions. On 954 queries where that word had never appeared, the score rose from 0.304 to 0.542.
- **T214** C let statistically similar ways of asking a question share weights. The first update cost about 0.0023, so C stopped.
- **T215** C looked for patterns the residual tables could still learn in two independent sets of questions. The score scale exaggerated the apparent signal, and actual rank gains were tiny.
- **T216** Separate regularization for common and rare phrasings improved probability estimates without moving ranks.
- **T217** C removed 16 groups of features and five parts of the list comparison one at a time. Across the tests, no entire group looked worth dropping.
- **T218** The eight synthetic tasks showed much the same pattern as in version 7. With a whole paragraph as the query, C still lost to the starting BM25 on some tests.
- **T219** C tested a one-document collection, empty documents, control characters, non-English text and unusually long inputs. Searches returned no duplicate or invalid IDs.
- **T220** With spelling variants in the translation table, did a separate spell checker still help? On the 70 affected queries, recall at 100 rose from 0.729 to 0.829, so C kept it.
- **T221** Two fits with the same seed differed by one or two ranks on 50 of 500 test questions. Multithreaded runs weren't bit-for-bit reproducible.
- **T222** C trained on all 492,939 fitting queries and scored 0.3362 on the 10,000 internal dev queries, within the resource limits.
- **T223** The rehearsal model scored 0.3350 on that same internal dev set. Changing the questions explained most of the gap from T200.
- **T224** On internal dev, 1,655 queries had a near-copy ahead of the labeled answer. Counting those copies as correct would give 0.402, a diagnostic figure only.
