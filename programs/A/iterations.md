# Agent A · 86 iterations · What is a query word worth?

The words *long* and *cost* occur about equally often in the collection. Yet when someone searches for one of them, *cost* is several times as likely to appear in the answer. A already had two ranking stages working before it went back to change the price of a word in **T66**.

[中文](iterations.zh.md) · [Method](README.md) · [Final code](program/) · [Full results](../../results/tables.zh.md) · [All four histories](../README.md#iteration-histories)

**How to read the scores**
A initially used the internal development set for comparisons. From T5 on, it set aside separate training queries to tune parameters. A score means MRR@10 unless another metric is named. The earlier the first labeled answer appears, the higher the score. Compare numbers within each experiment, since the queries, collections and shortlist sizes change.

**Final scores**
Agent A scored 0.3102 on internal dev and **0.342** on the 6,980 MS MARCO Passage dev.small queries used in the blog.

The IDs follow the original experiment dashboard, including diagnostics, failed attempts and reruns. Follow-up notes appear under the original ID.

## T0–T10 · How much does it matter where a word appears?

- **T0** Plain BM25 scored 0.1608 on the internal development set. Many answers were already on the shortlist, buried well below the top.
- **T1** Stemming, dropping common function words and tuning BM25 brought the score to 0.1813.
- **T2** A linear model learned which query phrases go with which passage words. Fixing double counts and concurrent updates let it reproduce the BM25 ranking when given just that one score.
- **T3** A added one group of features at a time to the same shortlist. Looking at the words and punctuation around a match and whether it began a sentence took the score from 0.2063 to 0.2285.
- **T4** With the full training set, reranking the top 200 scored 0.2432. Some first-place passages answered the question perfectly well but carried no relevance label.
- **T5** Tuning regularization helped more than adding another set of features. From here on, A set aside 10,000 training queries to tune parameters.
- **T6** Of the ways to recover missing answers, one was remarkably cheap. Simply keeping 10,000 candidates put about 96% of answers within reach.
- **T7** Reranking more passages actually hurt. A switched to conditional logit and corrected for each negative's sampling probability, making it safe to widen the pool.
- **T8** Four more sets of matching features did little on their own and slightly hurt when combined.
- **T9** One unusually long query overflowed a fixed-size hash table. A sized it to the feature count and restarted training.
- **T10** Dropping features that described the passage alone barely mattered. Showing the model more plausible wrong answers helped a little.

## T11–T24 · Are the question and the passage talking about the same thing?

- **T11** Increasing the first ranker's training set from 60,000 queries to roughly 450,000 lifted the held-out score from 0.270 to 0.288.
- **T12** Letting the leading passages support one another recovered more answers in the top 100 but did little for the top ten. Borrowing answers from similar past questions added just 0.001.
- **T13** A factored word co-occurrence counts into vectors and used labels to learn a bilinear map between questions and passages. This beat plain cosine similarity.
- **T14** A second ranker learned how much to trust each group of signals. Training on the top 1,000 now worked even when search reranked 10,000.
- **T15** Giving BM25 more weight directly in the first ranker slowed convergence. A left that adjustment to the second ranker.
- **T16** Splitting passage vectors into more types made training take about 2.5 times as long for no clear gain. A kept the simpler version.
- **T17** The more ready-made question and answer pairs A mined from web pages and mixed into training, the worse it did. Searchers seemed to pick a different kind of answer.
- **T18** A hashed word strings and prefetched the next batch of weights. Scoring ran about 2.5 times as fast at the same quality.
- **T19** A held each passage fixed and made the real query compete with other queries. Adding that reverse task slightly lowered the held-out score.
- **T20** More training passes, new features and another round of mining hard negatives all moved the score by less than 0.002.
- **T21** A built seven tests to simulate a change of domain. Specific word pairs lost some of their edge, while position and approximate matches still helped.
- **T22** With all the training data, rare features often picked up another feature's weight. Two counting tables filtered rare entries, and fingerprints caught collisions among the survivors.
- **T23** The new table brought the first ranker to 0.2951 on held-out queries. Limiting the size of each Newton step kept the second ranker from diverging.
- **T24** The first end-to-end run through the common evaluator scored about 0.303 on internal dev. BM25 retrieved 10,000 passages and two rankers reordered them.

## T25–T38 · Can the first page and the next nine use different rules?

- **T25** A set each feature's initial weight according to how well it predicted answers on its own. Reusing the same evidence this way hurt ranking.
- **T26** A separate signal for word variants slightly improved recall at 100 but left the top ten unchanged. A set it aside.
- **T27** Very few queries contained a word missing from the entire collection. Even perfect spelling correction looked worth at most about 0.001 overall.
- **T28** After rebuilding the index on other collections, A struggled most with queries made by copying keywords out of passages. Raising BM25's weight across the board hurt ordinary questions.
- **T29** A stitched passages into long documents and averaged the whole document's score with the best window's score. That beat scoring the whole document alone by about 0.047.
- **T30** A borrowed word frequencies from the large collection to estimate rarity in small ones. Random samples looked too much like the original, so single-topic collections came next.
- **T31** A froze the top ten and rewarded passages resembling the leaders only from rank 11 onward. Recall at 100 improved without disturbing the first page.
- **T32** Searching again with words from the top passages recovered about another percentage point of answers. Nearest neighbors of the query vector recovered very few.
- **T33** A learned a separate vector mapping for each word and tried histograms of word similarities. Neither improved the top ten.
- **T34** A tried 16 small, single-topic collections. A word like DNA can be everywhere in a specialist collection, so general word frequencies proved a better guide to rarity.
- **T35** Replacing domain terms with unseen words cost only about 0.02. Positions and patterns of matches still gave A an edge over BM25.
- **T36** A fresh set of queries confirmed the benefit of a second search. A settled on 30 words from the top 20 passages to retrieve 2,000 more.
- **T37** Splitting credit among near-identical passages didn't help. Spot checks turned up many equally good answers with only one marked relevant.
- **T38** Learning the feedback weights for ranks 11 and below did about as well as fixed weights. A kept the fixed ones.

## T39–T64 · Can a search for temperature find Fahrenheit?

- **T39** IBM Model 1 learned word correspondences from labeled pairs and from sentences in the same passage. Crediting a match to any one of several alternatives improved scores on both query sets.
- **T40** The same translation table worked better as eight numbers in the second ranker than as thousands of features in the first. The smaller representation improved the top ten.
- **T41** A combined the second search with more training negatives and scored about 0.305 on internal dev. Most of the gain over the previous version came in recall.
- **T42** Adding the translation table to the full pipeline still helped, though less than when reranking just 1,000 passages. The stronger first ranker already handled some of those cases.
- **T43** More negatives looked less promising after a domain change and more than doubled fitting time. A decided to compare again with the translation table held fixed.
- **T44** Using 25 or 75 negatives per query was a tie across domains. The 75-negative version had a slight in-domain edge, so A ran it first and saved the cheaper one for comparison.
- **T45** Penalizing passages already chosen for other training queries gained about 0.005 to 0.007. A dropped the shortcut because it depended on how the collection was labeled.
- **T46** With more queries for the second ranker, A tested whether it helped to identify the least supported query word. It helped a weak first ranker, but the gain vanished at full scale.
- **T47** Suspecting noisy labels, A gave the hardest examples less weight. The further it cut their weight, the worse the ranking got.
- **T48** A tuned regularization again after training to convergence. The original value of 0.1 was still near the optimum.
- **T49** Using the translation table to retrieve candidates helped most when query and answer barely shared a word. A capped expansion terms per query to keep long searches fast.
- **T50** In-domain scores soon leveled off as A fed the translation table more unlabeled text. Recall and cross-domain results favored sampling one sentence per passage.
- **T51** Doubling the word vectors from 160 to 320 dimensions added 1.4 GB to the index and barely changed the top ten.
- **T52** A let the second ranker adjust weights by opening word, query length and word rarity. It reserved 50,000 queries to estimate those differences reliably.
- **T53** Should two words get an extra bonus for appearing together if they usually do? Adding their usual co-occurrence rate didn't help.
- **T54** A trained a second translation table on plausible wrong answers. Both tables recognized the topic, but the ratio of their probabilities did little to identify the right answer.
- **T55** A let the model pick the sentence most likely to answer the question. Better sentence selection added little beyond the existing window features.
- **T56** A checked whether similar word pairs deserved more freedom to vary in weight. The statistics gave little support for the idea, saving a training run.
- **T57** Combining translation, extra candidates and query-dependent weights brought internal dev to 0.3102.
- **T58** A treated BM25's top three passages as weak positives for the translation table. The more it added, the worse it did.
- **T59** Even when the model was unsure, letting feedback from leading passages change the top ten didn't help. A kept the bonus for rank 11 onward.
- **T60** A retuned each feature group's weight scale. A gain from amplifying bilinear features on a small sample disappeared at full scale, and 12 passes were enough.
- **T61** A grouped similar words so rare pairs could borrow statistics from their classes. The vector maps already provided much of that information.
- **T62** Differences between nearly identical sentences often came down to a number or a place name. Treating the differences as examples of synonyms didn't work.
- **T63** Cutting negatives from 75 to 25 per query halved fitting time at a cost of about 0.001, within the measurement noise.
- **T64** A rechecked BM25 settings and long-document scoring. The original parameters held up, and averaging the best window with the whole document helped most when only one part was relevant.

## T65–T77 · Let the labels put a price on each word

- **T65** A learned to recognize function words by how often they occurred in answers. Rare ways of opening a question fell back to a more common question type.
- **T66** Two equally rare words can have very different odds of turning up in the answer. Learning a weight for each word from labels beat a hard cutoff based on a stop list.
- **T67** Learning the term-frequency saturation curve and length penalty slightly hurt. A kept BM25's formula and changed what each word was worth.
- **T68** A trained on 100,000 queries and ran both searches. Learned weights helped find candidates, while ordinary word rarity still worked well for measuring query coverage.
- **T69** A updated the translation table at indexing time using sentences from the new collection. The less often it had seen a word, the more it trusted the new counts.
- **T70** Removing the hand-built word lists entirely cost about 0.0028 on internal dev compared with T57. A enlarged the holdout to investigate the small gap.
- **T71** A added tests for titles and long queries. Pairing sentences only with nearby words in long documents cut index construction from 262 to 148 seconds in a stress test.
- **T72** A expanded the holdout to 30,000 queries and isolated the second ranker. Passage form, question templates and nonlinear terms showed small in-domain gains.
- **T73** Two query sets disagreed about which version was better. With similar top-ten scores overall, A picked the word weights with better recall at 100.
- **T74** Squared terms helped a little in-domain and hurt elsewhere. A removed them and kept question-specific weights close to the shared ones.
- **T75** Doubling or tripling the candidate count gained only about 0.0012 in recall at 1,000 and left the top ten unchanged. A abandoned the expansion.
- **T76** The first ranker picked its own highest-scoring mistakes to train alongside random negatives. Once the second ranker was calibrated, the first could also train on those calibration queries.
- **T77** The combined model with learned word weights, templates and hard negatives matched or beat all three previous best scores in the common evaluator. It became the provisional pick.

## T78–T85 · One last round of taking things out

- **T78** Similar passages helped some predictions but barely moved answers up the list. A skipped the cost of building a neighbor table.
- **T79** Restoring layout information lost during tokenization added little to what the features already captured.
- **T80** A joined two questions with *and* and counted a passage answering either half as relevant. The final design still beat BM25.
- **T81** Canonical correlation analysis mapped queries and passages into a shared vector space. After the lexical filter, topic similarity did little to break ties.
- **T82** A refit the final design with the last 30,000 queries set strictly aside. Dropping squared terms cost only about 0.001 in-domain, so they stayed out.
- **T83** A removed components one by one. The word vectors contributed less at full scale, but tests on other domains still favored keeping them.
- **T84** A reran the selected code and got 0.31023 on internal dev, virtually tied with T57. A gain of 0.0037 in recall at 100 settled the choice.
- **T85** An audit found that 997 queries in a synthetic duplicate-question test had appeared in training. Removing that test and rechecking the affected conclusions left the choice unchanged.
