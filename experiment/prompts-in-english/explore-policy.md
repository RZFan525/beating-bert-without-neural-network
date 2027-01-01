# explore-policy/SKILL.md in English

*Translation. A, B and C got the [original version](../kit/agent/original/explore-policy/SKILL.md), D the [revised one](../kit/agent/explore-policy/SKILL.md).*

## Original version

*Use when iterating a non-neural text retriever from query-level feedback. Choose a discriminating experiment, preserve paired rankings, and identify regressions.*

**How to explore in retrieval**

- Keep the actions of the system apart from the researcher's choices about trials. Attach to every choice an observation that can be checked again. Do not treat unjudged documents as known negatives.
- Start from one kind of failure that repeats and from successes under similar conditions. Locate the place where a distinction gets lost. When only the final rank is known, first describe the absence or the rank, then use instrumentation to see whether the document was found, pruned or scored down.
- List concrete counterexamples for a candidate design and say which different operations two designs would trigger on the same input. When two rounds in a row have only tuned one structure, stop optimizing and list the assumptions that neither has tested.
- Run small comparisons with the same queries, the same collection and an explicit budget. Look first at the results that can decide the next step. Keep concrete lists of positives gained and lost, changes in order and common failures. Separate gains from a changed set of candidates and gains from reordering the same list.
- Use small probes only during development. A small collection may make documents look easy that could not be found before. Bring back all competing documents before you check a conclusion. After an improvement try deleting some of the rules, and keep the regression examples and the real cost.
- At the end, draw a reusable principle for experiments from one choice that has evidence, and write down when it applies, how to verify it and when it fails.

## Revised version

*Use for controlled heuristic discovery in a first-stage text retrieval experiment. Separate candidate misses from ordering errors, design paired tests, and freeze a transferable non-neural policy.*

**Let the retrieval evidence decide the next step**

For each trial keep two kinds of records that can be checked. The first describes what the retrieval program really saw and what it chose at which stage. The second records which observation made the researcher go on, change direction or stop. A short statement of the grounds is enough.

**First follow one piece of evidence, then look at a group of queries**

Group the queries in `runs/start/per_query.jsonl` by where they fail. For one labeled positive record whether it is in the original collection, whether it can enter the retrieval path, whether it was pruned, its rank before and after fine ranking, and in which round it was finally pushed out. When you only have the final list, state the fact as "not in the top 1,000". Use instrumentation to locate the cause.

From the same group find several failing and successful queries that meet similar conditions. Give the qid, the positive document, the document that was preferred, and a command that replays it. Mark what you cannot tell as unknown. An unlabeled document at a high rank may well be a good answer.

**Experiments have to separate competing explanations**

1. Keep `ideas.md` as first written. Tell strategies apart by actions that can be carried out at query time. For each proposal keep one concrete input on which they disagree, one prediction that can be measured and one condition for dropping it.
2. Give two strategies the same queries, the same training labels and the same serving budget. Change only the step under test. If one design relies on more candidates, a bigger index or more rounds of querying, add a comparison at equal cost.
3. First decide which measurements would change the plan, then decide the size of the trial. To test whether information is missing, a diagnostic script may let the positive through one gate and measure whether later steps can still recognise it. Mark this upper-bound analysis, which uses labels, clearly. It must not enter the real retrieval program or the formal scores.
4. Save the difference for every query. Separate changes of recall from changes of rank among positives already found. For queries with several positives compare the actual sets: an unchanged first rank can hide important changes.
5. Test one deletion on every new best version. Keep the smallest change that brings the gain and the examples that trigger a regression. If complexity comes back in the next round, give a reason that can be checked.

**Which comparison is most worth doing first**

| Observation | Next experiment |
|---|---|
| All five designs return almost the same documents | Find a query that should lead to opposite decisions. Compare the first internal state that differs, then check whether a later cutoff wipes the difference out. |
| Top ten improves, recall at 100 falls | Locate the new top-ten hits and the lost positives one by one. Fix the candidate set and retest ranking, then fix ranking and retest candidate generation. |
| Two rounds in a row only tuned weights | Count how often the top 1,000 has no positive. Find two candidates that no existing statistic can tell apart, and design a trial that changes how they can be reached or compared. |
| A design only works in a small collection | Fix queries and positives and bring back all competing documents. Test separately the change in collection statistics, the number of competitors and the pruning budget. |
| Two modules work alone but not together | Compare all four combinations under the same resource limits, and check the errors only one of them repairs and the additional losses. |
| Latency gets a long tail | Replay the slowest queries and similar ordinary ones. Count postings visited, scorings and working memory, and check whether the design only relies on a bigger budget. |
| Some queries keep being repaired and broken again | Keep them as regression examples. First write one rule that explains the difference between the two, then delete the old local patches. Test strings must never be written into the program. |

In the end decide only on development evidence. In `next-skill.md` write one principle for choosing experiments that can be used in other retrieval projects, with the signal that triggers it, the smallest check, its evidence and when it fails.
