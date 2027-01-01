# Beating BERT without Neural Network

[中文](post.zh.md)

Jiayi Weng’s blog post [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) kicked off a wave of interest in Heuristic Learning. Most of the excitement seemed to be in computer vision and robotics. I work in NLP, so I had a question. Could a frontier model write a program that beats BERT, the reigning champ of the pre-LLM era, without using neural networks or gradient descent?

The first thing that came to mind was BM25. If one simple formula could dominate information retrieval for that many years, search seemed like a pretty good place to look for a heuristic that could beat BERT.

Sure enough, 35 hours into a run of Claude Code with Opus 5.6, I had a program that beat BERT.

I let four agents explore independently, each in its own environment. On [MS MARCO passage retrieval](https://ir-datasets.com/msmarco-passage.html#msmarco-passage/dev/small), the best run scored **0.370** on MRR@10. [The 2019 paper reported 0.365 for BERT Large](https://arxiv.org/pdf/1901.04085). Back then, BERT got to rerank 1,000 passages that BM25 had picked out for it. Our programs had to find those passages themselves, out of 8.84 million.

I also tested two more recent systems, a BERT-based retriever called ANCE ([Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval](https://arxiv.org/abs/2007.00808)) and [BGE-base](https://github.com/FlagOpen/FlagEmbedding), which was pretrained at scale. All four agents beat ANCE (0.330). Two also beat BGE-base (0.352).

## Heuristic Learning for Search

Let me show you what Heuristic Learning looks like in search.

Let’s call the agent that ran for a little over 35 hours B. I pulled up B’s experiment plan. The very first query on the page was this one.

> how long does ups ground usually take

How many days should I expect to wait for a UPS Ground package?

B started by implementing BM25. Here’s the gist of the first result.

> Are UPS delivery estimates accurate? How long does DHL take to ship from Canada to the US? How long does UPS usually take to deliver a package?

I asked it one question. It asked me three.

The passage labeled as the answer got right to the point in its first sentence.

> Ground shipping via UPS takes 1-5 days depending on your location.

One to five days, depending on where you live. That sentence was sitting at **rank 14,573**.

If this were your search engine, what would you change?

I’d be tempted to drop the words *how long does … take*. After all, didn’t the top result get such a good score just by asking my question back at me?

But if all we have left is *UPS Ground*, what happens when I ask “How much does UPS Ground cost?” Won’t I get exactly the same results?

Before touching the code, B wrote down a hunch in its experiment plan. I’ll paraphrase.

**When you see *how long* in the question, look for *days* in the answer. It matters a lot less whether the answer says *long*.**

Makes sense. Ask the delivery driver “How long till it gets here?” and you’d like to hear “Tomorrow,” “The day after tomorrow,” or “Give it three more days.” Who’s waiting for the driver to say “how long”?

But are we really going to sit down and code up every pair, from “how long” and “days” to “how much” and “dollars”?

We had over 490,000 queries, each paired with an answer someone had picked out. B had the program count how often the answer contained *long* when the user had typed *long*. What about *ground*? Do that for every word and you’ve got a score for each one.

Would it help? B tried two changes on a separate set of 10,000 practice queries. For each change, it counted how often the labeled answer made it into the top ten when plain BM25 had missed it, and how often it fell out.

- **Drop common words.** Throw out any word that appears in more than 10% of the passages. That brought 102 answers into the top ten and pushed 175 out.
- **Learn how much each word is worth from the question-answer pairs.** That brought 370 in and pushed 161 out.

B kept the second change. Then it went back to those 490,000-plus pairs and asked which words often turn up in the answer even though the user never typed them. Now a search for *how long* could give a passage credit for saying *days*.

I tried the UPS query again. The answer had jumped from 14,573rd to 268th.

I made a point of checking the first result. Same three question marks.

Now B had a different problem. We’d found the answer. How do we get it to the top?

So far we’d been trying to guess what the answer might say if the user typed *how long*. B turned the question around.

**If this passage is exactly what the user was looking for, what did they type into the search box?**

Let’s play. I made up two sentences. You get to pick one word from each and bet that the user typed it. Which words would you pick?

> ① UPS Ground usually takes one to five business days within the US.
>
> ② This coffeemaker costs $99, and you can choose UPS Ground at checkout.

I’d circle *UPS* in the first sentence and *coffeemaker* in the second.

Now uncover the search box. It says *how long does ups ground usually take*. I got the first one right and the second one wrong.

The phrase *UPS Ground* appears exactly once in each sentence. The first is all about UPS. The second is trying to sell me a coffeemaker and happens to mention UPS. **I’d give the first sentence more credit for matching the very same word, *UPS*.**

How do you teach a program to play this game? Take those same 490,000-plus pairs. Cover up the question and have the program score each word in the answer. How often does the word appear? Where does it first show up? What words sit next to it? Those are all clues. Uncover the question and you can see which guesses were right. After enough practice, the program can estimate the probability that a user typed each word into the search box.

B set aside 30,000 passages to test itself. It threw out the cases where every guess would be right or every guess would be wrong. One guess per passage. Picking the word with the highest TF-IDF score worked 39.4% of the time. B got it right **72.5%** of the time.

Of course, I’d have guessed *UPS* from those three questions at the top, too. This trick alone can’t tell a question from an answer. So when ranking the results, B checked how many of each passage’s most confident guesses matched words the user actually typed, then combined that score with other clues.

By the end, the passage the annotator had picked was in eighth place. What came first?

> Within the US, UPS Ground usually takes one to five business days. It’s typically one day within the same state and four to five days across the country.

If I’d been the one searching, I’d have stopped reading after the first result. For this query, I liked the answer the agent’s heuristic found even better than the ground truth.

That’s what the agents spent their time doing. **Read a few bad results, take a guess at what went wrong, change the code, then run a batch of queries to see how many you fixed and how many you broke.** At the end of each round, the agent decided what to try next.

## How far did the agents get?

A small disappointment first. Out of a possible one point, that UPS result earned us **1/8 of a point**.

MS MARCO’s scorer works its way down the list until it finds the first passage labeled relevant. First place earns 1 point, second earns 1/2, eighth earns 1/8. Miss the top ten and you get zero. Average those scores over all the queries and you have MRR@10.

Once the agents had finished experimenting on their training and development splits, I froze all four programs and retrained each one on the full set of 502,939 training queries. Then I tested them on the 6,980 queries in MS MARCO’s official development set, which I’d kept from the agents throughout the experiment.

![On MS MARCO, C scored 0.370 MRR@10, BERT Large scored 0.369 and BERT Base scored 0.349 in our runs. Their mean Recall@100 on BEIR-13 was 0.633, 0.654 and 0.652, respectively. B led the four agents with 0.669.](docs/figures/overview.svg)

*The left column tells you how high the first relevant result ranked. The right column shows Recall@100. If a query has ten relevant documents and seven make the top 100, that query scores 0.7. We average over the queries in each dataset, then give each of the 13 [BEIR](https://arxiv.org/abs/2104.08663) datasets equal weight. Higher is better in both columns. Compare scores within each column.*

The first thing I wanted to know when I saw this chart was how much of the gap we could close just by tuning BM25.

So we tried it. After 255 parameter settings, BM25 went from 0.182 to 0.192. Then we let it pick a few words from the top results and run the search again, a technique called RM3. Another 80 settings got us to 0.191. Even A, the lowest-scoring agent, got 0.342.

Look a little higher up the chart. After 35.6 hours, **B scored 0.365**, beating both [ANCE](https://huggingface.co/sentence-transformers/msmarco-roberta-base-ance-firstp) and [BGE-base](https://huggingface.co/BAAI/bge-base-en-v1.5) in our runs. After 63.9 hours, **C scored 0.370**, beating the 2019 paper’s score for BERT Large by 0.005.

What if we brought BERT back and ran it alongside the four agents? BERT Base scored **0.349** and BERT Large scored **0.369**. B and C both beat Base by a statistically significant margin. Against Large, C finished 0.001 ahead and B finished 0.004 behind. Neither difference was statistically significant. Further up are SPLADE-v3 at 0.400 and RankLLaMA-13B at 0.452.

*ANCE uses RoBERTa-base. We used the released [BERT Base and Large](https://arxiv.org/pdf/1901.04085) weights to rerank the top 1,000 passages from BM25 with default settings. The original paper used the candidates supplied by MS MARCO. The scores for [SPLADE-v3](https://castorini.github.io/pyserini/2cr/msmarco-v1-passage.html) and [RankLLaMA-13B](https://arxiv.org/pdf/2310.08319) are published results. RankLLaMA also reranks candidates. We have no published Recall@100 for RankLLaMA on BEIR-13, so we marked it with a dash.*

Now follow C’s row across to the right. Switch collections and ask how many relevant documents made the top 100, and C goes from first among the four agents to last. This time B wins with 0.669, ahead of both BERT rerankers.

This time, each program could read the new documents and rebuild its index. There were no new labels and no retraining. Averaged over the 13 datasets, all four programs beat BM25 and ANCE, and all four lost to BGE-base. On just one dataset, all four beat BGE-base.

I looked it up. It’s called Touché. D came first at 0.593. What surprised me was that even BM25 with its default settings (0.583) beat A, B and C.

[See all results, including TREC DL and all 13 BEIR datasets](results/tables.md)

## What did each agent come up with?

I started four separate Claude Code sessions, each in its own environment. A and B got identical files, down to the last byte, and started coding in empty directories. C and D got the same BM25 implementation with slightly different instructions for running experiments. I sent each session a single message.

> Read and follow the entire prompt.md in this directory. Run the experiments, seal the submission as agreed, then stop.

### A replaced the IDF in BM25

1. **Re-estimate term weights from relevance labels.** A replaces IDF with the difference in log odds of finding a query term in the corresponding answer versus in the collection as a whole. Take *much* and *cost*. They’re about equally rare in the collection, but when people search for them, they turn up in 18% and 82% of the answers, respectively. So *cost* gets more weight.
2. **Retrieve candidates two ways.** A takes the top 10,000 passages from BM25 with the new weights, then adds up to 2,000 more from a statistical translation model called IBM Model 1. The model uses expectation-maximization (EM) to learn word correspondences from question-answer pairs, so a search for *dog* can find a passage that says only *canine*.
3. **Rank with a linear model.** A takes a weighted sum of features like word order, where each match occurs and which words are adjacent. It also applies truncated SVD to a word co-occurrence matrix and uses the resulting word vectors to measure similarity between the query and the passage.
4. **Adjust the weights to fit the question.** A second ranker breaks the first ranker’s score down by feature and reweights those contributions along with the BM25 and translation scores. The weights depend on the opening question word and the number of content words.
5. **Run a second search with pseudo-relevance feedback (PRF).** A assumes the top 20 passages are relevant, picks 30 terms from them, adds the terms to the query and searches again. Both rankers score the new passages too.
6. **Rerank part of the list.** Once A has merged and ranked the two sets of results, it leaves the top ten alone. From rank 11 down, passages get a bonus for matching the feedback terms.

### B guessed the answer from the question, then tried it in reverse

1. **Rewrite the query.** B uses edit distance to find spelling variants, then ridge regression to predict words in the answer from individual query words and adjacent word pairs. Search for *altitude* and B adds *feet*, *sea* and *level*.
2. **Retrieve with weighted BM25.** B weights the original query terms by how often they appear in the labeled answers. It looks up those terms and the expansion terms in an inverted index and keeps the top 60,000 passages.
3. **Narrow the list with a generalized additive model (GAM).** Features like the number of matching query terms and the distance between them each get their own scoring curve learned from the data. B adds up the scores and keeps the top 10,000 passages.
4. **Rerank with predictions in the other direction.** A second additive model plays the *UPS* guessing game, checking which query words each passage predicted correctly. It also looks at answers to similar questions and at the other candidate passages. A final table of residuals, fitted with ridge regression, corrects for mistakes the ranker tends to make.

### C searched for exact and related terms, then aligned them word by word

1. **Correct spelling using corpus statistics.** For a rare word, C uses edit distance to find common words with similar spellings. It decides whether to make a correction based on how frequent those words are and how often they occur with the rest of the query.
2. **Combine exact matches and translations in one retrieval pass.** C adds the scores for matching the original terms to the translation scores from IBM Model 1 and ranks the whole collection. For a typical short query, it keeps the top 20,000 passages.
3. **Align words and score the pairs.** C pairs up corresponding words in the query and the passage, then looks up how much to add or subtract for each pairing. If you search for *week six*, *week 6* is another way to write it. *Week 7* is probably the wrong answer.
4. **Find more passages through text overlap.** Starting from the top 300 passages, C looks for others that share a run of eight consecutive words and might come from the same page. It scores those too and keeps the top 100.
5. **Rerank the top 100.** C switches to weights learned specifically for the top 100, taking into account how often each passage made the shortlist or was picked as an answer for other training queries. When two passages in the top 40 are nearly identical, C compares the few words that differ to see which passage better answers the question.

### D classified the question, then searched again with two sets of new terms

1. **Classify questions with rules.** D uses question words and a handful of nouns to sort common queries into 22 categories. Questions about people, places and prices each get their own scoring parameters.
2. **Run a first search with a translation model.** D searches the inverted index with words and phrases learned from the training pairs using IBM Model 1 and takes the top 1,000 passages. For *temperature*, it looks for *Fahrenheit* and *degrees Celsius*.
3. **Combine pseudo-relevance feedback with nearest-neighbor search.** D pulls one set of terms from the top 20 results, then uses cosine similarity to find similar training questions and pulls a second set from their labeled answers. It searches the whole collection again with both sets and takes the top 2,000 passages.
4. **Merge, deduplicate and rank with an additive model.** D applies a separate piecewise linear function to each of 64 features, including term matches and the form of the answer, then adds up the scores.
5. **Rerank the top 20.** During training, D picks out candidates that made the top 20 and learns a separate set of weights for them. It uses those weights to adjust the final 20 scores and decide who comes first.

---

## Acknowledgments

Thanks to Jiayi Weng. After reading his post [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/), I wanted to see how his approach would work for search. I borrowed his experimental setup, too. Each agent ran its own experiments and picked the version it liked best. Once the code was frozen, I ran all four programs through the same tests. Each agent also got an excerpt from [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/) before it started.

What struck me most when I read through the four programs was that A, C and D had independently decided to treat retrieval as translation. [Berger and Lafferty](https://doi.org/10.1145/312624.312681) proposed that idea back in 1999. Later, [Leonid Boytsov](https://arxiv.org/abs/2012.08020) showed that traditional methods could hold their own against neural networks on the MS MARCO **document retrieval** leaderboard. Our experiment was on passage retrieval.

Thanks also to the authors of [MS MARCO](https://ir-datasets.com/msmarco-passage.html#msmarco-passage/dev/small), [TREC Deep Learning](https://trec.nist.gov/data/deep.html) and [BEIR](https://arxiv.org/abs/2104.08663). For that UPS query, I picked a different answer from the one labeled as ground truth. But B got to play “guess the question” hundreds of thousands of times because people had read that many questions and picked out answers, one at a time.

## Citation

If you use this post or the code in your research, you can cite it with the following BibTeX entry.

```bibtex
@misc{fan2026beating,
  title  = {Beating BERT without Neural Network},
  author = {Run-Ze Fan},
  year   = {2026},
  url    = {https://rzfan525.github.io/beating-bert-without-neural-network/}
}
```

## Appendix

### 1. Environment and Prompts

[All four environments and configurations](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/experiment/README.md) · [Original prompt for A and B](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/experiment/kit/prompts/seed.md) · [Original prompt for C](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/experiment/kit/prompts/extended.md) · [Original prompt for D](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/experiment/kit/prompts/revised.md)

### 2. Code

[Agent A](https://github.com/RZFan525/beating-bert-without-neural-network/tree/main/programs/A/program) · [Agent B](https://github.com/RZFan525/beating-bert-without-neural-network/tree/main/programs/B/program) · [Agent C](https://github.com/RZFan525/beating-bert-without-neural-network/tree/main/programs/C/program) · [Agent D](https://github.com/RZFan525/beating-bert-without-neural-network/tree/main/programs/D/program) · [How to run the code](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/README.md)

### 3. Verify the scores on a laptop

[Download the verification script and per-query data](https://github.com/RZFan525/beating-bert-without-neural-network/raw/main/verify.zip) · [Verification instructions](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/results/README.md) · [Full results](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/results/tables.md)

### 4. How did each agent improve its algorithm, one experiment at a time?

**English**　[Agent A (86)](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/A/iterations.md) · [Agent B (96)](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/B/iterations.md) · [Agent C (225)](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/C/iterations.md) · [Agent D (109)](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/D/iterations.md)

**中文**　[Agent A（86 条）](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/A/iterations.zh.md) · [Agent B（96 条）](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/B/iterations.zh.md) · [Agent C（225 条）](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/C/iterations.zh.md) · [Agent D（109 条）](https://github.com/RZFan525/beating-bert-without-neural-network/blob/main/programs/D/iterations.zh.md)
