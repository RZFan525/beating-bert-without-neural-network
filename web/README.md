# Editing the bilingual post

The English and Chinese articles come from [post.md](../post.md) and [post.zh.md](../post.zh.md). Switching languages opens the other article at the top in the same tab. The outline uses the headings from each article. The figures live under [docs/figures](../docs/figures/) and both result tables come from [results](../results/).

The build runs [overview.py](overview.py) to regenerate all four versions of the results chart from [measured scores](../results/scores.csv) and [published scores](../results/published.csv). Rows are sorted by unrounded MS MARCO MRR@10. The BEIR column averages Recall@100 over 13 datasets with equal weights. A dash indicates a missing result. The BERT rows use the measured rerankers. Only SPLADE-v3 and RankLLaMA-13B use published scores.

## Build and preview

Use Python 3 in the repository root.

```sh
python3 -m pip install markdown-it-py==3.0.0
python3 web/build.py
python3 -m http.server 8000 --bind 127.0.0.1
```

Check [the homepage](http://127.0.0.1:8000/) and [the Chinese page](http://127.0.0.1:8000/zh/). The template is in [layout.html](layout.html). The stylesheet, icons and behavior live under [docs/assets](../docs/assets/).

Both articles display [race.svg](../docs/figures/race.svg). X and other link previews use [race-card.png](../docs/figures/race-card.png). If you change the drawing, export it at 1360 × 556 pixels, centered on a white 1500 × 750 canvas, and save the PNG before rebuilding.

The site serves [DM Sans](https://fonts.google.com/specimen/DM+Sans) and [Newsreader](https://fonts.google.com/specimen/Newsreader) locally. Both fonts and their licenses live in [docs/assets/fonts](../docs/assets/fonts/). The repository link uses the [GitHub mark from Simple Icons](https://cdn.simpleicons.org/github).

## Publishing

Commit the Markdown, templates, root pages and the generated `docs/` output together. Push the main branch, then publish the standalone site to the `gh-pages` branch from the same commit.

```sh
git subtree push --prefix docs origin gh-pages
```

The build writes two complete entry points for each language. Both the main branch root and the standalone site have an `index.html`, a `zh/index.html` and a `.nojekyll` file. This keeps the article at the project URL even if the publishing source changes. Check [the live article](https://rzfan525.github.io/beating-bert-without-neural-network/) and [its Chinese version](https://rzfan525.github.io/beating-bert-without-neural-network/zh/) after deployment.
