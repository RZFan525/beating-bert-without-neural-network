# Editing the bilingual article

Edit [post.md](../post.md) and [post.zh.md](../post.zh.md). The two pages use the same section anchors so readers can switch languages within a section. Keep the heading order aligned. The full tables come from [the results directory](../results/) and the score comparison at the top reads the measured and published CSV files there.

The renderer uses Python 3 and markdown-it-py. Run these commands at the repository root.

```sh
python3 -m pip install markdown-it-py==3.0.0
python3 web/build.py
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [the English page](http://127.0.0.1:8000/) and [the Chinese page](http://127.0.0.1:8000/zh/). The site is static. Its styles, scripts and figures live in [docs](../docs/). Edit [the template](layout.html) for shared layout changes, then rebuild both pages.

## Publishing

Commit the Markdown and updated output together on the repository's main branch. GitHub Pages can serve the contents of `docs/` directly. To update the dedicated `gh-pages` branch from the committed site, run the following command from the repository root.

```sh
git subtree push --prefix docs origin gh-pages
```

The publishing branch contains the website only. If the site is set to publish from `main /docs` instead, pushing the updated main branch is sufficient.
