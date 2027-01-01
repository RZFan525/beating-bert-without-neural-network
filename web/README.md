# Editing the bilingual post

The English and Chinese articles come from [post.md](../post.md) and [post.zh.md](../post.zh.md). Their shared heading anchors let a reader switch languages within a section. The outline uses the headings from each article. The figures live under [docs/figures](../docs/figures/) and both result tables come from [results](../results/).

## Build and preview

Use Python 3 in the repository root.

```sh
python3 -m pip install markdown-it-py==3.0.0
python3 web/build.py
python3 -m http.server 8000 --bind 127.0.0.1
```

Check [the homepage](http://127.0.0.1:8000/) and [the Chinese page](http://127.0.0.1:8000/zh/). The template is in [layout.html](layout.html). The stylesheet, icons and behavior live under [docs/assets](../docs/assets/).

## Publishing

The GitHub Pages source is the root of the main branch. Keep the root `.nojekyll` file, `index.html` and `zh/index.html` in the commit along with the updated sources and `docs/` output. After pushing, verify that both live URLs show the article, including the opening paragraph and outline.

The build also generates a standalone site inside `docs/`. It can be deployed independently. To refresh the copy on the dedicated branch after committing, run `git subtree push --prefix docs origin gh-pages`.
