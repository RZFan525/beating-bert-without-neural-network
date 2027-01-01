"""Build the two Pages articles from the public Markdown and score files."""
from datetime import date
from hashlib import sha256
from html import escape
from pathlib import Path
import re
from string import Template

from markdown_it import MarkdownIt
from overview import build_overviews

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "docs"
CARD = OUT / "figures/race-card.png"
REPO = "https://github.com/RZFan525/beating-bert-without-neural-network"
URL = "https://rzfan525.github.io/beating-bert-without-neural-network/"
HEADLINE = "Beating BERT"
CONTINUATION = "without Neural Network"
TITLE = f"{HEADLINE} {CONTINUATION}"
PUBLISHED = date(2027, 1, 1)
MD = MarkdownIt("commonmark", {"html": False}).enable("table")
LAYOUT = Template((HERE / "layout.html").read_text(encoding="utf8"))
SECTIONS = ("search", "results", "methods", "acknowledgments", "citation", "appendix")
SUBSECTIONS = ("agent-a", "agent-b", "agent-c", "agent-d", "environment", "code", "verify", "history")


def results(suffix, label):
    """Reuse the published tables, with keyboard-accessible scrolling on small screens."""
    source = (ROOT / f"results/tables{suffix}.md").read_text(encoding="utf8")
    markup = MD.render(source.split("\n", 1)[1])
    for path in ("scores.csv", "published.csv", "per-query/", "paired.csv"):
        folder = "tree" if path.endswith("/") else "raw"
        markup = markup.replace(f'href="{path}"', f'href="{REPO}/{folder}/main/results/{path}"')
    markup = re.sub(r'<h2>(.+?)</h2>\s*<table>', lambda m:
                    f'<h3>{m[1]}</h3><div class="table-view" role="region" aria-label="{m[1]}" tabindex="0"><table>', markup)
    markup = markup.replace("</table>", "</table></div>")
    markup = re.sub(r'(MS MARCO|DL19|DL20|BEIR-13) (MRR@10|nDCG@10|R@1000?)<', r'\1<br>\2<', markup)
    assert markup.count("<table>") == 3
    return f'<details id="scores"><summary>{label}</summary>{markup}</details>'


def render(zh, output, revision):
    def t(en, cn):
        return cn if zh else en

    suffix, base, lang = (".zh", "../", "zh-CN") if zh else ("", "./", "en")
    assets = base + ("docs/" if output == ROOT else "")
    post = (ROOT / f"post{suffix}.md").read_text(encoding="utf8")
    assert post.startswith("# " + TITLE + "\n") and f"url    = {{{URL}}}" in post
    body = MD.render(post).split("\n", 2)[2]  # Title and language navigation are in the header.
    assert body.startswith("<p>") and body.count("<h2>") == len(SECTIONS)
    assert body.count("<h3>") == len(SUBSECTIONS)
    for level, ids in [(2, SECTIONS), (3, SUBSECTIONS)]:
        for key in ids:
            body = body.replace(f"<h{level}>", f'<h{level} id="{key}">', 1)
    # Build the navigation from the author's actual level-two and level-three headings.
    nav = []
    for level, key, heading in re.findall(r'<h([23]) id="([^"]+)">(.+?)</h[23]>', body):
        nav.append(f'<li class="level-{level}"><a href="#{key}">{heading}</a></li>')
        permalink = f'<a class="permalink" href="#{key}" aria-label="{t("Link to section", "本节链接")}">#</a>'
        body = body.replace(f'id="{key}">{heading}</h{level}>',
                            f'id="{key}">{heading}{permalink}</h{level}>', 1)
    body = re.sub(r'<p><em>(.+?)</em></p>', r'<p class="caption">\1</p>', body)
    sketch_alt = escape(t("A program races BERT to the finish line.", "检索程序和 BERT 一起冲向终点。"))
    sketch = (f'<img class="sketch" src="{assets}figures/race.svg" width="680" height="278" '
              f'alt="{sketch_alt}">')
    body = body.replace('<pre><code class="language-bibtex">',
                        '<div class="citation-box"><div class="code-bar">BibTeX'
                        f'<button type="button" id="copy" data-copied="{t("Copied", "已复制")}" hidden>'
                        f'{t("Copy", "复制")}</button></div><pre><code class="language-bibtex">')
    body = body.replace('</code></pre>', '</code></pre></div>')
    assert body.count('class="citation-box"') == 1
    for size in ("", "-small"):
        assert (OUT / f"figures/overview{size}{suffix}.svg").exists()
    body, count = re.subn(r'<p><img src="docs/figures/overview(?:\.zh)?\.svg" alt="([^"]+)" /></p>',
                          lambda m: f'<picture><source media="(max-width: 545px)" '
                          f'srcset="{assets}figures/overview-small{suffix}.svg?v={revision}" width="392" height="666">'
                          f'<img src="{assets}figures/overview{suffix}.svg?v={revision}" width="652" height="666" '
                          f'alt="{m[1]}"></picture>', body)
    assert count == 1
    body, count = re.subn(r'<p><a href="results/tables(?:\.zh)?\.md">([^<]+)</a></p>',
                          lambda m: results(suffix, m[1]), body)
    assert count == 1
    description = t("Four coding agents built search engines for 8.84 million passages without neural networks. "
                    "The best scored 0.370 MRR@10 on MS MARCO. Here’s how they did it.",
                    "四个独立的 agent 不用神经网络，从 884 万段文字里找答案。MS MARCO 上最高 MRR@10 达到 0.370。它们是怎么做到的？")
    before_appendix = re.sub(r'\]\([^)]+\)', ']', post.split(t("## Appendix", "## 附录"))[0])
    minutes = round(len(re.findall(r'[\u4e00-\u9fff]', before_appendix)) / 320 if zh
                    else len(before_appendix.split()) / 220)
    page = LAYOUT.substitute(
        lang=lang, repo=REPO, canonical=URL + ("zh/" if zh else ""), home=URL,
        card_image=URL + CARD.relative_to(OUT).as_posix(), card_alt=sketch_alt,
        assets=assets, revision=revision, title=escape(TITLE), description=escape(description),
        headline=escape(HEADLINE), continuation=escape(CONTINUATION),
        skip=t("Skip to article", "跳到正文"), owner="Run-Ze Fan", active=t("en", "zh"),
        alternate=t("./zh/", "../"), other_lang=t("zh-CN", "en"), language=t("中文", "EN"),
        current=t("EN", "中文"), lang_name=t("Language", "语言"), sketch=sketch,
        published=PUBLISHED.isoformat(), year=PUBLISHED.year,
        date=t(f"{PUBLISHED:%b} {PUBLISHED.day}, {PUBLISHED.year}",
               f"{PUBLISHED.year} 年 {PUBLISHED.month} 月 {PUBLISHED.day} 日"),
        theme=t("Toggle light and dark modes", "切换明暗模式"), contents=t("Contents", "文章目录"),
        nav="\n".join(nav),
        read=t(f"{minutes} min read", f"约 {minutes} 分钟"), cite=t("Cite this post", "引用本文"),
        tools=t("Blog navigation", "博客导航"), repository=t("Code and experiments on GitHub", "GitHub 代码与实验"),
        author=t("Personal homepage", "个人主页"), close=t("Close", "关闭"),
        zoom=t("Enlarge illustration", "放大插图"), body=body, top=t("Back to top", "回到顶部"),
        source_href=REPO + f"/blob/main/post{suffix}.md",
        license=REPO + "/blob/main/LICENSE-CC-BY-4.0")
    # Keep the relative language switch and section links in the current tab.
    page = re.sub(r'<a\b[^>]*?\bhref="https?://[^"]+"',
                  r'\g<0> target="_blank" rel="noopener noreferrer"', page)
    dest = (output / "zh" if zh else output) / "index.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(page, encoding="utf8")
    print(dest.relative_to(ROOT), len(page.encode("utf8")), "bytes")


if __name__ == "__main__":
    build_overviews()
    # Give both language links the same cache key whenever either page changes.
    inputs = [Path(__file__), HERE / "layout.html", CARD, ROOT / "post.md", ROOT / "post.zh.md",
              ROOT / "results/tables.md", ROOT / "results/tables.zh.md",
              OUT / "assets/blog.css", OUT / "assets/blog.js", OUT / "assets/mark.svg",
              *sorted((OUT / "figures").glob("overview*.svg"))]
    version = sha256(b"".join(path.read_bytes() for path in inputs)).hexdigest()[:10]
    # The gh-pages branch serves docs/. Keep a complete copy at the main branch root.
    for directory in (ROOT, OUT):
        for chinese in (False, True):
            render(chinese, directory, version)
