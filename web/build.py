"""Build the two Pages articles from the public Markdown and score files."""
import csv
from html import escape
from pathlib import Path
import re
from string import Template

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "docs"
REPO = "https://github.com/RZFan525/beating-bert-without-neural-network"
URL = "https://rzfan525.github.io/beating-bert-without-neural-network/"
TITLE = "Beating BERT without Neural Network"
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


def chart(zh):
    """The short comparison and the full tables use the same underlying scores."""
    scores = {}
    for file in ("scores.csv", "published.csv"):
        with (ROOT / "results" / file).open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                if row.get("test", row.get("dataset")) == "msmarco" and row["mrr10"]:
                    scores[row["system"]] = float(row["mrr10"])
    labels = [("C", "Agent C"), ("BERT Large", "BERT Large (2019)"),
              ("BM25", "BM25 默认" if zh else "BM25 default")]
    bars = []
    for key, name in labels:
        v = scores[key]
        bars.append(f'<li><span>{name}</span><b>{v:.3f}</b>'
                    f'<div aria-hidden="true"><i style="width:{v/.4:.3%}"></i></div></li>')
    return "".join(bars)


def render(zh):
    def t(en, cn):
        return cn if zh else en

    suffix, base, lang = (".zh", "../", "zh-CN") if zh else ("", "./", "en")
    post = (ROOT / f"post{suffix}.md").read_text(encoding="utf8")
    assert post.startswith("# " + TITLE + "\n") and f"url    = {{{URL}}}" in post
    body = MD.render(post).split("\n", 2)[2]  # Title and language navigation are in the header.
    assert body.startswith("<p>") and body.count("<h2>") == len(SECTIONS)
    assert body.count("<h3>") == len(SUBSECTIONS)
    for level, ids in [(2, SECTIONS), (3, SUBSECTIONS)]:
        for key in ids:
            body = body.replace(f"<h{level}>", f'<h{level} id="{key}">', 1)
    body = body.replace("<hr />", "")
    body = re.sub(r'<p><em>(.+?)</em></p>', r'<p class="caption">\1</p>', body)
    body = re.sub(r'<blockquote>\s*<p>(how long does ups ground usually take)</p>\s*</blockquote>',
                  rf'<blockquote class="query"><img src="{base}assets/search.svg" width="21" height="21" alt=""><p>\1</p></blockquote>', body)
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
                          f'srcset="{base}figures/overview-small{suffix}.svg" width="392" height="666">'
                          f'<img src="{base}figures/overview{suffix}.svg" width="652" height="666" '
                          f'alt="{m[1]}"></picture>', body)
    assert count == 1
    body, count = re.subn(r'<p><a href="results/tables(?:\.zh)?\.md">([^<]+)</a></p>',
                          lambda m: results(suffix, m[1]), body)
    assert count == 1
    # A direct link in the appendix still points at the full source tables on GitHub.
    labels = t(["Search by example", "Results", "The four approaches", "Acknowledgments", "Citation", "Appendix"],
               ["从一次搜索说起", "实验成绩", "四个 agent 的做法", "致谢", "引用", "附录"])
    nav = []
    for key, label in zip(SECTIONS, labels):
        nav.append(f'<a href="#{key}">{label}</a>')
        if key == "methods":
            nav.append('<div class="agents">' + "".join(
                f'<a href="#agent-{c.lower()}" aria-label="Agent {c}">{c}</a>' for c in "ABCD") + '</div>')
    description = t("Four coding agents built search engines for 8.84 million passages without neural networks. "
                    "The best scored 0.370 MRR@10 on MS MARCO. Here’s how they did it.",
                    "四个独立的 agent 不用神经网络，从 884 万段文字里找答案。MS MARCO 上最高 MRR@10 达到 0.370。它们是怎么做到的？")
    before_appendix = re.sub(r'\]\([^)]+\)', ']', post.split(t("## Appendix", "## 附录"))[0])
    minutes = round(len(re.findall(r'[\u4e00-\u9fff]', before_appendix)) / 320 if zh
                    else len(before_appendix.split()) / 220)
    page = LAYOUT.substitute(
        lang=lang, repo=REPO, canonical=URL + ("zh/" if zh else ""), home=URL, base=base,
        title=escape(TITLE), description=escape(description), skip=t("Skip to article", "跳到正文"),
        owner="Run-Ze Fan", lang_label=t("Language", "语言"), active=t("en", "zh"),
        en_link='../' if zh else './', zh_link='./' if zh else './zh/',
        here_en='' if zh else 'aria-current="page"', here_zh='aria-current="page"' if zh else '',
        theme=t("Toggle dark mode", "切换深色模式"), menu=t("Contents", "目录"), nav="".join(nav),
        read=t(f"{minutes} min read", f"阅读约 {minutes} 分钟"), cite=t("Cite", "引用"),
        discipline=t("Information Retrieval", "信息检索"), bars=chart(zh),
        chart_label=t("See the full comparison", "查看完整对比"), body=body,
        top=t("Back to top", "回到顶部"), source=t("View Markdown", "查看 Markdown"),
        source_href=REPO + f"/blob/main/post{suffix}.md",
        license=REPO + "/blob/main/LICENSE-CC-BY-4.0")
    dest = (OUT / "zh" if zh else OUT) / "index.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(page, encoding="utf8")
    print(dest.relative_to(ROOT), len(page.encode("utf8")), "bytes")


if __name__ == "__main__":
    for chinese in (False, True):
        render(chinese)
