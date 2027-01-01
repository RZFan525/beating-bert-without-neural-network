"""Build the two-column overview from the same scores used for verification."""
import csv
from html import escape
from math import isclose
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
COLORS = """
svg {background:#fff;color:#182d3b;font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,"Noto Sans SC",sans-serif;font-variant-numeric:tabular-nums}
text {font-size:18px}
.bg {color:#fff}
.muted {color:#516779}
.rule {color:#dbe3e9}
.axis {color:#8395a3}
.pos {color:#006d65}
.neg {color:#b34526}
.blue {color:#1e60ae}
.band {color:#e7f5f2}
.shade {color:#f3f6f9}
@media (prefers-color-scheme:dark) {
 svg {background:#15191d;color:#edf1f6}
 .bg {color:#15191d}
 .muted {color:#bac9d7}
 .rule {color:#384550}
 .axis {color:#879eae}
 .pos {color:#70d9c9}
 .neg {color:#ffab89}
 .blue {color:#88beff}
 .band {color:#173432}
 .shade {color:#222b34}
}
"""


class Chart:
    def __init__(self, lang, w, h, title, desc):
        self.lang = lang
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'xml:lang="{lang}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
            f'<style>{COLORS}</style>', f'<rect class="bg" width="{w}" height="{h}" fill="currentColor"/>']
        self.text(15, 30, title, size=23, bold=True)

    def text(self, x, y, label, color="", anchor="start", size=18, bold=False):
        self.parts.append(f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" class="{color}" '
                          f'fill="currentColor" font-weight="{700 if bold else 400}" '
                          f'style="font-size:{size}px">{escape(str(label))}</text>')

    def line(self, x, y, x2, y2, color="rule", width=1, dash="none"):
        self.parts.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                          f'class="{color}" stroke="currentColor" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def rect(self, x, y, w, h, color):
        self.parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
                          f'class="{color}" fill="currentColor"/>')

    def save(self, name):
        suffix = ".zh" if self.lang == "zh" else ""
        (OUT / f"{name}{suffix}.svg").write_text("\n".join(self.parts + ["</svg>", ""]), encoding="utf8")


# The two literature results stay separate from our eleven measured systems.
AGENTS = tuple("ABCD")
MEASURED = AGENTS + ("BM25", "BM25-tuned", "BM25-RM3", "ANCE", "BGE-base", "BERT-base", "BERT-large")
CITED = ("SPLADE-v3", "RankLLaMA-13B")
METHODS = MEASURED + CITED


def read_scores():
    # Only the two explicitly cited methods use published.csv. Its historical
    # BERT scores must never replace either of the two measured rerankers.
    records = {s: {} for s in METHODS}
    for filename, systems, key in (("scores.csv", MEASURED, "test"), ("published.csv", CITED, "dataset")):
        with (ROOT / "results" / filename).open(encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                system = row["system"]
                if system in systems:
                    records[system][row[key]] = row
    datasets = {t for t in records["A"] if t.startswith("beir-")}
    if len(datasets) != 13:
        raise ValueError("Expected exactly 13 BEIR datasets")
    scores = {}
    for system, tests in records.items():
        mrr = float(tests["msmarco"]["mrr10"])
        # Weight each dataset equally. An unavailable metric has no bar.
        recalls = [tests[t]["recall100"] for t in sorted(datasets)]
        if all(recalls):
            recall = fmean(map(float, recalls))
        elif not any(recalls) and system in CITED:
            recall = None
        else:
            raise ValueError(f"Incomplete BEIR scores for {system}")
        if system in MEASURED and not isclose(recall, float(tests["beir13-mean"]["recall100"]),
                                              rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"BEIR average mismatch for {system}")
        scores[system] = (mrr, recall)
    return dict(sorted(scores.items(), key=lambda pair: pair[1][0], reverse=True))


def method_label(system, lang):
    names = {"BM25": "BM25 默认" if lang == "zh" else "BM25 default",
             "BM25-tuned": "BM25 调参" if lang == "zh" else "BM25 tuned",
             "BM25-RM3": "BM25+RM3", "BERT-base": "BERT Base", "BERT-large": "BERT Large"}
    if system in AGENTS:
        return "Agent " + system
    return names.get(system, system) + (" †" if system in CITED else "")


def overview(rows, lang, compact=False):
    zh = lang == "zh"
    title = ("从 BM25 到 RankLLaMA，四个 agent 排在哪儿？" if zh else
             "From BM25 to RankLLaMA, where do the agents rank?")
    desc = ("左列是 MS MARCO MRR@10，右列是 BEIR-13 平均 Recall@100。" if zh else
            "MS MARCO MRR@10 on the left and mean Recall@100 on BEIR-13 on the right. ")
    sep, end, missing = ("，", "。", "无公开值") if zh else (", ", ". ", "unreported")
    for s, scores in rows.items():
        desc += method_label(s, lang).removesuffix(" †") + sep + sep.join(
            f"{v:.3f}" if v is not None else missing for v in scores) + end
    if compact:
        title = "四个 agent 的检索成绩" if zh else "How do the four agents rank?"
    width = 392 if compact else 652
    c = Chart(lang, width, 666, title, desc)
    xs = (164, 278) if compact else (193, 426)
    legends = (11, 149, 267) if compact else (16, 194, 399)
    labels = (["四个 agent", "实测对照", "公开成绩 †"] if zh else
              ["Agents", "Baselines", "Published †"] if compact else
              ["Four agents", "Our baselines", "Published scores †"])
    for x, label, color in zip(legends, labels, ["pos", "blue", "axis"]):
        c.rect(x, 57, 16 if compact else 23, 11, color)
        c.text(x+(22 if compact else 32), 69, label, "muted", size=16 if compact else 19)
    c.line(12, 90, width-12, 90)
    heading_y, metric_y = (123, 149) if compact else (119, 151)
    c.text(11, heading_y, "方法" if zh else "Method", bold=True, size=18 if compact else 21)
    average = "Recall@100" if compact else ("平均 Recall@100" if zh else "Mean Recall@100")
    for x, name, metric in zip(xs, ["MS MARCO", "BEIR-13"], ["MRR@10", average]):
        c.text(x, heading_y, name, size=17 if compact else 22, bold=True)
        c.text(x, metric_y, metric, "muted", size=15 if compact else 19)
    c.text(11, metric_y, "按左列排序" if zh else "By MS MARCO", "muted", size=16 if compact else 18)
    c.line(10, 164, width-10, 164)
    for i, (s, scores) in enumerate(rows.items()):
        y = 184 + i * 38
        agent = s in AGENTS
        ink = "pos" if agent else ("axis" if s in CITED else "blue")
        if agent:
            c.rect(2, y-18, width-4, 36, "band")
            c.rect(2, y-18, 4, 36, "pos")
        c.line(10, y+19, width-10, y+19)
        name = method_label(s, lang)
        size = (16 if compact else 19) if len(name) > 13 else (17 if compact else 20)
        c.text(11, y+6, name, "pos" if agent else "", size=size, bold=agent)
        # Each metric has its own zero-based scale, with room for the numeric label.
        for x, v, limit in zip(xs, scores, (0.60, 0.75)):
            if v is not None and not 0 <= v <= limit:
                raise ValueError(f"Score outside plot range for {s}")
            if v is not None:
                if compact:
                    c.rect(x, y+9, 99 * v / limit, 5, ink)
                else:
                    c.rect(x, y-6.5, 139 * v / limit, 13, ink)
            c.text(x if compact else x+210, y+(3 if compact else 7), f"{v:.3f}" if v is not None else "—",
                   "pos" if agent else ("" if v is not None else "muted"),
                   "start" if compact else "end", size=18 if compact else 21, bold=agent)
    divider = xs[1]-10
    c.line(divider, 102, divider, 659)
    c.save("overview-small" if compact else "overview")


def build_overviews():
    rows = read_scores()
    for lang in ("en", "zh"):
        overview(rows, lang)
        overview(rows, lang, compact=True)


if __name__ == "__main__":
    build_overviews()
