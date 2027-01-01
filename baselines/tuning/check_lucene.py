"""Compare the English analysis, BM25 and RM3 of program/ with Lucene (Pyserini 2.4.0). No labels are read.
Terms: the first passages of every test collection and of MS MARCO. Rankings: a slice of MS MARCO and internal development queries.
python3 check_lucene.py DATASETS WORKFOLDER"""
import ctypes as c, importlib.util, json, re, subprocess, sys, time
from itertools import islice
from pathlib import Path

import numpy as np

here, data, work = Path(__file__).resolve().parent, Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("retriever", here / "program/retriever.py")
mine = importlib.util.module_from_spec(spec); spec.loader.exec_module(mine)
work.mkdir(parents=True, exist_ok=True)
mine.compile_library(work / "lexical.so")
lib = mine.library(work / "lexical.so")
result = {}

from pyserini.analysis import Analyzer, get_lucene_analyzer
from pyserini.search.lucene import LuceneSearcher

lucene, room = Analyzer(get_lucene_analyzer()), c.create_string_buffer(1 << 24)
corpora = {"msmarco": (data / "public/corpus.jsonl", 8000), **{p.name: (p / "corpus.jsonl", 1500) for p in sorted((data / "private/corpora").glob("beir-*"))}}
for name, (path, n) in corpora.items():
    same = words = 0; examples = []
    with open(path, encoding="utf8") as f:
        for i, line in enumerate(islice(f, n)):
            d = json.loads(line); text = (d["title"] + " " + d["text"])[:4000]
            theirs = lucene.analyze(text)
            lib.analyze(2, mine.data(text), room, len(room)); ours = room.value.decode().split("\n")[:-1]
            same += ours == theirs; words += len(theirs)
            if ours != theirs and len(examples) < 3:
                k = next((j for j, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
                examples.append({"mine": ours[max(0, k - 1):k + 3], "lucene": theirs[max(0, k - 1):k + 3]})
    result["terms " + name] = {"texts": i + 1, "words": words, "identical": same, "examples": examples}
    print(name, result["terms " + name], flush=True)

# Two known differences are taken out of the way: Lucene also counts signs such as (c) and (tm) as words, so passages with them are left
# out; and it orders equal scores by the passage's id as text, so the passages are put in that order here.
N, SIGNS = 200000, re.compile("[\u00a9\u00ae\u203c\u2049\u2122\u2139\u2194-\u21aa\u231a-\u23ff\u24c2\u25aa-\u27bf\u2934\u2935\u2b05-\u2b55\u3030\u303d\u3297\u3299\U0001f000-\U0001faff]")
(work / "json").mkdir(exist_ok=True)
with (data / "public/corpus.jsonl").open(encoding="utf8") as f:
    part = sorted((d for d in map(json.loads, islice(f, N)) if not SIGNS.search(d["title"] + d["text"])), key=lambda d: d["id"])
with (work / "json/part.jsonl").open("w", encoding="utf8") as g, (work / "corpus.jsonl").open("w", encoding="utf8") as h:
    for d in part:
        h.write(json.dumps(d) + "\n"); g.write(json.dumps({"id": d["id"], "contents": d["title"] + " " + d["text"]}) + "\n")
subprocess.run([sys.executable, "-m", "pyserini.index.lucene", "--collection", "JsonCollection", "--input", str(work / "json"), "--index", str(work / "lucene"),
                "--generator", "DefaultLuceneDocumentGenerator", "--threads", "4", "--storeDocvectors", "--optimize"], check=True, stdout=subprocess.DEVNULL)
mine.build_index(lib, work / "corpus.jsonl", work / "mine.idx", "english", True)
x = lib.index_open(str(work / "mine.idx").encode()); s = lib.searcher_new(x)
with (data / "public/dev/queries.jsonl").open(encoding="utf8") as f:
    queries = [json.loads(line)["text"] for line in islice(f, 500)]
searcher = LuceneSearcher(str(work / "lucene"))
print("lucene documents", searcher.num_docs, flush=True)
for k1, b, fb in ((.9, .4, None), (.82, .68, None), (.9, .4, (10, 10, .5)), (.82, .68, (5, 20, .8)), (.6, .6, (3, 40, .7))):
    searcher.set_bm25(k1, b)
    searcher.unset_rm3()
    if fb: searcher.set_rm3(fb_terms=fb[1], fb_docs=fb[0], original_query_weight=fb[2])
    norms = lib.norms_new(x, k1, b, 1)
    docs, scores = (c.c_uint32 * 1000)(), (c.c_double * 1000)()
    exact = sets = top = 0; gaps, apart, rounded = [], 0., []
    for q in queries:
        theirs = searcher.search(q, k=1000)
        n = lib.search(s, norms, mine.data(q), 1000, *(fb or (0, 0, 1.)), docs, scores, None)
        a, u = [lib.index_id(x, docs[i]).decode() for i in range(n)], np.array(scores[:n])
        t, v = [h.docid for h in theirs], np.array([h.score for h in theirs])
        exact += a == t; top += a[:10] == t[:10]; sets += set(a) == set(t)
        gap = float(np.abs(u / v - 1).max()) if len(u) == len(v) and len(u) else 9. if len(u) != len(v) else 0.
        gaps.append(gap)
        if len(u) == len(v) and len(u): apart = max(apart, float(np.abs(u - v).max())); rounded.append(float((np.abs(v * 1e4 - np.round(v * 1e4)) < .05).mean()))
    name = f"k1={k1} b={b} rm3={fb}"
    result[name] = {"queries": len(queries), "identical rankings": exact, "same first ten in order": top, "same thousand": sets, "all scores within 0.001%": int((np.array(gaps) < 1e-5).sum()),
                    "largest score difference at any rank": apart, "share of Lucene's scores that are whole multiples of 0.0001": float(np.mean(rounded)),
                    "largest relative score difference at any rank": max(gaps), "queries further apart": [i for i, g in enumerate(gaps) if g >= 1e-5][:20]}
    print(name, result[name], flush=True)
(here / "tuning/check-lucene.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
print("LUCENE-CHECK-DONE")
