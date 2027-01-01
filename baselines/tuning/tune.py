"""Choose the settings of BM25 and of BM25 + RM3 on the 10,000 internal development queries (held-out training queries; no test set).
Run inside the evaluation container:
  tune.py bm25 plain|stem|english    index the 8.8 million passages once, then a grid over k1 and b and a finer one round its best point
  tune.py rm3 [backwards]            feedback on top of the best BM25 of all three analyses; two jobs can start from both ends
Every setting becomes one line in tuning/. Rule, fixed beforehand: highest MRR@10, then Recall@1000."""
import ctypes as c
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "program"))
import retriever

PUBLIC, OUT, DEPTH = Path("/ir/datasets/public"), HERE / "tuning", 1000
THREADS = int(os.environ.get("OMP_NUM_THREADS", 1))


class Bench:
    def __init__(self, analysis):
        folder = OUT / "index" / analysis
        if not (folder / "done").exists():
            folder.mkdir(parents=True, exist_ok=True)
            retriever.compile_library(folder / "lexical.so")
            start = time.time()
            retriever.build_index(retriever.library(folder / "lexical.so"), PUBLIC / "corpus.jsonl", folder / "lexical.idx", analysis, True)
            (folder / "done").write_text(f"{time.time() - start:.0f} s\n")
            print("built in", round(time.time() - start), "s", flush=True)
        self.lib = retriever.library(folder / "lexical.so")
        self.index = self.lib.index_open(os.fsencode(folder / "lexical.idx"))
        facts = (c.c_uint64 * 4)()
        self.lib.index_facts(self.index, facts)
        print("documents, terms, postings, words:", list(facts), flush=True)
        queries = [json.loads(line) for line in (PUBLIC / "dev/queries.jsonl").open(encoding="utf8")]
        relevant = {}
        for line in (PUBLIC / "dev/qrels.tsv").open(encoding="utf8"):
            q, *_, d, grade = line.split()
            if grade.lstrip("-").isdigit() and int(grade) > 0:
                relevant.setdefault(q, []).append(d)
        wanted = {d for v in relevant.values() for d in v}
        number = {}
        for i in range(facts[0]):
            d = self.lib.index_id(self.index, i).decode()
            if d in wanted:
                number[d] = i
        self.queries = [(retriever.data(q["text"]), np.array([number[d] for d in relevant[q["id"]]], dtype=np.uint32)) for q in queries]
        self.free = SimpleQueue()
        for _ in range(THREADS):
            self.free.put((self.lib.searcher_new(self.index), np.zeros(DEPTH, np.uint32)))
        self.pool = ThreadPoolExecutor(THREADS)
        print(len(self.queries), "queries,", THREADS, "threads", flush=True)

    def run(self, k1, b, docs=0, terms=0, weight=1.0):
        norms, start = self.lib.norms_new(self.index, k1, b, 0), time.time()

        def one(item):
            text, relevant = item
            searcher, found = slot = self.free.get()
            read = c.c_uint64()
            n = self.lib.search(searcher, norms, text, DEPTH, docs, terms, weight, found.ctypes.data_as(c.POINTER(c.c_uint32)), None, c.byref(read))
            assert n >= 0
            ranks = np.concatenate([np.flatnonzero(found[:n] == d) for d in relevant]) + 1
            self.free.put(slot)
            first = ranks.min() if len(ranks) else 10**9
            return (1 / first if first <= 10 else 0, (ranks <= 100).sum() / len(relevant), len(ranks) / len(relevant), read.value)
        got = np.array(list(self.pool.map(one, self.queries, chunksize=1)))
        self.lib.norms_free(norms)
        mrr, r100, r1000, read = got.mean(0)
        return {"k1": k1, "b": b, "docs": docs, "terms": terms, "query_weight": weight, "MRR@10": round(mrr, 6), "Recall@100": round(r100, 6),
                "Recall@1000": round(r1000, 6), "postings_per_query": round(read), "seconds": round(time.time() - start, 1)}


def key(row):
    return row["MRR@10"], row["Recall@1000"]


def sweep(bench, path, settings, extra):
    done = [json.loads(x) for x in path.open()] if path.exists() else []
    seen = {(r["k1"], r["b"], r["docs"], r["terms"], r["query_weight"]) for r in done}
    with path.open("a") as f:
        for s in settings:
            s = (*s, 0, 0, 1.0)[:5] if len(s) == 2 else s
            if s not in seen:
                seen.add(s)
                row = {**extra, **bench.run(*s)}
                done.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(row, flush=True)
    return max(done, key=key)


def main():
    what = sys.argv[1]
    if what == "bm25":
        analysis = sys.argv[2]
        bench, path = Bench(analysis), OUT / f"bm25-{analysis}.jsonl"
        coarse = [(k1, b) for k1 in (.3, .5, .7, .9, 1.2, 1.6, 2.) for b in (.2, .4, .6, .8, 1.)]
        best = sweep(bench, path, coarse + [(.82, .68), (.6, .62)], {"analysis": analysis})
        near = [(round(best["k1"] + i * .05, 2), round(best["b"] + j * .05, 2)) for i in range(-3, 4) for j in range(-3, 4)]
        best = sweep(bench, path, [(k, b) for k, b in near if k > 0 and 0 <= b <= 1], {"analysis": analysis})
    else:
        base = max((json.loads(x) for p in OUT.glob("bm25-*.jsonl") for x in p.open()), key=key)
        print("BM25 chosen:", base, flush=True)
        grid = [(base["k1"], base["b"], d, t, w) for w in (.9, .8, .7, .6, .5) for d in (3, 5, 10, 20) for t in (5, 10, 20, 40)]
        bench, path = Bench(base["analysis"]), OUT / "rm3.jsonl"
        for s in grid[::-1] if sys.argv[2:] == ["backwards"] else grid:             # one at a time, so that each looks at what the other has done
            best = sweep(bench, path, [s], {"analysis": base["analysis"]})
    print("BEST", best)
    print("TUNING-DONE", *sys.argv[1:])


main()
