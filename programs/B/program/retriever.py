"""Statistical first-stage retriever: count tables and closed-form regressions over word evidence. No neural network, no gradient steps.

fit   : two token stores (the second with meaning-separated stems), tables learned from labelled queries, two additive rankers.
build : token store (long documents in passage-sized pieces), inverted index, spelling relatives and "askedness" of every stem of every passage.
search: exhaustive weighted term scoring -> additive ranker one -> additive ranker two with context, memory and list evidence;
        a document collects the evidence of its pieces.
"""
import ctypes as C
import json
from pathlib import Path
import numpy as np
from native import Native, THREADS, compile_library, ptr

DEPTH, KEEP = 60000, 10000                                             # passages scored by ranker one and by ranker two
SPLIT = 130                                                            # longer documents are indexed as overlapping pieces of passage size; fitting never splits
# Tables needed at search time; the first group is stored in half precision and widened when loaded.
WIDE = ("topic.pos", "topic.neg", "frame.pos", "frame.neg", "frame.res", "typed.res", "rev.w")
PARTS = ("lexical", "need", "topic", "variants", "forms", "classes", "frame", "rev", "ask", "memory", "one", "two", "numeric", "ask.gam")


def store_build(library, corpus, core, out, split=0):
    out.mkdir()
    if C.CDLL(str(library)).store_build(str(corpus).encode(), str(core).encode() if core else b"", str(out).encode(), split, THREADS):
        raise RuntimeError("store build failed")


def fit(corpus, train, out, seed):
    from learn import Learner, log, split_stems                        # only fitting needs scipy
    here = Path.cwd()                                                  # temporary directory of this stage
    lib = compile_library(here)
    store_build(lib, corpus, None, here / "first")
    m = Native(lib, here / "first"); split_stems(m, here / "first", out / "core"); m.close()
    store_build(lib, corpus, out / "core", here / "store")
    m = Native(lib, here / "store"); (out / "tables").mkdir()

    def write(tables):
        for name, a in tables.items():
            np.save(out / "tables" / f"{name}.npy", half(a, THREADS) if name in WIDE else a)
    learner = Learner(m, seed, write); learner.queries(train); learner.run(here / "store")
    (out / "config.json").write_text(json.dumps({"seed": seed, "depth": DEPTH, "keep": KEEP, "rows_read": learner.read, "interactions": learner.pairs}, indent=1)); log("model written")


def half(a, threads):
    from concurrent.futures import ThreadPoolExecutor
    o = np.empty(a.shape, np.float16)
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(lambda i: np.copyto(o[i:i + 64], a[i:i + 64], casting="same_kind"), range(0, len(a), 64)))
    return o


def attach(m, model, names=None):
    """Hand the saved tables to the native code."""
    for f in sorted((model / "tables").glob("*.npy")):
        if names is None or f.stem.startswith(names):
            a = np.load(f)
            if f.stem in WIDE:
                w = np.empty(a.shape, np.float32); m.lib.rk_widen(ptr(a), ptr(w), C.c_int64(a.size), m.threads); a = w
            m.put(f.stem, a)


def build(corpus, model, index):
    lib = compile_library(index)
    store_build(lib, corpus, model / "core", index / "store", SPLIT)
    m = Native(lib, index / "store"); attach(m, model, ("need.", "topic.x", "topic.y", "topic.pos", "rev.", "ask.", "rel.", "frame.x", "format.")); m.ready("lexical", "need", "topic", "frame", "variants", "rev", "ask", "ask.gam")
    m.lib.st_variants.restype = C.c_int64; n = m.lib.st_variants(m.h, None, None); o, r = np.zeros(m.V + 1, np.int64), np.zeros((n, 4), np.uint32); m.lib.st_variants(m.h, ptr(o), ptr(r)); np.save(index / "var.o.npy", o); np.save(index / "var.r.npy", r)
    eta = np.zeros(m.postings, np.uint16); m.lib.rk_ask_all(m.h, ptr(eta), THREADS); np.save(index / "ask.eta.npy", eta)
    m.lib.rk_questions.restype = C.c_double; np.save(index / "corpus.q.npy", np.array([m.lib.rk_questions(m.h, C.c_int64(200000), THREADS)]))   # share of the texts that look like questions


def load(model, index):
    m = Native(index / "native.so", index / "store"); attach(m, model)
    for name in ("var.o", "var.r", "ask.eta", "corpus.q"):
        m.put(name, np.load(index / f"{name}.npy"))
    m.ready(*PARTS); cfg = json.loads((model / "config.json").read_text()); depth, keep = cfg["depth"], cfg["keep"]

    def search(text, k):
        if k <= 0:
            return []
        raw = text.encode("utf8", "replace"); found = np.zeros(k, np.uint32)
        n = m.lib.rk_search(m.h, raw, C.c_int64(len(raw)), depth, keep, k, ptr(found), None)
        return m.ids(found[:n])

    return search
