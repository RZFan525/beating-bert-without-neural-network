"""BM25, alone or with RM3 feedback. CPU only. settings.json was chosen on the internal development queries before any test;
fit() copies it and reads no label. lexical.cpp does the work."""
import ctypes as c
import json
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANALYSES = {"plain": 0, "stem": 1, "english": 2}


def compile_library(target):
    subprocess.run([os.getenv("CXX", "c++"), "-O3", "-std=c++17", "-mavx2", "-ffp-contract=off", "-fPIC", "-shared", str(HERE / "lexical.cpp"), "-o", str(target)], check=True)


def library(path):
    lib, p, s, z = c.CDLL(str(path)), c.c_void_p, c.c_char_p, c.c_size_t
    ids, scores, count = c.POINTER(c.c_uint32), c.POINTER(c.c_double), c.POINTER(c.c_uint64)
    for name, result, types in (("builder_new", p, [c.c_int]), ("builder_add", c.c_int, [p, s, s]), ("builder_save", c.c_int, [p, s, c.c_int]),
            ("index_open", p, [s]), ("index_close", None, [p]), ("index_facts", None, [p, count]), ("index_id", s, [p, c.c_uint32]),
            ("norms_new", p, [p, c.c_double, c.c_double, c.c_int]), ("norms_free", None, [p]), ("searcher_new", p, [p]), ("searcher_free", None, [p]),
            ("search", c.c_int, [p, p, s, z, c.c_int, c.c_int, c.c_double, ids, scores, count]), ("analyze", z, [c.c_int, s, s, z])):
        f = getattr(lib, name)
        f.restype, f.argtypes = result, types
    return lib


def data(text):
    return text.replace("\0", " ").encode("utf8", "replace")


def build_index(lib, corpus, path, analysis, forward, limit=None):
    """corpus: jsonl with id, title, text. forward: also keep every document's terms, which feedback needs."""
    b = lib.builder_new(ANALYSES[analysis])
    with open(corpus, encoding="utf8") as f:
        for i, line in enumerate(f):
            if i == limit:
                break
            d = json.loads(line)
            if lib.builder_add(b, d["id"].encode(), data(d["title"] + " " + d["text"])):
                raise RuntimeError("cannot add a document")
    if lib.builder_save(b, os.fsencode(path), int(forward)):
        raise RuntimeError("cannot write the index")


def fit(corpus, train, out, seed):
    shutil.copyfile(HERE / "settings.json", out / "settings.json")


def build(corpus, model, index):
    settings = json.loads((model / "settings.json").read_text())
    compile_library(index / "lexical.so")
    build_index(library(index / "lexical.so"), corpus, index / "lexical.idx", settings["analysis"], settings["feedback"] is not None)


def load(model, index):
    settings = json.loads((model / "settings.json").read_text())
    lib = library(index / "lexical.so")
    x = lib.index_open(os.fsencode(index / "lexical.idx"))
    if not x:
        raise RuntimeError("cannot open the index")
    norms, searcher = lib.norms_new(x, settings["k1"], settings["b"], 0), lib.searcher_new(x)
    fb = settings["feedback"] or {"docs": 0, "terms": 0, "query_weight": 1.0}

    def search(text, k):
        found = (c.c_uint32 * k)()
        n = lib.search(searcher, norms, data(text), k, fb["docs"], fb["terms"], fb["query_weight"], found, None, None)
        if n < 0:
            raise RuntimeError("search failed")
        return [lib.index_id(x, found[i]).decode() for i in range(n)]
    return search
