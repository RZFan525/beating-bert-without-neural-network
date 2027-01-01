"""Portable CPU reference. The C++ scorer uses no labels or outside data."""
from pathlib import Path
import os
import json
import subprocess
import ctypes as c

def fit(corpus, train, out, seed):
    (out/"config.json").write_text(json.dumps({"k1":0.9,"b":0.4,"seed":seed,"used_labels":0}))

def lib(index):
    p = c.CDLL(str(index/"bm.so"))
    for method,types in {"add":[c.c_char_p,c.c_char_p],"dump_index":[c.c_char_p],
                          "restore":[c.c_char_p],"lookup":[c.c_char_p,c.c_size_t,c.c_double,
                                                       c.c_double,c.POINTER(c.c_char_p)]}.items():
        fn = getattr(p,method)
        fn.argtypes=types
        fn.restype=c.c_int
    return p

def build(corpus,model,index):
    src=Path(__file__).resolve().with_name("bm.cpp")
    subprocess.run([os.getenv("CXX","c++"),"-O3","-std=c++17","-fPIC","-shared",str(src),
                    "-o",str(index/"bm.so")],check=True)
    p=lib(index)
    with corpus.open(encoding='utf8') as f:
        for line in f:
            doc=json.loads(line)
            t=doc["title"]+" "+doc["text"]
            if p.add(doc["id"].encode(),t.replace('\0',' ').encode()):
                raise RuntimeError("Error adding document")
    if p.dump_index(os.fsencode(index/"bm.idx")):
        raise RuntimeError("Cannot write BM25 index")

def load(model,index):
    cfg=json.loads((model/"config.json").read_text())
    p=lib(index)
    if p.restore(os.fsencode(index/"bm.idx")):
        raise RuntimeError("Cannot load BM25 index")
    def search(text,k):
        a=(c.c_char_p*k)()
        n=p.lookup(text.replace('\0',' ').encode(),k,cfg["k1"],cfg["b"],a)
        if n<0:
            raise RuntimeError("BM25 scoring failed")
        return [a[j].decode() for j in range(n)]
    return search
