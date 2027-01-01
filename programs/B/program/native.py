"""Compile and call the C++ part. Arrays handed over with `put` stay owned (and referenced) here."""
import ctypes as C
import os
from pathlib import Path
import subprocess
import numpy as np

HERE = Path(__file__).resolve().parent
THREADS = int(os.environ.get("RETRIEVER_THREADS", "16"))
FLAGS = "-O3 -march=x86-64-v3 -ffast-math -std=c++20 -fPIC -pthread -w".split()


def compile_library(folder):
    """Objects and the shared library go to `folder`; the source directory is never written."""
    folder, sources = Path(folder), sorted(HERE.glob("*.cpp"))
    jobs = [subprocess.Popen(["g++", *FLAGS, "-c", str(s), "-o", str(folder / (s.stem + ".o"))]) for s in sources]
    if any([j.wait() for j in jobs]):
        raise RuntimeError("compilation failed")
    objects = [str(folder / (s.stem + ".o")) for s in sources]
    subprocess.run(["g++", "-shared", "-pthread", *objects, "-o", str(folder / "native.so")], check=True)
    for o in objects:
        os.remove(o)
    return folder / "native.so"


def ptr(a):
    return None if a is None else a.ctypes.data_as(C.c_void_p)


class Native:
    def __init__(self, library, store=None, threads=THREADS):
        self.lib, self.threads, self.h, self.keep = C.CDLL(str(library)), threads, None, {}
        self.buffer = C.create_string_buffer(1 << 20)
        for name in ("rk_open", ):
            getattr(self.lib, name).restype = C.c_void_p
        for name in ("rk_parse", "tr_xtx", "tr_ask_rows", "tr_rev_vocab", "gam_dense"):
            if hasattr(self.lib, name):
                getattr(self.lib, name).restype = C.c_int64
        if hasattr(self.lib, "gam_eval"):
            self.lib.gam_eval.restype = C.c_double
        if store is not None:
            self.h = C.c_void_p(self.lib.rk_open(str(store).encode(), threads))
            info = np.zeros(5)
            self.lib.rk_info(self.h, ptr(info))
            self.N, self.V, self.S, self.avg, self.postings = int(info[0]), int(info[1]), int(info[2]), info[3], int(info[4])

    def close(self):
        self.lib.rk_close(self.h); self.h, self.keep = None, {}

    def put(self, name, a):
        a = np.ascontiguousarray(a)
        self.keep[name] = a
        rows, cols = (a.shape[0], a.shape[1]) if a.ndim == 2 else (a.size, 1)
        self.lib.rk_set(self.h, name.encode(), ptr(a), C.c_int64(rows), C.c_int64(cols))

    def drop(self, name):
        if self.keep.pop(name, None) is not None:
            self.lib.rk_set(self.h, name.encode(), None, C.c_int64(0), C.c_int64(0))

    def ready(self, *parts):
        for p in parts:
            if not self.lib.rk_ready(self.h, p.encode()):
                raise ValueError(p)

    def df(self):
        o = np.zeros(self.V, np.int64)
        self.lib.rk_df(self.h, ptr(o))
        return o

    def parse(self, texts):
        """Token offsets, stem ids and surface ids; unknown words get 2**32-1."""
        raw = [t.encode("utf8", "replace") for t in texts]
        to = np.cumsum([0] + [len(r) for r in raw]).astype(np.int64)
        blob, o = b"".join(raw), np.zeros(len(raw) + 1, np.int64)
        n = self.lib.rk_parse(self.h, C.c_int64(len(raw)), ptr(to), blob, ptr(o), None, None, self.threads)
        t, s = np.zeros(n, np.uint32), np.zeros(n, np.uint32)
        self.lib.rk_parse(self.h, C.c_int64(len(raw)), ptr(to), blob, ptr(o), ptr(t), ptr(s), self.threads)
        return o, t, s

    def rows(self, ids):
        raw = [i.encode() for i in ids]
        o, out = np.cumsum([0] + [len(r) for r in raw]).astype(np.int64), np.zeros(len(raw), np.uint32)
        self.lib.rk_rows(self.h, C.c_int64(len(raw)), ptr(o), b"".join(raw), ptr(out))
        return out

    def ids(self, rows):
        """Document ids of row numbers."""
        out = []
        for d in rows:
            n = self.lib.rk_id(self.h, C.c_uint32(int(d)), self.buffer, len(self.buffer))
            out.append(self.buffer[:n].decode("utf8", "surrogateescape"))
        return out

    def put_gam(self, name, g):
        self.put(name + ".t", np.asarray(g["t"], np.int32))
        self.put(name + ".k", np.asarray(g["k"], np.float32))
        self.put(name + ".w", np.asarray(g["w"], np.float64))
        self.ready(name)

    def batch(self, q, depth, keep, columns=0):
        """Outside queries, one thread each: candidates in stage-one order, stage-one and final scores."""
        o, t, s = q
        n = len(o) - 1
        top, z1, z2 = np.zeros((n, keep), np.uint32), np.zeros((n, keep), np.float32), np.zeros((n, keep), np.float32)
        x = np.zeros((n * keep, columns), np.float16) if columns else None
        self.lib.rk_batch(self.h, C.c_int64(n), ptr(o), ptr(t), ptr(s), depth, keep, ptr(top), ptr(z1), ptr(z2), ptr(x), self.threads)
        return top, z1, z2, x
