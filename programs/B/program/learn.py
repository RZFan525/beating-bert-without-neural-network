"""Fitting. Every table is a count, a ridge regression in closed form, or a penalised least-squares solution."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import json
import os
import shutil
import sys
import time
import numpy as np
import scipy.linalg as sl
from gam import Gam, posterior
from native import ptr
from residual import Residual

UNKNOWN = 0xffffffff
FOLDS = 10                                                             # cross-fitting of askedness counts
# Column blocks of a ranking row (see rank.hpp).
BASE, TOPIC, POOLED, REV, TERM, FORMAT, CONTEXT = 0, 47, 59, 373, 529, 883, 886
ASK, MEMORY, MUTUAL, ONE, DENSITY, VARIANT, RESID, NUMERIC, TOTAL, WIDTH = (CONTEXT + i for i in (34, 84, 94, 108, 111, 113, 121, 175, 351, 354))
QUERY = [33, 34, FORMAT, FORMAT + 1, FORMAT + 2]                        # constant within a query, so they only act through surfaces: weight, stems, length, question-likeness, corpus size
START = time.time()


def log(*a):
    print(f"[{time.time() - START:7.1f}s]", *a, file=sys.stderr, flush=True)


def inverse(A):
    """Inverse of a symmetric positive definite single-precision matrix, computed after scaling its diagonal to one."""
    d = (1 / np.sqrt(A.diagonal())).astype(np.float32)
    A *= d[:, None]; A *= d[None]
    c, bad = sl.lapack.spotrf(A.T, lower=1, overwrite_a=1, clean=0)
    assert bad == 0, "not positive definite"
    c, bad = sl.lapack.spotri(c, lower=1, overwrite_c=1)
    assert bad == 0
    P, n = c.T, len(A)
    for a in range(0, n, 2048):                                        # mirror the computed triangle
        b = min(n, a + 2048); t = np.triu(P[a:b, a:b]); P[a:b, a:b] = t + np.triu(t, 1).T; P[b:, a:b] = P[a:b, b:].T
    P = np.ascontiguousarray(P); P *= d[:, None]; P *= d[None]
    return P


def one_spec():
    """Stage one: curves for summary columns, linear terms for pooled evidence, a few surfaces."""
    r, t, e = REV, TOPIC, TERM
    curves = [i for i in range(47) if i not in (33, 34, 39)] + list(range(t, t + 12)) + list(range(r, r + 12)) + list(range(e, e + 16)) + list(range(e + 112, e + 122))
    linear = list(range(POOLED, POOLED + 314)) + list(range(r + 12, r + 156)) + list(range(e + 16, e + 112)) + list(range(e + 122, e + 354))
    pairs = [(40, t), (3, 8), (3, 11), (12, 14), (12, 3), (5, 3), (11, t), (r + 2, t), (r, 3), (r + 1, 3), (r + 1, 40), (r + 4, 13), (r + 7, 40), (r + 2, r + 8), (e, e + 1), (e + 1, e + 8), (e + 6, e + 10), (e + 12, e + 5)]
    return curves, linear, pairs


def two_spec(residual=True, extra=()):
    curves, linear, pairs = one_spec()
    a, s, k, m, z, r, t, e = CONTEXT, ASK, MEMORY, MUTUAL, ONE, REV, TOPIC, TERM
    curves = curves + list(range(a, a + 34)) + list(range(s, s + 8)) + list(range(k, k + 6)) + list(range(m, m + 14)) + [z, z + 1, z + 2] + list(range(VARIANT, VARIANT + 8)) + (list(range(RESID, NUMERIC)) if residual else [])
    pairs = pairs + ([(FORMAT + i, TOTAL + j) for i in (0, 1, 2) for j in (0, 1, 2)] if residual else [])
    linear = linear + list(range(s + 8, s + 50)) + (list(range(NUMERIC, NUMERIC + len(numeric_columns()))) if residual else [])
    pairs = pairs + [(40, a), (40, a + 9), (t, a + 9), (40, a + 8), (3, s), (s, t), (s + 1, s + 2), (s + 1, 40), (s + 4, 3), (s + 3, t), (s + 2, 3), (k + 1, k + 7), (k, k + 7), (k + 3, k + 9), (k + 3, 40), (k + 5, k + 6), (s + 4, r + 2), (s, r + 7), (k + 3, r + 2), (z + 1, m + 4), (z + 1, m + 5), (z + 2, m), (z + 1, 3), (z + 1, r + 2)]
    pairs = pairs + [(i, m + j) for i in (FORMAT, FORMAT + 1, FORMAT + 2, DENSITY, DENSITY + 1) for j in range(14)]
    # Evidence may count differently in long texts, in statements and in small collections: surfaces of query length, question-likeness and corpus size with the main columns.
    pairs = pairs + [(FORMAT + i, c) for i in (0, 1, 2) for c in (0, 3, 8, 11, 12, 13, 40, t, t + 1, r, r + 1, r + 2, e, e + 1, e + 6, s, s + 1, s + 2, s + 4, k, k + 3, a, a + 8, a + 9, z, z + 1, z + 2)]
    return curves, linear, pairs + [tuple(p) for p in extra]


def numeric_columns():
    """Columns whose effect may depend on the question: every column that gets a curve in stage two, except the residual ones."""
    return two_spec(False)[0]


def read_strings(prefix):
    o, b = np.fromfile(f"{prefix}.u64", np.uint64).astype(np.int64), open(f"{prefix}.txt", "rb").read()
    return [b[o[i]:o[i + 1]].decode("utf8", "surrogateescape") for i in range(len(o) - 1)]


def write_strings(prefix, items):
    raw = [x.encode("utf8", "surrogateescape") for x in items]
    np.cumsum([0] + [len(r) for r in raw]).astype(np.uint64).tofile(f"{prefix}.u64"); open(f"{prefix}.txt", "wb").write(b"".join(raw))


def form_similarity(m, y, mean):
    """Cosine of co-occurrence profiles for every two frequent surfaces of one stem: key (surface << 32 | surface), similarity, document counts."""
    fn, args = m.lib.st_forms, (m.h, len(y), ptr(y), ptr(mean), 40, 20000); fn.restype = C.c_int64
    n = fn(*args, None, None, None, None, m.threads); key, sim, a, b = np.zeros(n, np.uint64), np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
    fn(*args, ptr(key), ptr(sim), ptr(a), ptr(b), m.threads); return key, sim, a, b


def split_stems(m, store, core):
    """Write the saved vocabulary. Surfaces that share a Porter stem but occur in unrelated contexts (wicked, wicking) become different stems."""
    y = np.where(m.df() >= 200)[0].astype(np.int64); mean = np.zeros(len(y)); m.lib.st_moments(m.h, len(y), ptr(y), ptr(mean), None, m.threads)
    key, sim, na, nb = form_similarity(m, y, mean); fa, fb = (key >> np.uint64(32)).astype(np.int64), (key & np.uint64(0xffffffff)).astype(np.int64)
    least = lambda n: 0. if n < 50 else .08 if n < 200 else .12 if n < 1000 else .15   # low counts depress the cosine, so they need stronger evidence
    stems, s2t = read_strings(f"{store}/stem"), np.fromfile(f"{store}/s2t.u32", np.uint32).astype(np.int64); of = s2t[fa]
    doubt = np.unique(of[sim < np.array([least(n) for n in np.minimum(na, nb)])]); order = np.argsort(of, kind="stable"); at = np.searchsorted(of[order], doubt), np.searchsorted(of[order], doubt, side="right"); split = 0
    for t, i0, i1 in zip(doubt, *at):
        rows = order[i0:i1]; weight = {}; pair = {}
        for r in rows:
            weight[fa[r]], weight[fb[r]] = float(na[r]), float(nb[r]); pair[fa[r], fb[r]] = pair[fb[r], fa[r]] = float(sim[r])
        groups = [[f] for f in sorted(weight)]
        while len(groups) > 1:                                         # average linkage, best admissible merge first
            size = [sum(weight[f] for f in g) for g in groups]; best = None
            for i in range(len(groups)):
                for j in range(i):
                    c = sum(weight[p] * weight[q] * pair[p, q] for p in groups[i] for q in groups[j]) / (size[i] * size[j])
                    if c >= least(min(size[i], size[j])) and (best is None or c > best[0]):
                        best = c, i, j
            if best is None:
                break
            groups[best[2]] += groups.pop(best[1])
        groups.sort(key=lambda g: (-sum(weight[f] for f in g), min(g)))
        for n, g in enumerate(groups[1:]):
            s2t[g] = len(stems); stems.append(f"{stems[t]}~{n + 1}"); split += 1
    count = np.zeros(m.S, np.int64); m.lib.st_counts(m.h, ptr(count), m.threads); ok = np.arange(m.S) >= 16; ok &= s2t < len(stems)
    total = np.bincount(s2t[ok], count[ok], len(stems)); rank = np.array(sorted(range(len(stems)), key=lambda i: (-total[i], stems[i])), np.int64); new = np.empty(len(stems), np.int64); new[rank] = np.arange(len(stems))
    core.mkdir(); shutil.copy(f"{store}/surf.txt", core / "core_surf.txt"); shutil.copy(f"{store}/surf.u64", core / "core_surf.u64"); write_strings(core / "core_stem", [stems[i] for i in rank])
    out = np.full(m.S, UNKNOWN, np.uint32); out[ok] = new[s2t[ok]]; out.tofile(core / "core_map.u32"); log("vocabulary", m.S, "stems", len(stems), "of which split off", split)


class Learner:
    def __init__(self, native, seed=0, store=lambda tables: None):
        """`store` receives finished tables by name."""
        self.m, self.seed, self.store, self.read, self.model, self.pairs = native, seed, store, {}, {}, []

    def run(self, store):
        """Everything in order; `store` is the folder of the token store that `native` has open."""
        self.need(); self.topic(); self.corpus(); self.negatives(); self.frame(); self.format()
        self.memory((np.fromfile(store / "boff.u64", np.uint64).astype(np.int64), np.memmap(store / "bagt.u32", np.uint32, "r")))
        self.reverse(); self.asked(); self.thin(); self.stage_one()
        for name in ("ask.stem", "ask.next", "ask.prev", "ask.pair"):  # only the table without a left-out fold belongs to the model
            self.model[name] = self.model[name][-1:].copy()
        self.stage_two(); self.store(self.model)

    def put(self, name, a, save=True):
        self.m.put(name, a)
        if save:
            self.model[name] = self.m.keep[name]

    # ------------------------------------------------------------ labelled queries
    def queries(self, folder, hold=12000):
        """Questions with labelled passages. Up to `hold` of those with several passages stay out of every table. They only serve the rankers: as
        questions from outside, and as four statements (two of the labelled passages, and of each the sentence closest to the question) whose answers are the other passages."""
        text, at = [], {}
        with open(folder / "queries.jsonl", encoding="utf8") as f:
            for line in f:
                r = json.loads(line); at[r["id"]] = len(text); text.append(r["text"])
        pairs = [line.rstrip("\r\n").split("\t") for line in open(folder / "qrels.tsv", encoding="utf8")]
        pairs = [(at[q], d) for q, d, v in pairs if int(v) > 0 and q in at]
        row = self.m.rows([d for _, d in pairs]); q = np.array([p[0] for p in pairs], np.int64)
        ok = row != UNKNOWN; q, row = q[ok], row[ok]; o = np.argsort(q, kind="stable"); q, row = q[o], row[o]
        used, at = np.unique(q, return_index=True); answers = [np.array(list(dict.fromkeys(a.tolist())), np.uint32) for a in np.split(row, at[1:])]   # queries without a labelled passage in the corpus carry no information
        rng = np.random.default_rng(self.seed + 7); many = np.array([i for i, a in enumerate(answers) if len(a) > 1], np.int64); held = np.sort(rng.permutation(many)[:min(hold, len(many) // 2)])
        order = np.concatenate([np.setdiff1d(np.arange(len(used)), held), held]).astype(np.int64); answers = [answers[i] for i in order]; n = self.n = len(used) - len(held)
        qo, qt, qs = self.m.parse([text[used[i]] for i in order]); self.put("q.o", qo, save=False); self.put("q.t", qt, save=False); self.kind = np.zeros(len(held), np.int8); skip = np.full(len(held), UNKNOWN, np.uint32)
        if len(held):
            first = rng.integers(0, 1 << 20, len(held)); i = np.tile(np.arange(n, n + len(held)), 4).astype(np.int64); kind, turn = np.repeat([0, 1, 0, 1], len(held)).astype(np.uint8), np.repeat([0, 1, 1, 0], len(held)); source = np.array([answers[a][(first[a - n] + k) % len(answers[a])] for a, k in zip(i, turn)], np.uint32)
            o = np.zeros(len(i) + 1, np.int64); args = self.m.h, C.c_int64(len(i)), ptr(source), ptr(i), ptr(kind), ptr(o); self.m.lib.tr_spans(*args, None, None); t, s = np.zeros(o[-1], np.uint32), np.zeros(o[-1], np.uint32); self.m.lib.tr_spans(*args, ptr(t), ptr(s))
            qo, qt, qs = np.concatenate([qo, qo[-1] + o[1:]]), np.concatenate([qt, t]), np.concatenate([qs, s]); answers += [answers[a][answers[a] != d] for a, d in zip(i, source)]; self.kind = np.append(self.kind, (kind + 1).astype(np.int8)); skip = np.append(skip, source)
        ro = np.cumsum([0] + [len(a) for a in answers]).astype(np.int64); rel = np.concatenate(answers)
        for name, a in (("q.o", qo), ("q.t", qt), ("q.s", qs), ("q.ro", ro), ("q.rel", rel), ("q.main", np.array([n], np.int64)), ("q.skip", skip)):
            self.put(name, a, save=False)
        self.qo, self.qt, self.ro, self.rel = qo[:n + 1], qt[:qo[n]], ro[:n + 1], rel[:ro[n]]; self.pq, self.qi = np.repeat(np.arange(n, dtype=np.int64), np.diff(self.ro)), np.repeat(np.arange(n), np.diff(self.qo))
        self.read["queries"], self.read["labels"], self.read["held-out questions"], self.read["statements"] = n, len(self.rel), len(held), int((self.kind > 0).sum())
        log("labelled queries", n, "labels", len(self.rel), "held out", len(held), "statements", int((self.kind > 0).sum()))

    def _frequent(self, stems, pairs):
        known = self.qt != UNKNOWN
        x1 = np.where(np.bincount(self.qt[known], minlength=self.m.V) >= stems)[0].astype(np.int64)
        a, b = self.qt[:-1].astype(np.int64), self.qt[1:].astype(np.int64)
        ok = (self.qi[:-1] == self.qi[1:]) & known[:-1] & known[1:]
        u, c = np.unique((a << 32 | b)[ok], return_counts=True)
        return x1, u[c >= pairs]

    # ------------------------------------------------------------ necessity: does a relevant passage contain this query word?
    def need(self):
        df = self.m.df(); cn, cy = np.zeros(self.m.V, np.float32), np.zeros(self.m.V, np.float32)
        self.m.lib.tr_need(self.m.h, C.c_int64(self.n), ptr(cn), ptr(cy))
        band = np.minimum(15, 1 + (np.log10(np.maximum(df, 1)) * 2 + 1e-9).astype(int))
        self.put("need.docs", np.array([float(self.m.N)])); self.put("need.n", cn); self.put("need.y", cy)
        self.put("need.rate", (np.bincount(band, cy, 20) / np.maximum(1, np.bincount(band, cn, 20))).astype(np.float32))
        self.m.ready("lexical", "need"); self.read["necessity"] = self.n

    # ------------------------------------------------------------ query words -> expected passage words, for answers and for hard negatives
    def topic(self, lam=10.):
        x1, x2 = self._frequent(8, 20); self.put("topic.x1", x1); self.put("topic.x2", x2); self.put("topic.y", np.where(self.m.df() >= 200)[0].astype(np.int64)); self.m.ready("topic")
        n, ny = self.m.lib.tr_inputs(self.m.h, 0), len(self.model["topic.y"])
        A = np.zeros((n, n), np.float32); self.m.lib.tr_xtx(self.m.h, 0, C.c_int64(self.n), ptr(A), self.m.threads); A[np.diag_indices(n)] += lam
        self.put("topic.inv", inverse(A), save=False); del A; log("topic inverse", n)
        self.put("topic.pos", self._solve_targets(0, 0, "topic.inv", ny)); self.read["topic"] = self.n; log("topic table", ny)

    def _solve_targets(self, which, side, inv, ny):
        P = self.m.keep[inv]; G = np.zeros((len(P), ny), np.float32)
        self.m.lib.tr_targets(self.m.h, which, side, C.c_int64(self.n), ptr(G), self.m.threads)
        return P @ G

    def negatives(self, per=25, depth=100):
        o, idx = np.zeros((self.n, per), np.uint32), np.arange(self.n, dtype=np.int64)
        self.m.lib.tr_negatives(self.m.h, C.c_int64(self.n), ptr(idx), depth, per, C.c_uint64(self.seed + 1), 0, ptr(o), self.m.threads)
        self.put("q.neg", o, save=False); log("hard negatives", o.shape, "missing", int((o == UNKNOWN).sum()))
        self.put("topic.neg", self._solve_targets(0, 1, "topic.inv", len(self.model["topic.y"]))); log("topic table, negatives")

    # ------------------------------------------------------------ unlabelled corpus: expected stems, spelling relatives, word forms, word classes
    def corpus(self, lam=600.):
        m, y = self.m, self.model["topic.y"]; n, mean, M = len(y), np.zeros(len(y)), np.zeros((len(y), len(y)), np.float32); m.ready("variants"); m.lib.st_moments(m.h, n, ptr(y), ptr(mean), ptr(M), m.threads); log("corpus moments", n)
        fn, args = m.lib.st_relatives, (m.h, n, ptr(y), ptr(mean), ptr(M)); fn.restype = C.c_int64; k = fn(*args, None, None, m.threads); key, c = np.zeros(k, np.uint64), np.zeros(k, np.float32); fn(*args, ptr(key), ptr(c), m.threads); self.put("rel.k", key); self.put("rel.c", c); m.ready("variants")
        for a in range(0, n, 1024):
            M[a:a + 1024] -= (m.N * mean[a:a + 1024, None] * mean[None]).astype(np.float32)
        M[np.diag_indices(n)] += lam; P = inverse(M); del M; d = P.diagonal().copy(); W = np.empty((n, n), np.float16); c = np.empty(n, np.float32)
        for a in range(0, n, 1024):                                    # stem a from all others: -P_ab / P_aa
            w = P[a:a + 1024] / -d[a:a + 1024, None]; w[np.arange(len(w)), np.arange(a, a + len(w))] = 0; c[a:a + 1024] = mean[a:a + 1024] - w @ mean; W[a:a + 1024] = w
        self.put("auto.w", W); self.put("auto.c", c); self.put("auto.mu", mean.astype(np.float32)); self.read["passages"] = m.N; log("expected-stem regression")
        key, sim, _, _ = form_similarity(m, y, mean); self.put("form.k", key); self.put("form.s", sim); m.ready("forms"); log("word forms", len(key)); self.classes()

    def classes(self, words=100000, K=600, rounds=15):
        """Spherical k-means on the contexts of frequent surfaces (two words on either side)."""
        m = self.m; W = min(words, m.S); D = m.lib.st_context_dim(); X = np.zeros((W, D), np.float32); m.lib.st_contexts(m.h, W, ptr(X), m.threads); B = D // 4; f = X[:, B:2 * B].sum(1); total = X.sum(0)
        for i in range(4):
            s = slice(i * B, (i + 1) * B); v = np.maximum(0, np.log((X[:, s] + 1) / (f[:, None] * (total[s] / max(1., total[s].sum()))[None] + 1))).astype(np.float32); X[:, s] = v * ((1. if i in (1, 2) else .6) / np.maximum(np.linalg.norm(v, axis=1), 1e-6))[:, None]
        X /= np.maximum(np.linalg.norm(X, axis=1), 1e-6)[:, None]; ok = np.where(f >= 30)[0]; K = min(K, max(1, len(ok) // 20)); w = np.sqrt(f); w[f < 30] = 0
        c = X[ok[np.linspace(0, max(0, min(len(ok) - 1, 20000)), K).astype(int)]] if len(ok) else X[:1].copy()
        for _ in range(rounds):
            a = (X @ c.T).argmax(1); order = np.argsort(a, kind="stable"); cut = np.searchsorted(a[order], np.arange(K + 1)); Z = np.stack([w[order[i:j]] @ X[order[i:j]] if j > i else c[k] for k, (i, j) in enumerate(zip(cut, cut[1:]))]); n = np.linalg.norm(Z, axis=1); c = np.where(n[:, None] > 0, Z / np.maximum(n, 1e-9)[:, None], c).astype(np.float32)
        a[f < 30] = -1; self.put("class.id", a.astype(np.int16)); m.ready("classes"); log("word classes", K)

    # ------------------------------------------------------------ question frame -> what surrounds the match
    def frame(self, lam=20.):
        x1, x2 = self._frequent(400, 150); self.put("frame.x1", x1); self.put("frame.x2", x2); self.m.ready("frame")
        n, ny = self.m.lib.tr_inputs(self.m.h, 1), self.m.lib.tr_dim(0)
        A = np.zeros((n, n), np.float32); self.m.lib.tr_xtx(self.m.h, 1, C.c_int64(self.n), ptr(A), self.m.threads); A[np.diag_indices(n)] += lam
        self.put("frame.inv", inverse(A), save=False)
        self.put("frame.pos", self._solve_targets(1, 0, "frame.inv", ny)); self.put("frame.neg", self._solve_targets(1, 1, "frame.inv", ny)); self.read["frame"] = self.n; log("frame tables", n, ny)

    def format(self, lam=1e-3, sample=50000):
        """Does a text look like the questions behind the tables, or like a statement? Ridge regression on frame inputs."""
        idx = [np.random.default_rng(self.seed + 5).permutation(self.n)[:sample].astype(np.int64), self.n + np.where(self.kind > 0)[0].astype(np.int64)]; n = self.m.lib.tr_inputs(self.m.h, 1); w = np.zeros(n)
        if len(idx[1]):
            M = [np.zeros((n, n), np.float32) for _ in idx]; [self.m.lib.tr_res_xtx(self.m.h, 0, C.c_int64(len(i)), ptr(i), ptr(a), self.m.threads) for i, a in zip(idx, M)]
            a, b = (x.astype(np.float64) / len(i) for x, i in zip(M, idx)); c = len(self.model["frame.x1"]) + len(self.model["frame.x2"])   # c: the constant input
            A = a + b; A[np.diag_indices(n)] += lam; w = sl.solve(A, a[c] - b[c], assume_a="pos"); log(f"format score: questions {a[c] @ w:.3f}, statements {b[c] @ w:.3f}")
        self.put("format.w", w.astype(np.float32))

    # ------------------------------------------------------------ reverse regression: passage -> typed words
    def reverse(self, lam=10., opening=50, pair=150):
        m, d = self.m, self.rel; self.put("rev.y1", self.model["topic.x1"]); hc = np.zeros(m.V, np.int32); n = m.lib.tr_rev_vocab(m.h, C.c_int64(len(d)), ptr(d), ptr(hc), None); keys = np.zeros(n, np.uint64)
        m.lib.tr_rev_vocab(m.h, C.c_int64(len(d)), ptr(d), ptr(hc), ptr(keys)); u, c = np.unique(keys, return_counts=True); del keys
        self.put("rev.open", np.where(hc >= opening)[0].astype(np.int64)); self.put("rev.pair", u[c >= pair]); m.ready("rev")
        nx, ny = m.lib.tr_rev_dim(m.h), len(self.model["topic.x1"]) + len(self.model["topic.x2"]); yo = np.zeros(self.n + 1, np.int64); m.lib.tr_typed.restype = C.c_int64; yc = np.zeros(m.lib.tr_typed(m.h, C.c_int64(self.n), ptr(yo), None), np.int32); m.lib.tr_typed(m.h, C.c_int64(self.n), ptr(yo), ptr(yc))
        A, B = np.zeros((nx, nx), np.float32), np.zeros((nx, ny), np.float32); m.lib.tr_rev_gram(m.h, C.c_int64(len(d)), ptr(d), ptr(self.pq), ptr(yo), ptr(yc), ny, ptr(A), ptr(B), m.threads); log("reverse moments", A.shape, B.shape)
        self.put("rev.prior", (B[-1] / len(d)).astype(np.float32)); A[np.diag_indices(nx)] += lam; P = inverse(A); del A; self.put("rev.inv", P, save=False); log("reverse inverse")
        self.put("rev.w", np.ascontiguousarray((P @ B).T)); self.read["reverse"] = len(d); log("reverse table")

    # ------------------------------------------------------------ askedness: which stem of a passage do people type?
    def asked(self, rows=100000):
        m, K, V = self.m, FOLDS, self.m.V; hb, cl = m.lib.tr_dim(4), m.lib.tr_dim(5); z = lambda n: np.zeros((K, n), np.float32); a = [z(V), z(V), z(cl), z(cl), z(cl), z(cl), z(hb), z(hb)]
        m.lib.tr_ask_count(m.h, C.c_int64(len(self.rel)), ptr(self.rel), ptr(self.pq), K, *[ptr(x) for x in a], m.threads); band = np.minimum(15, 1 + (np.log10(np.maximum(m.df(), 1)) * 2 + 1e-9).astype(int)); logit = lambda x: np.log(x / (1 - x))
        for i, k, name in ((0, 10., "stem"), (2, 50., "next"), (4, 50., "prev"), (6, 4., "pair")):
            p, y = a[i], a[i + 1]; tp, ty = p.sum(0), y.sum(0); o = np.zeros((K + 1, p.shape[1]), np.float32)
            for f in range(K + 1):                                     # table f excludes fold f; the last one uses everything
                n, s = (tp, ty) if f == K else (tp - p[f], ty - y[f]); by_band = np.bincount(band, s, 20) / np.maximum(1, np.bincount(band, n, 20)) if i == 0 else None
                r = by_band[band] if i == 0 else s.sum() / n.sum(); o[f] = logit(np.clip((s + k * r) / (n + k), 1e-4, .98))
            self.put("ask." + name, o)
            if i == 0:
                self.put("ask.rate", logit(np.clip(by_band, 1e-4, .98)).astype(np.float32))
        self.put("ask.base", np.array([logit(r)], np.float32)); m.ready("ask")
        j = np.sort(np.random.default_rng(self.seed + 3).permutation(len(self.rel))[:rows]); q, d, go = np.ascontiguousarray(self.pq[j]), np.ascontiguousarray(self.rel[j]), np.zeros(len(j) + 1, np.int64)
        n = m.lib.tr_ask_rows(m.h, C.c_int64(len(j)), ptr(q), ptr(d), ptr(go), None, None, m.threads); X, y = np.zeros((n, 18), np.float32), np.zeros(n, np.float32); m.lib.tr_ask_rows(m.h, C.c_int64(len(j)), ptr(q), ptr(d), ptr(go), ptr(X), ptr(y), m.threads)
        c = np.diff(go); t = np.add.reduceat(np.append(y, 0), np.minimum(go[:-1], n)) * (c > 0); ok = (t > 0) & (t < c); keep = np.repeat(ok, c); go, X, y = np.concatenate([[0], np.cumsum(c[ok])]), X[keep].astype(np.float16), y[keep]
        g = Gam(m, X, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 16, 17], pairs=[(0, 6), (1, 6), (5, 15), (2, 14), (3, 0), (3, 1), (3, 4), (10, 3), (11, 3), (17, 0), (17, 1), (17, 3), (16, 4), (17, 8), (17, 5)], k=10, smooth=5., smooth2=10.).fit(X, go, y, tol=1e-5)
        self.put_gam("ask.gam", g); self.read["askedness counts"], self.read["askedness model"] = len(self.rel), int(ok.sum()); log(f"askedness model p={g.p} loss {g.loss:.4f}")

    def put_gam(self, name, g, question=None):
        """`question`: the same terms fitted to questions. A query mixes both coefficient sets by how much it looks like a question (Ranker::blend)."""
        self.m.put_gam(name, g.dump())
        for s in ("t", "k", "w"):
            self.model[f"{name}.{s}"] = self.m.keep[f"{name}.{s}"]
        if question is not None:
            assert np.array_equal(g.t, question.t) and np.array_equal(g.k, question.k); self.put(f"{name}.q", question.w)

    def question(self, X, go):
        """Share of the question coefficients in every query of the rows."""
        x = np.ascontiguousarray(X[go[:-1], FORMAT + 1], np.float32); r = np.empty(len(x), np.float32); self.m.lib.tr_question(C.c_int64(len(x)), ptr(x), ptr(r)); return r if r.any() else np.ones_like(r)

    # ------------------------------------------------------------ case memory: labelled queries and the stem bags of their answers
    def memory(self, bag):
        df = self.m.df(); self.put("mem.idf", np.log((self.m.N + 1) / (df + .5)).astype(np.float32)); self.put("mem.skip", (df * 12 > self.m.N).astype(np.uint8))
        self.put("mem.qo", self.qo); self.put("mem.qt", self.qt); self.put("mem.ro", self.ro); o, t = bag; L = (o[1:] - o[:-1])[self.rel]; bo = np.concatenate([[0], np.cumsum(L)]).astype(np.int64)
        self.put("mem.bo", bo); self.put("mem.bt", np.asarray(t[np.repeat(o[self.rel] - bo[:-1], L) + np.arange(bo[-1])])); self.m.ready("memory"); self.read["case memory"] = self.n

    # ------------------------------------------------------------ ranking rows
    def _rows(self, idx, cap, width, call, chunk=2000):
        """Rows of many queries without holes, on disk in the working directory. `call` fills `cap` reserved rows per query."""
        m, idx, out, meta, at = self.m, np.asarray(idx, np.int64), [], [], 0; X = np.lib.format.open_memmap(f"rows{width}.npy", "w+", np.float16, (len(idx) * cap, width)); buffer = np.empty((chunk * cap, width), np.float16)
        for a in range(0, len(idx), chunk):
            q = np.ascontiguousarray(idx[a:a + chunk]); n = len(q); cd, y, off, cnt = np.zeros(n * cap, np.uint32), np.zeros(n * cap, np.uint8), np.zeros(n * cap, np.float32), np.zeros(n, np.int32)
            call(q, buffer, cd, y, off, cnt); go = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64); m.lib.tr_pack(C.c_int64(n), cap, ptr(cnt), ptr(go), C.c_size_t(2 * width), ptr(buffer), ptr(X[at:at + max(1, go[-1])]), m.threads); at += go[-1]
            use = (np.arange(cap)[None] < cnt[:, None]).ravel(); out.append((cd[use], y[use], off[use])); meta.append((q[cnt > 0], cnt[cnt > 0]))
            if a // chunk % 25 == 0:
                log("  rows for", a + n, "queries")
        cd, y, off = (np.concatenate(v) for v in zip(*out)); return np.concatenate([q for q, _ in meta]), np.concatenate([[0], np.cumsum(np.concatenate([c for _, c in meta]))]).astype(np.int64), X[:at], cd, y.astype(bool), off

    def thin(self, questions=40000):
        """Small collections: for some queries only a random share of the corpus exists (0.1 % to all of it, uniform on a log scale)."""
        rng = np.random.default_rng(self.seed + 13); share = np.ones(self.n + len(self.kind), np.float32); some = np.concatenate([rng.permutation(self.n)[:min(questions, self.n // 10)], self.n + np.where(rng.random(len(self.kind)) < .6)[0]]).astype(np.int64)
        share[some] = 10 ** (-3 * rng.random(len(some))); self.put("q.thin", share, save=False); self.other = np.arange(len(share)) >= self.n; self.other[some] = True; self.read["queries on thinned corpora"] = len(some)   # `other`: queries that only serve the rankers

    def stage_one(self, queries=80000, small=12000, statements=12000, pairs=80, special=40):
        m, cap, rng = self.m, 320, np.random.default_rng(self.seed + 11); main = np.arange(self.n); f = lambda i, k: np.sort(rng.permutation(i)[:k]); idx = np.concatenate([f(main[~self.other[:self.n]], queries), f(main[self.other[:self.n]], small), f(self.n + np.where(self.kind > 0)[0], statements)])
        rows = self._rows(idx, cap, m.lib.tr_dim(3), lambda q, X, cd, y, off, cnt: m.lib.tr_rows1(m.h, C.c_int64(len(q)), ptr(q), 200, 60, 2000, 40, 20000, C.c_uint64(self.seed), cap, ptr(X), ptr(y), ptr(off), ptr(cnt), m.threads), 1000)
        q, go, X, _, y, off = rows; log("stage-one rows", X.shape); curves, linear, have = one_spec(); every, gw = max(1, len(q) // 8000), self.balance(q); pick = self.pick(go, int((~self.other[q]).sum()), len(q)); g = Gam(m, X, curves, linear, have, pick=pick).fit(X, go, y, off, gw, every=every, tol=1e-4); log(f"stage one p={g.p} loss {g.loss:.4f} in {g.seconds:.0f}s")
        have = have + self.screen(g, rows, curves, QUERY, have, pairs, special); g = Gam(m, X, curves, linear, have, start=g, pick=pick).fit(X, go, y, off, gw, every=every, tol=1e-4); log(f"stage one p={g.p} loss {g.loss:.4f} in {g.seconds:.0f}s")
        r = self.question(X, go); h = Gam(m, X, curves, linear, have, start=g, pick=pick).fit(X, go, y, off, r, every=every, tol=1e-4); self.put_gam("one", g, h); self.read["stage one"] = len(q); log(f"stage one, question coefficients from {r.sum():.0f} queries, loss {h.loss:.4f} in {h.seconds:.0f}s"); os.remove(f"rows{X.shape[1]}.npy"); return g

    def balance(self, q, share=.36, statements=False):
        """Query weights that give the queries which only serve the rankers (or only the statements among them) a fixed share, however many ordinary questions there are. Without it a larger training set makes the ranker forget every other kind of query."""
        o = np.append(self.kind, 0)[np.where(q < self.n, len(self.kind), q.astype(np.int64) - self.n)] > 0 if statements else self.other[q]; w = np.ones(len(q), np.float32)
        if 0 < o.sum() < len(q):
            w[o], w[~o] = share / o.mean(), (1 - share) / (1 - o.mean())
        return w

    def pick(self, go, a, b, rows=130000, others=20000):
        """Rows that place the knots: mostly ordinary questions (groups up to a), some others (groups a to b)."""
        rng = np.random.default_rng(self.seed); f = lambda lo, hi, n: lo + rng.choice(hi - lo, min(n, hi - lo), replace=False) if hi > lo else np.zeros(0, np.int64)
        return np.sort(np.concatenate([f(int(go[0]), int(go[a]), rows), f(int(go[a]), int(go[b]), others)]))

    def rows_two(self, idx, depth, keep, head=30, tail=24):
        m, cap = self.m, head + tail + 10
        return self._rows(idx, cap, m.lib.tr_dim(2), lambda q, X, cd, y, off, cnt: m.lib.tr_rows2(m.h, C.c_int64(len(q)), ptr(q), depth, keep, head, tail, C.c_uint64(self.seed), cap, ptr(X), ptr(cd), ptr(y), ptr(off), ptr(cnt), m.threads))

    # ------------------------------------------------------------ residual tables: what the ranker still gets wrong, by question inputs and event
    def numeric(self, X):
        """Cut points of the columns whose effect may depend on the question."""
        c = numeric_columns(); r = np.sort(np.random.default_rng(self.seed + 23).choice(len(X), min(len(X), 200000), replace=False)); x = np.asarray(X[r], np.float32)[:, c]; cut = np.full((len(c), 7), np.inf, np.float32)
        for j in range(len(c)):
            u = np.unique(np.quantile(x[:, j], np.arange(1, 8) / 8).astype(np.float32)); cut[j, :len(u)] = u
        self.put("num.col", np.array(c, np.int32)); self.put("num.cut", cut); self.m.ready("numeric")

    def bins(self, X):
        B = np.empty((len(X), len(self.m.keep["num.col"])), np.uint8); self.m.lib.tr_bins(self.m.h, C.c_int64(len(X)), ptr(X), X.shape[1], ptr(B), self.m.threads); return B

    def columns(self, rows, X, at=0, tables=None, use=None):
        """Residual columns of rows (q, go, _, bins, cd): from the attached tables without the fold of the query, or from three given tables."""
        q, go, _, B, cd = rows[:5]; fixed = None if tables is None else (C.c_void_p * 3)(*[t.ctypes.data for t in tables])
        self.m.lib.tr_res_columns(self.m.h, fixed, C.c_int64(len(q)), ptr(q), ptr(go), ptr(cd), ptr(B), ptr(use), ptr(X), X.shape[1], at, None, None, self.m.threads); return X

    # ------------------------------------------------------------ stage two
    def screen(self, g, rows, columns, level, have, count, special=0, cap=7, lam=20.):
        """Interactions with the largest closed-form gain of an 8 x 8 table on the current residuals: `special` ones of a column of `level` with another
        column (at most two per other column), then `count` of any kind (at most `cap` per column)."""
        q, go, X, cd, y, off = rows; plain, columns = set(columns), list(columns) + list(level); w, p, _, _ = posterior(g(X), go, y, off); B = np.zeros((len(X), len(columns)), np.uint8); r = np.sort(np.random.default_rng(self.seed).choice(len(X), min(len(X), 100000), replace=False))

        def put(i):
            x = np.asarray(X[:, columns[i]], np.float32); B[:, i] = np.searchsorted(np.unique(np.quantile(x[r], np.arange(1, 8) / 8)), x, side="right")
        with ThreadPoolExecutor(self.m.threads) as pool:
            list(pool.map(put, range(len(columns))))
        G = np.zeros((len(columns), len(columns))); self.m.lib.gam_pairs(C.c_int64(len(X)), len(columns), ptr(B), ptr(w), ptr(p), C.c_float(lam), ptr(G), self.m.threads); i, j = np.triu_indices(len(columns), 1); have = {tuple(sorted(a)) for a in have}; out = []; order = np.argsort(-G[i, j], kind="stable")
        for kind, want, most in ((1, special, 2), (0, count, cap)):
            used, left = {}, want
            for e in order:
                a, b = int(columns[i[e]]), int(columns[j[e]]); q_level = (a not in plain) + (b not in plain); key = (min(a, b), max(a, b))
                if left == 0 or q_level == 2:
                    if left == 0:
                        break
                    continue
                if (kind and q_level != 1) or key in have or any(used.get(x, 0) >= most for x in (a, b) if not kind or x in plain):
                    continue
                out.append((a, b)); have.add(key); left -= 1; low = float(G[i[e], j[e]])
                for x in (a, b):
                    used[x] = used.get(x, 0) + 1
            if want > left:
                log("interactions", want - left, "with query-level columns" if kind else "", "smallest gain", round(low, 1))
        return out

    def stage_two(self, rows=None, sample=100000, depth=5000, keep=1000, pairs=(150, 100, 100), special=(40, 20, 0)):
        """Additive ranker on plain columns -> its residuals by question and event -> ranker with everything. Interactions are grown on a sample of all kinds of queries.
        Two sets of coefficients follow for the same terms: one for any text, where statements have a fixed share, and one for questions, where every query counts as much
        as it looks like a question. The residual tables start from question coefficients too."""
        m, rng = self.m, np.random.default_rng(self.seed + 17); order = rng.permutation(len(self.other)); rows = rows or self.rows_two(np.concatenate([order[self.other[order]], order[~self.other[order]]]), depth, keep); q, go, X, cd, y, off = rows; log("stage-two rows", X.shape); self.release()
        h = int(self.other[q].sum()); n = min(sample, len(q) - h); level = QUERY + [DENSITY, DENSITY + 1]; a, e = go[h], go[h + n]; some = (q[:h + n], go[:h + n + 1], X[:e], cd[:e], y[:e], off[:e]); like = self.question(X, go); pick = self.pick(go[h:], n, n)   # queries that only serve the rankers come first
        if a:
            pick = np.concatenate([np.sort(rng.choice(a, min(a, 20000), replace=False)), pick])

        def ranker(columns, start=None, tol=5e-5, weight=None, name=""):
            weight = self.balance(some[0]) if weight is None else weight; z = (X, go, y, off) if len(weight) == len(q) else (some[2], some[1], some[4], some[5]); g = Gam(m, some[2], *columns, start=start, pick=pick).fit(*z, np.ascontiguousarray(weight), every=max(1, len(weight) // 15000), tol=tol); log(f"ranker {name}p={g.p} loss {g.loss:.4f} on {len(weight)} queries, {g.seconds:.0f}s"); self.watch(g); return g

        curves, linear, have = two_spec(False); g = ranker((curves, linear, have)); extra = self.screen(g, some, curves, level, have, pairs[0], special[0]); g = ranker((curves, linear, have + extra), g); base = ranker((curves, linear, have + extra), g, weight=like[:h + n], name="for questions "); self.numeric(X[a:e]); B = self.bins(X)
        r = Residual(self, (q[h:], go[h:] - a, base(X[a:]), B[a:], cd[a:], y[a:], off[a:]), n, log=log); r.fit(); r.fit(); r.keep(); self.columns((q, go, None, B, cd), X, RESID); m.lib.tr_totals(C.c_int64(len(X)), ptr(X), X.shape[1], m.threads); self.watch(r); del r, B, base; self.release(("frame.res", "typed.res", "num.res"))
        curves, linear, have = two_spec(True)
        for k, l in zip(pairs[1:], special[1:]):
            g = ranker((curves, linear, have + extra), g); extra = extra + self.screen(g, some, curves, level, have + extra, k, l)
        last = curves, linear, have + extra; f = ranker(last, g, 2e-5, like, "for questions "); g = ranker(last, g, 2e-5, self.balance(some[0], .38, True), "for any text "); self.pairs = [[int(a), int(b)] for a, b in extra]; self.put_gam("two", g, f); self.read["stage two, any text"], self.read["stage two, questions"] = h + n, int((like > 0).sum()); return g, f

    def watch(self, step):
        """Called after every step of stage two; does nothing unless an experiment replaces it."""

    def release(self, names=None):
        """Write finished tables and forget those the remaining steps do not read."""
        self.store(self.model); self.model = {}
        for name in names or [k for k in self.m.keep if not k.startswith(("need.", "q.", "rel.", "class.", "frame.x"))]:
            self.m.drop(name)
