"""Tables of what the ranker still gets wrong, by question inputs and event, each solved as a ridge regression in closed form.

Three tables: word events around the matches, the same with corpus word classes and directed patterns, and quantile bins of numeric columns
(so that the effect of a column depends on the question). A second pass fits what the first one left. Tables for fold f never see the
queries of fold f in any pass; the last table uses all queries.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import os
import numpy as np
import scipy.linalg as sl
from gam import Gam, posterior
from native import ptr

FOLDS = 3
NAMES = ("frame.res", "typed.res", "num.res")


class Residual:
    def __init__(self, learner, rows, lead, lam=(300., 300., 100.), log=print):
        """rows = (q, go, score, bins, cd, y, off) of the frozen ranker; its first `lead` queries are used to weigh the event families."""
        self.L, self.m, self.rows, self.lam, self.passes, self.log = learner, learner.m, rows, lam, 0, log; e = rows[1][lead]
        self.lead = (rows[0][:lead], rows[1][:lead + 1], *[v[:e] for v in rows[2:]]); m, lib, q = self.m, self.m.lib, rows[0]; n = self.n = len(q); self.width = lib.tr_dim(1)
        self.fold = (q.astype(np.uint64) * np.uint64(2654435761) % np.uint64(1 << 32) // np.uint64(7919) % np.uint64(FOLDS)).astype(int)
        self.D, self.eig, self.family, at = [lib.tr_events(m.h, i) for i in range(3)], [], [], 0
        for which in range(3):
            o = np.zeros(1024, np.int32); k = lib.tr_families(m.h, which, ptr(o)); self.family.append(np.repeat(np.arange(k), np.diff(o[:k + 1])) + at); at += k
            if which < 2:                                              # the numeric table has the inputs of the class table
                nx = lib.tr_inputs(m.h, 1 + which); A = np.zeros((nx, nx), np.float32); lib.tr_res_xtx(m.h, which, C.c_int64(n), ptr(q), ptr(A), m.threads)
                s, u = sl.eigh(A.astype(np.float64), check_finite=False); self.eig.append(((np.maximum(s, 0) / n).astype(np.float32), u.astype(np.float32)))
        self.eig.append(self.eig[1]); self.W = [np.zeros((FOLDS + 1, len(e[0]), d), np.float32) for e, d in zip(self.eig, self.D)]

    def _each(self, f, n):
        with ThreadPoolExecutor(self.m.threads) as pool:
            list(pool.map(f, range(n)))

    def _solve(self, i, G, V):
        """Ridge in the eigenbasis of the inputs; the curvature of an event is its summed posterior variance."""
        s, u = self.eig[i]; ok = np.where(V >= 30)[0]; v = V[ok].astype(np.float32); A = u.T @ G[:, ok]; A /= s[:, None] * v[None] + np.float32(self.lam[i]); A = u @ A; W = np.zeros_like(G)
        self._each(lambda j: W[j].__setitem__(ok, A[j]), len(W)); return W

    def _moments(self, i, w, p, folds, use=None):
        q, go, _, B, cd = self.rows[:5]; G, V = np.zeros((folds, len(self.eig[i][0]), self.D[i]), np.float32), np.zeros((folds, self.D[i]))
        self.m.lib.tr_res_accum(self.m.h, i, folds, C.c_int64(self.n), ptr(q), ptr(go), ptr(cd), ptr(B), ptr(use), ptr(w), ptr(p), ptr(G), ptr(V), self.m.threads); return G, V

    def _first(self):
        q, go, score, B, cd, y, off = self.rows; w, p, loss, _ = posterior(score, go, y, off); self.log(f"residual tables from {self.n} queries, loss {loss / self.n:.4f}")
        for i in range(3):
            G, V = self._moments(i, w, p, FOLDS)
            for f in range(FOLDS + 1):
                use = [j for j in range(FOLDS) if j != f]; self.W[i][f] = self._solve(i, sum(G[j] for j in use), V[use].sum(0))

    def _next(self, x):
        """Fit what the current tables leave. The new tables wait on disk; `x` receives their columns for the leading queries."""
        q, go, score, B, cd, y, off = self.rows; m, one, lead = self.m, np.ones(self.width, np.float32), len(self.lead[0])
        for f in range(FOLDS + 1):                                     # score the other folds with their own table, then fit the rest
            use = (self.fold != f).astype(np.uint8); s = score.copy(); fixed = (C.c_void_p * 3)(*[t[f].ctypes.data for t in self.W])
            m.lib.tr_res_columns(m.h, fixed, C.c_int64(self.n), ptr(q), ptr(go), ptr(cd), ptr(B), ptr(use), None, 0, 0, ptr(one), ptr(s), m.threads); w, p, _, _ = posterior(s, go, y, off); T = []
            for i in range(3):
                G, V = self._moments(i, w, p, 1, use); T.append(self._solve(i, G[0], V[0])); del G; np.save(f"pass{i}_{f}.npy", T[i])
            if f < FOLDS:
                self.L.columns(self.lead, x, 0, T, (self.fold[:lead] == f).astype(np.uint8))

    def fit(self):
        """One pass. Families overlap, so each gets one weight, fitted on columns that never saw the query."""
        m, k, z = self.m, self.width, self.lead; x = np.zeros((len(z[4]), k * (1 + (self.passes > 0))), np.float16); half = np.zeros((len(x), k), np.float16)
        if self.passes:
            self._next(half); x[:, k:] = half
        else:
            self._first(); self.attach()
        x[:, :k] = self.L.columns(z, half); g = Gam(m, x, [], range(x.shape[1])).fit(x, z[1], z[5], z[2] + z[6], tol=1e-6, every=2); a = g.w.astype(np.float32).reshape(-1, k)
        for i in range(3):                                             # W = a W + b T, family by family
            r = a[:, self.family[i]]
            for f in range(FOLDS + 1):
                u = self.W[i][f]; t = np.load(f"pass{i}_{f}.npy", mmap_mode="r") if self.passes else None
                self._each(lambda j: np.copyto(u[j], u[j] * r[0] + (t[j] * r[1] if t is not None else 0)), len(u))
                if t is not None:
                    del t; os.remove(f"pass{i}_{f}.npy")
        self.passes += 1; self.log(f"pass {self.passes}: loss on {len(z[0])} queries {g.history[0]:.4f} -> {g.loss:.4f}")

    def attach(self):
        for name, t in zip(NAMES, self.W):
            self.L.put(name, t.reshape(-1, t.shape[2]), save=False)

    def keep(self):
        """Only the tables without a left-out fold belong to the model."""
        for name, t in zip(NAMES, self.W):
            self.L.model[name] = t[FOLDS].copy()
        self.L.read["residual tables"] = self.n
