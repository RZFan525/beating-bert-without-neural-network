"""Conditional-logit additive model fitted by iteratively reweighted least squares.

Score = linear columns + piecewise-linear curves + bilinear surfaces of column pairs. The labelled answer of a query should win a
softmax over its candidates. Every update solves one penalised weighted least-squares problem exactly (Cholesky); the step is halved
when the objective rises. No gradient steps, no layers, no ensembles.
"""
import ctypes as C
import sys
import time
import numpy as np
import scipy.linalg as sl
from native import ptr


def quantiles(x, n):
    return np.unique(np.quantile(x, np.linspace(.003, .997, n)).astype(np.float32))


class Gam:
    def __init__(self, native, X, curves, linear=(), pairs=(), k=8, k2=5, smooth=20., smooth2=60., ridge_linear=8., ridge=.5, seed=0, start=None, pick=None):
        """`start`: a fitted model whose knots and coefficients are taken over for every term that both have. `pick`: rows that place the knots."""
        self.native, known = native, start.terms() if start is not None else {}
        pick = np.sort(np.random.default_rng(seed).choice(len(X), min(len(X), 150000), replace=False)) if pick is None else pick
        S = np.asarray(X[pick], np.float32)
        terms, knots, pen, w, p = [], [], [], [], 0
        for j in curves:
            q = known[j, -1][0] if (j, -1) in known else quantiles(S[:, j], k + 1)
            if len(q) < 2:
                continue
            a = p + np.arange(len(q)); w.append(known[j, -1][2] if (j, -1) in known else np.zeros(len(q)))
            terms.append((j, -1, len(q), 0)); knots.append(q); pen.append((a[:-1], a[1:], smooth)); p += len(q)
        for i, j in pairs:
            u, v = known[i, j][:2] if (i, j) in known else (quantiles(S[:, i], k2 + 1), quantiles(S[:, j], k2 + 1))
            if len(u) < 2 or len(v) < 2:
                continue
            a = p + np.arange(len(u) * len(v)).reshape(len(u), -1); w.append(known[i, j][2] if (i, j) in known else np.zeros(a.size))
            terms.append((i, j, len(u), len(v))); knots += [u, v]; p += a.size
            pen += [(a[:-1].ravel(), a[1:].ravel(), smooth2), (a[:, :-1].ravel(), a[:, 1:].ravel(), smooth2)]
        first_linear = p
        for j in linear:
            terms.append((j, -1, 1, 0)); knots.append(np.zeros(1, np.float32)); p += 1; w.append(known[j, -1][2] if (j, -1) in known else np.zeros(1))
        self.t, self.k, self.p = np.array(terms, np.int32), np.concatenate(knots).astype(np.float32), p
        R = self.R = np.zeros((p, p))                                  # quadratic penalty: differences of neighbouring knots, small ridge
        R[np.diag_indices(p)] = ridge
        j = np.arange(first_linear, p); R[j, j] = ridge_linear
        for a, b, l in pen:
            np.add.at(R, (a, a), l); np.add.at(R, (b, b), l); np.add.at(R, (a, b), -l); np.add.at(R, (b, a), -l)
        self.w = np.concatenate(w)

    def terms(self):
        """(column, column or -1) -> knots, knots of the second column, coefficients."""
        out, c, p = {}, 0, 0
        for f, g, n, m in self.t.tolist():
            u, v = self.k[c:c + n], self.k[c + n:c + n + m]; c += n + m; z = n * max(m, 1); out[f, g] = u, v, self.w[p:p + z]; p += z
        return out

    def _objective(self, D, w, gradient=True):
        go, X, y, off, gw = D
        b = np.zeros(self.p) if gradient else None
        loss = self.native.lib.gam_eval(C.c_int64(len(go) - 1), ptr(go), X.shape[1], ptr(X), ptr(y), ptr(off), ptr(gw), len(self.t), ptr(self.t), ptr(self.k), C.c_int64(self.p), ptr(w), ptr(b), self.native.threads)
        n = len(go) - 1 if gw is None else gw.sum()
        return loss + .5 * w @ (self.R @ w) / n, loss, b

    def _curvature(self, D, w, every, batch=16384):
        """Posterior covariance of the design over every `every`-th group (lower triangle), scaled to all groups."""
        go, X, y, off, gw = D
        keep, sel = 2e-5 if np.any(w) else 0., np.arange(0, len(go) - 1, every, dtype=np.int64)
        c, H, A, i = np.cumsum(np.diff(go)[sel]), np.zeros((self.p, self.p), order="F"), np.empty((batch, self.p), np.float32), 0
        while i < len(sel):
            base = c[i - 1] if i else 0
            j = max(i + 1, int(np.searchsorted(c, base + batch, side="right")))
            part = np.ascontiguousarray(sel[i:j])
            m = self.native.lib.gam_dense(C.c_int64(j - i), ptr(part), ptr(go), X.shape[1], ptr(X), ptr(off), ptr(gw), len(self.t), ptr(self.t), ptr(self.k), C.c_int64(self.p), ptr(w), C.c_float(keep), C.c_int64(batch), ptr(A), self.native.threads)
            if m < 0:
                raise RuntimeError("a single query has more rows than a batch")
            if m:
                H += sl.blas.ssyrk(1., A[:m].T, lower=1)
            i = j
        return np.asarray(H) * every

    def fit(self, X, go, y, off=None, gw=None, steps=60, tol=5e-5, every=4, refresh=None, log=None):
        """Exact gradient at every step; curvature from every `every`-th query is refreshed a few times (once after a warm start) and then reused."""
        assert X.dtype == np.float16 and X.flags.c_contiguous
        t0, go = time.time(), np.ascontiguousarray(go, np.int64)
        y = y.astype(np.float32); y = np.ascontiguousarray(y / np.repeat(np.add.reduceat(y, go[:-1]), np.diff(go)), np.float32)
        D = (go, X, y, None if off is None else np.ascontiguousarray(off, np.float32), gw)
        obj, loss, b = self._objective(D, self.w); refresh = refresh or (1 if np.any(self.w) else 4)
        factor = lambda ev: sl.cho_factor(self._curvature(D, self.w, ev) + self.R, lower=True, check_finite=False)
        cf, fresh, made, self.history = factor(every), True, 1, [loss]
        for _ in range(steps):
            d, st = sl.cho_solve(cf, b - self.R @ self.w), 1.
            while True:
                o2, l2, b2 = self._objective(D, self.w + st * d)
                if o2 <= obj or st < 1e-3:
                    break
                st /= 2
            if o2 > obj:
                if fresh:
                    break
                cf, fresh, made = factor(max(1, every // 2)), True, made + 1
                continue
            self.w, gain, obj, loss, b = self.w + st * d, obj - o2, o2, l2, b2
            self.history.append(loss)
            if log:
                log(f"  step {len(self.history) - 1} x{st:g} loss {loss:.5f} ({time.time() - t0:.0f}s)")
            if gain < (tol if fresh else tol / 4):
                break
            fresh = False
            if made < refresh or st < 1:
                cf, fresh, made = factor(every), True, made + 1
        self.loss, self.seconds = loss, time.time() - t0
        return self

    def __call__(self, X):
        assert X.dtype == np.float16
        X, o = np.ascontiguousarray(X), np.zeros(len(X), np.float32)
        self.native.lib.gam_score(C.c_int64(len(X)), X.shape[1], ptr(X), len(self.t), ptr(self.t), ptr(self.k), C.c_int64(len(self.k)), C.c_int64(self.p), ptr(self.w), ptr(o), self.native.threads)
        return o

    def dump(self):
        return {"t": self.t, "k": self.k, "w": self.w}


def posterior(score, go, y, off):
    """Softmax posteriors, residual target minus posterior, summed loss and number of queries."""
    s, st, c = score + off, go[:-1], np.diff(go)
    s = s - np.repeat(np.maximum.reduceat(s, st), c)
    e = np.exp(s.astype(np.float64)); p = e / np.repeat(np.add.reduceat(e, st), c)
    n = np.add.reduceat(y.astype(float), st); t = np.where(y, 1 / np.maximum(1, np.repeat(n, c)), 0)
    return (t - p).astype(np.float32), p.astype(np.float32), -(t * np.log(np.maximum(p, 1e-30))).sum(), len(st)
