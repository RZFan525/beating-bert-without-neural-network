"""Translation evidence: EM pair tables (cross-fitted), structural IRLS, pair scaling, multi-channel retrieval."""
from lib import *
import kinds
import scipy.linalg as sl
# offset of query-side factors in the parameter vector
NQC = 1000
B0 = 120
NBE = B0 + 2 * (NQC + 2)
QB = 5
NV = 736
EPS = 0.3
NX = 32
ON = NAL + NX

def seg(a, L):
    """concatenated ranges a[i]:a[i]+L[i]"""
    o = csum(L)
    return (np.repeat(np.asarray(a, np.int64) - o[:-1], L) + np.arange(o[-1]), o)

class Questions:

    def __init__(s, W, texts, qmap, tab=0, grp=None, route=False):
        n = s.n = len(texts)
        s.W = W
        s.qp, s.qt, s.qs = W.analyse(texts)
        s.kind = np.array([kinds.ST if route and kinds.statement(t) else kinds.kind(t) for t in texts], np.int64)
        s.tab = np.broadcast_to(np.asarray(tab, np.int64), n).copy()
        s.grp = None if grp is None else np.asarray(grp, np.uint32)
        L = np.diff(s.qp.astype(np.int64))
        m = len(s.qt)
        s.kind[(s.kind == kinds.ST) & (L > kinds.LONG)] = kinds.LT
        b3 = np.zeros((m, 3), np.int32)
        lib().query_bins(ptr(s.qp), ptr(s.qt), ptr(W.ub), C.c_long(n), ptr(b3), TH)
        q = np.where(s.qs < W.V, qmap[np.minimum(s.qs, W.V)], NQC)
        pv = np.full(m, NQC + 1)
        nx = pv.copy()
        pv[1:] = q[:-1]
        nx[:-1] = q[1:]
        st = s.qp.astype(np.int64)
        ne = L > 0
        pv[st[:-1][ne]] = NQC + 1
        nx[st[1:][ne] - 1] = NQC + 1
        s.B = np.concatenate([b3, (B0 + pv)[:, None], (B0 + NQC + 2 + nx)[:, None]], 1).astype(np.int32)
        s.q = np.repeat(np.arange(n), L)

    def et(s):
        return (s.qt + s.tab[s.q] * s.W.S).astype(np.uint32)

    def sub(s, i):
        r = object.__new__(Questions)
        i = np.asarray(i, np.int64)
        r.W = s.W
        r.n = len(i)
        L = np.diff(s.qp.astype(np.int64))[i]
        ix, o = seg(s.qp[i], L)
        r.qp = o.astype(np.uint64)
        r.qt, r.qs, r.B = (s.qt[ix].copy(), s.qs[ix].copy(), np.ascontiguousarray(s.B[ix]))
        r.kind, r.tab = (s.kind[i], s.tab[i])
        r.grp = None if s.grp is None else s.grp[i].copy()
        r.q = np.repeat(np.arange(r.n), L)
        return r

def lib():
    import lib as l
    return l.L

class Lists:
    """candidate lists: offsets, documents, relevance flags"""

    def __init__(s, cq, cd, y=None):
        s.cq, s.cd, s.y = (cq.astype(np.uint64), np.ascontiguousarray(cd, np.uint32), y)

    @staticmethod
    def from_matrix(o, keys=None, qid=None):
        m = o != PAD
        l = Lists(csum(m.sum(1)), o[m])
        if keys is not None:
            l.mark(keys, qid)
        return l

    def mark(s, keys, qid):
        s.y = np.zeros(len(s.cd), np.uint8)
        lib().mark(ptr(keys), C.c_long(len(keys)), ptr(s.cq), ptr(s.cd), ptr(np.asarray(qid, np.uint32).copy()), C.c_long(len(s.cq) - 1), ptr(s.y),
                TH)

    def has(s):
        c = csum(s.y)
        a = s.cq.astype(np.int64)
        return c[a[1:]] > c[a[:-1]]

    def sub(s, i):
        i = np.asarray(i, np.int64)
        a = s.cq.astype(np.int64)
        ix, o = seg(a[i], a[i + 1] - a[i])
        r = Lists(o, s.cd[ix], None if s.y is None else s.y[ix])
        r.ix = ix
        return r

    def pos(s):
        a = s.cq.astype(np.int64)
        return np.arange(len(s.cd)) - np.repeat(a[:-1], np.diff(a))

    def top(s, K):
        m = s.pos() < K
        a = s.cq.astype(np.int64)
        r = Lists(csum(np.minimum(np.diff(a), K)), s.cd[m], None if s.y is None else s.y[m])
        return r

def em(W, fp, ent, NU, qp, qt, dd):
    """IBM Model 1 with a null source; returns pairs by target"""
    ll = np.zeros(6)
    h = C.c_void_p(lib().m1_train(ptr(fp), ptr(ent), C.c_uint32(NU), ptr(qp), ptr(qt), ptr(dd), C.c_long(len(dd)), C.c_uint32(W.S), 6,
            C.c_double(1.0), C.c_double(1.0), 2, ptr(ll), TH))
    a = [C.c_uint32(NU), C.c_uint32(W.S), C.c_double(1e-05)]
    m = lib().m1_export(h, *a, None, None, None, None, None)
    tp = np.zeros(W.S + 1, np.uint64)
    src = np.zeros(m, np.uint32)
    p = np.zeros(m, np.float32)
    nu = np.zeros(W.S, np.float32)
    tot = np.zeros(NU + 1)
    lib().m1_export(h, *a, ptr(tp), ptr(src), ptr(p), ptr(nu), ptr(tot))
    lib().m1_free(h)
    return (np.repeat(np.arange(W.S), np.diff(tp.astype(np.int64))), src.astype(np.int64), p.astype(np.float64), tot, ll)
# middle of each length bin
LX = np.log([5, 11.5, 19.5, 27.5, 35.5, 43.5, 51.5, 59.5, 71.5, 87.5, 103.5, 119.5, 143.5, 190, 290, 600])

class Evidence:
    """s(q,d)=sum_j w_j beta(context of t_j) log(1+sum_i pi_i(d) V(t_j,u_i)) + length prior; structure shared by all pair tables. The second stage adds occurrence-context factors and question-kind deviations (dev), all as log offsets from the first stage"""
    SELF, LAM, LIFT, ASC = (0.3, 0.1, 1.5, 0.5)

    def __init__(s, W):
        s.W = W
        s.NT = W.S
        s.al = np.ones(NAL, np.float32)
        s.be = np.ones(NBE, np.float32)
        s.dg = np.zeros(32, np.float32)
        s.D = int(lib().irls_dim(NBE, NV, NW))
        s.th = np.zeros(s.D)
        s.dev = np.zeros((kinds.NK, s.D))
        s.T = []
        s.wc = W.ub[:W.S].astype(np.uint8)

    def tails(s):
        """documents longer than the last length bin: the trend of its last two bins continues"""
        o = [F['len'], F['blen']]
        s.W.c.ls, s.W.c.lp = [float(np.clip(np.log(s.al[i + 15] / s.al[i + 14]) / (LX[15] - LX[14]), 0, 1)) for i in o]
    # ---- pair tables

    def add_table(s, tgt, src, p, tot, cls=None, mult=None, wmult=None, mixed=False):
        """tot: expected counts per source (support). mixed: p already contains the self share. cls/mult: carried over from a trained model"""
        W = s.W
        S = s.NT
        q = float(s.SELF)
        idn = src == tgt
        have = np.zeros(S, bool)
        have[tgt[idn]] = True
        k = np.nonzero(~have)[0]
        n0 = len(tgt)
        if not mixed:
            sup = p * tot[src]
            pri = np.where(idn, q / (p * (1 - q) + q), 0.0)
            p = p * (1 - q)
            p[idn] += q
        else:
            sup = np.zeros(n0)
            pri = np.ones(n0)
        tgt = np.concatenate([tgt, k])
        src = np.concatenate([src, k])
        p = np.concatenate([p, np.full(len(k), q)])
        sup = np.concatenate([sup, np.zeros(len(k))])
        pri = np.concatenate([pri, np.ones(len(k))])
        idn = np.concatenate([idn, np.ones(len(k), bool)])
        pu = W.ucf / max(1.0, W.ucf[:S].sum())
        pt = np.bincount(tgt, weights=pu[src] * p, minlength=S)
        bg = s.LAM * W.pcs[:S] + (1 - s.LAM) * pt + 1e-15
        V = ((1 - s.LAM) * p / bg[tgt]).astype(np.float32)
        m = np.ones(len(tgt), bool)
        if cls is None:
            lift = p / np.maximum(pt[tgt], 1e-15)
            m = (lift > s.LIFT) | idn
            sb = np.clip(np.floor(np.log2(np.maximum(sup, 0.25))) + 2, 0, 9).astype(int)
            lb = np.clip(np.floor(np.log2(np.maximum(lift, 1e-09))), 0, 11).astype(int)
            c = np.where(idn, 0, 16 + (np.where(src < W.base_b, 0, 1) * 10 + sb) * 12 + lb)
        else:
            c = np.concatenate([cls.astype(np.int64), np.zeros(len(k), np.int64)])
        c = np.where(idn, W.ub[np.minimum(tgt, S - 1)].astype(np.int64), c)
        r = np.ones(len(tgt), np.float32)
        if mult is not None:
            r[:n0] = mult
            V = V * np.exp(s.parts(s.th)[3]).astype(np.float32)[c]
        o = np.nonzero(m)[0]
        o = o[np.lexsort((src[o], tgt[o]))]
        w = np.ones(S, np.float32) if wmult is None else wmult.astype(np.float32)
        s.T.append(dict(tgt=tgt[o], src=src[o].astype(np.uint32), V=V[o] * r[o], sup=sup[o].astype(np.float32), pri=pri[o].astype(np.float32),
                cls=c[o].astype(np.uint16), p=p[o].astype(np.float32), r=r[o], w=w, wr=w.copy()))
        return len(o)

    def assoc(s, smp=1500, minc=3, minlift=4.0, K=40):
        """label-free companions: units over-represented in documents containing a stem (sampled co-occurrence)"""
        W = s.W
        df = np.diff(s.ptr.astype(np.int64)).astype(np.float64)
        S = s.NT
        tg = np.nonzero((df[:S] >= 3) & (df[:S] <= max(3, W.N / 30)))[0].astype(np.uint32)
        n = len(tg)
        ou = np.zeros((n, K), np.uint32)
        ol = np.zeros((n, K), np.float32)
        oc = np.zeros((n, K), np.float32)
        lib().assoc(ptr(s.ptr), ptr(s.post), ptr(s.fp), ptr(s.ent), ptr(df), C.c_double(W.N), C.c_uint32(W.NU), ptr(W.bstem()), C.c_uint32(W.base_b),
                ptr(tg), C.c_long(n), smp, minc, C.c_float(minlift), K, ptr(ou), ptr(ol), ptr(oc), TH)
        m = ou != PAD
        t = np.repeat(tg, K).reshape(n, K)[m].astype(np.int64)
        u = ou[m]
        l = ol[m]
        c = oc[m]
        cl = 256 + np.clip(np.floor(np.log2(l)) - 2, 0, 9).astype(int) * 8 + np.clip(np.floor(np.log2(np.maximum(c, 1))) - 1, 0,
                7).astype(int) + 80 * (u >= W.base_b)
        return (t, u, (s.ASC * np.minimum(l, 400)).astype(np.float32), cl.astype(np.uint16))

    def variants(s):
        """surface variants as extra sources: joined/split compounds and one-edit spellings of rare stems. classes 416.. = type x rarity"""
        W = s.W
        j = W.surface([a + b for a, b in W.bt]) if W.nb else np.zeros(0, np.uint32)
        i = np.nonzero(j != PAD)[0]
        i = i[[len(W.bt[k][0]) > 1 and len(W.bt[k][1]) > 1 for k in i]] if len(i) else i
        w = W.stem[j[i]].astype(np.int64) if len(i) else np.zeros(0, np.int64)
        b = W.bstem().reshape(-1, 2).astype(np.int64)[i] if len(i) else np.zeros((0, 2), np.int64)
        o = np.full((max(1, W.V), 2), PAD, np.uint32)
        hi = max(2.0, W.N / 20000)
        lib().spell_pairs(W.an, ptr(W.wcf), C.c_double(hi), C.c_double(20.0), ptr(o), TH)
        r, c = np.nonzero(o != PAD)
        u = W.stem[o[r, c]].astype(np.int64)
        r = W.stem[r].astype(np.int64)
        c = (W.sdf[r] <= hi) & (W.sdf[u] > 5 * W.sdf[r])
        r, u = (r[c], u[c])
        t = np.concatenate([w, b[:, 0], b[:, 1], r])
        x = np.concatenate([W.base_b + i, w, w, u])
        ty = np.concatenate([np.zeros(len(w), int), np.ones(2 * len(w), int), np.full(len(r), 2)])
        like = np.concatenate([w, b[:, 0], b[:, 1], u])
        m = t != x
        k, f = np.unique(t[m] * np.int64(W.NU) + x[m], return_index=True)
        g = np.nonzero(m)[0][f]
        log('surface variants', [int((ty[g] == z).sum()) for z in range(3)])
        return (t[g], x[g].astype(np.uint32), np.minimum(0.36 / W.pcs[like[g]], 100000000.0).astype(np.float32),
                (416 + ty[g] * 16 + W.ub[like[g]]).astype(np.uint16))

    def companions(s):
        return tuple((np.concatenate(z) for z in zip(s.assoc(), s.variants())))

    def add_assoc(s, a):
        """append companions that a table lacks"""
        t, u, v, c = a
        NU = np.int64(s.W.NU)
        for T in s.T:
            m = ~np.isin(t * NU + u, T['tgt'].astype(np.int64) * NU + T['src'])
            n = int(m.sum())
            g = np.concatenate([T['tgt'], t[m]])
            z = np.concatenate([T['src'], u[m]])
            o = np.lexsort((z, g))
            f = lambda k, x: np.concatenate([T[k], x])[o]
            T.update(tgt=g[o], src=z[o], V=f('V', v[m] * np.exp(s.parts(s.th)[3])[c[m]].astype(np.float32)), sup=f('sup', np.full(n, 1000000.0,
                    np.float32)), pri=f('pri', np.ones(n, np.float32)), cls=f('cls', c[m]), p=f('p', np.zeros(n, np.float32)), r=f('r', np.ones(n,
                    np.float32)))
        s.stack()

    def stack(s):
        """one long target axis: table k occupies targets k*S..(k+1)*S"""
        s.tgt = np.concatenate([T['tgt'].astype(np.int64) + k * s.NT for k, T in enumerate(s.T)])
        s.tp = csum(np.bincount(s.tgt, minlength=s.NT * len(s.T))).astype(np.uint64)
        s.P0 = csum([len(T['src']) for T in s.T])
        for k in ('src', 'V', 'sup', 'pri', 'cls', 'w'):
            v = np.concatenate([T[k] for T in s.T])
            setattr(s, k, v)
            a = 0
        for T in s.T:
            n = len(T['src'])
            T['V'] = s.V[a:a + n]
            a += n
        for i, T in enumerate(s.T):
            T['w'] = s.w[i * s.NT:(i + 1) * s.NT]
        s.wcl = np.tile(s.wc, len(s.T))
    # ---- structural fit

    def parts(s, d):
        i = np.cumsum([0, NAL, NX, NBE, NV, NW, 32])
        return [d[a:b] for a, b in zip(i[:-1], i[1:])]

    def view(s, kind=None):
        """parameter arrays: first stage (None) or second stage of one question kind"""
        r = type('P', (), {})()
        r.al, r.be, r.V, r.w, r.dg, r.ax = (s.al, s.be, s.V, s.w, s.dg, None)
        if kind is not None:
            a, x, b, v, w, g = s.parts(s.dev[kind])
            r.ax = f32(np.exp(x))
            r.al = (s.al * np.exp(a)).astype(np.float32)
            r.be = (s.be * np.exp(b)).astype(np.float32)
            r.V = s.V * np.exp(v).astype(np.float32)[s.cls]
            r.w = s.w * np.exp(w).astype(np.float32)[s.wcl]
            r.dg = (s.dg + g).astype(np.float32)
        return r

    def fit_kind(s, Q, l, k, its, first=None, mult=0.4):
        """offsets of one question kind on its own lists. first: array of first-stage offsets to update instead (query side, pair classes and length prior only)"""
        R = s.ridge(60 * mult, 300 * mult, 100 * mult)
        dev = s.dev if first is None else first
        if first is not None:
            R[:ON] = 1000000000.0
        base = dev[k].copy()
        th = np.zeros(s.D)
        keep = s.dev
        for it in range(its):
            s.dev = dev
            p = s.view(k)
            s.dev = keep
            if first is not None:
                p.ax = None
            g, H, st = s.irls(Q, l, p)
            th += s.solve(g, H, R, th)
            dev[k] = base + th
            log(f"kind {k} {('first' if first is not None else 'second')} stage step {it + 1}: before LL {st[0]:.4f} MRR {st[1]:.4f} on {int(st[2])} lists")

    def irls(s, Q, l, p, grad=True, score=None):
        g = np.zeros(s.D) if grad else None
        H = np.zeros((s.D, s.D)) if grad else None
        st = np.zeros(3)
        lib().irls_pass(C.byref(s.W.c), C.c_uint32(s.W.NU), ptr(Q.qp), ptr(Q.et()), ptr(Q.B), QB, ptr(l.cq), ptr(l.cd), ptr(l.y), C.c_long(Q.n),
                ptr(s.tp), ptr(s.src), ptr(p.V), None, ptr(s.pri), ptr(s.cls), ptr(p.w), ptr(s.wcl), C.c_uint32(len(s.w)), ptr(p.al), ptr(p.be), NBE,
                NV, NW, ptr(p.dg), ptr(g), ptr(H), ptr(st), min(TH, max(4, Q.n // 1000)), ptr(p.ax), ptr(score))
        return (g, H, st)

    def ridge(s, lam, ctx, qc, tied=None):
        v = np.full(s.D, float(lam))
        v[F['next']:F['next'] + 2 * (NCTX + 8)] = ctx
        v[ON + B0:ON + NBE] = qc
        if tied is not None:
            # ordered factors are held by tie() instead
            for o, _ in s.tie():
                v[o:o + 16] = tied
        return v

    def tie(s, lam=100.0):
        """penalty blocks for ordered factors: neighbouring bins are tied together, so bins that the training corpus never fills follow their neighbours instead of falling back to "no effect". the two length factors keep a free trend in log length, because they work against the division by length"""
        D = np.diff(np.eye(16), axis=0)
        P = lam * D.T @ D
        u = P @ LX
        T = P - np.outer(u, u) / (LX @ u)
        return [(F['pos'], P), (F['bpos'], P), (F['len'], T), (F['blen'], T), (s.D - 32, P)]

    def solve(s, g, H, R, th, clip=0.7):
        H[np.diag_indices(s.D)] += R
        for o, P in s.tie():
            H[o:o + 16, o:o + 16] += P
            g[o:o + 16] -= P @ th[o:o + 16]
        return np.clip(sl.cho_solve(sl.cho_factor(H, lower=True, overwrite_a=True, check_finite=False), g - R * th), -clip, clip)

    def fit_shared(s, Q, l, its, tag=''):
        for it in range(its):
            g, H, st = s.irls(Q, l, s.view())
            d = s.solve(g, H, s.ridge(10, 300, 100, 0.1), s.th)
            a, x, b, v, w, dg = s.parts(d)
            s.al *= np.exp(a).astype(np.float32)
            s.be *= np.exp(b).astype(np.float32)
            s.V *= np.exp(v).astype(np.float32)[s.cls]
            s.w *= np.exp(w).astype(np.float32)[s.wcl]
            s.dg += dg.astype(np.float32)
            s.th += d
            log(f'structure{tag} step {it + 1}: before LL {st[0]:.4f} MRR {st[1]:.4f} on {int(st[2])} lists, |step| {np.abs(d).max():.2f}')

    def fit_second(s, Q, l, its=(3, 2, 2), mult=0.4):
        """second-stage structure: shared offsets, then parent-group and kind offsets, each shrunk to the level above"""
        par = np.array(kinds.PARENT)
        s.dev[:] = 0
        R = s.ridge(60 * mult, 300 * mult, 100 * mult)
        for lev, n in zip((par * 0, par, np.arange(kinds.NK)), its):
            tot = np.zeros(3)
            for c in range(lev.max() + 1):
                ks = np.nonzero(lev == c)[0]
                i = np.nonzero(np.isin(Q.kind, ks))[0]
                if len(i) < 200:
                    continue
                q, m = (Q, l) if len(i) == Q.n else (Q.sub(i), l.sub(i))
                base = s.dev[ks[0]].copy()
                th = np.zeros(s.D)
                for it in range(n):
                    g, H, st = s.irls(q, m, s.view(ks[0]))
                    th += s.solve(g, H, R, th)
                    s.dev[ks] = base + th
                    if lev.max() == 0:
                        log(f'second stage step {it + 1}: before LL {st[0]:.4f} MRR {st[1]:.4f}')
                tot += [st[0] * st[2], st[1] * st[2], st[2]]
            log(f'second stage offsets over {lev.max() + 1} groups: LL {tot[0] / tot[2]:.4f} MRR {tot[1] / tot[2]:.4f}')

    def evaluate(s, Q, l, kinds_on=True, score=None):
        """mean log-likelihood / MRR@10 of lists under current parameters"""
        t = np.zeros(3)
        for c in np.unique(Q.kind) if kinds_on else [None]:
            i = np.arange(Q.n) if c is None else np.nonzero(Q.kind == c)[0]
            m = l.sub(i)
            o = np.zeros(len(m.cd), np.float32)
            st = s.irls(Q.sub(i), m, s.view(c), False, o)[2]
            score is None or score.__setitem__(m.ix, o)
            t += [st[0] * st[2], st[1] * st[2], st[2]]
        return (t[0] / max(1, t[2]), t[1] / Q.n)

    def fit_pairs(s, k, Q, l, its, kap=8.0, rk=60):
        """table k: ratio-of-expected-counts scaling of single pairs with leave-one-out evidence; l.y==2 marks the EM positive"""
        a, b = (int(s.P0[k]), int(s.P0[k + 1]))
        T = s.T[k]
        tp = (s.tp[k * s.NT:(k + 1) * s.NT + 1] - np.uint64(a)).copy()
        V = T['V']
        w = T['w']
        P = b - a
        cls = T['cls']
        lib().set_rkmax(rk)
        qt = Q.qt.copy()
        for it in range(its):
            g = [np.zeros(n) for n in (P, P, s.NT, s.NT, NAL, NAL, NBE, NBE)]
            st = np.zeros(3)
            lib().disc_pass2(C.byref(s.W.c), C.c_uint32(s.W.NU), ptr(Q.qp), ptr(qt), ptr(Q.B), QB, ptr(l.cq), ptr(l.cd), ptr(l.y), C.c_long(Q.n),
                    ptr(tp), ptr(T['src']), ptr(V), ptr(T['sup']), ptr(T['pri']), ptr(w), C.c_uint32(s.NT), ptr(s.al), ptr(s.be), NBE, None,
                    *[ptr(x) for x in g], ptr(st), TH)
            cp = np.bincount(cls, weights=g[0], minlength=NV)
            cn = np.bincount(cls, weights=g[1], minlength=NV)
            r = ((cp + 20) / (cn + 20))[cls]
            f = np.clip((g[0] + kap * r) / (g[1] + kap) / r, 0.1, 10).astype(np.float32)
            V *= f
            T['r'] *= f
            wp = np.bincount(s.wc, weights=g[2], minlength=NW)
            wn = np.bincount(s.wc, weights=g[3], minlength=NW)
            r = ((wp + 50) / (wn + 50))[s.wc]
            f = np.clip((g[2] + 20 * kap * r) / (g[3] + 20 * kap) / r, 0.5, 2).astype(np.float32)
            w *= f
            T['wr'] *= f
            log(f'pairs table {k} step {it + 1}: LL {st[0]:.4f} MRR {st[1]:.4f} lists {int(st[2])}')
        lib().set_rkmax(0)
    # ---- retrieval

    def index(s):
        s.fp, s.ent = s.W.fwd(s.al)
        s.ptr = np.zeros(s.W.NU + 1, np.uint64)
        s.post = np.zeros(max(1, len(s.ent)), np.uint32)
        lib().fwd_invert(ptr(s.fp), ptr(s.ent), C.c_long(s.W.N), C.c_uint32(s.W.NU), ptr(s.ptr), ptr(s.post), TH)
        s.means()

    def means(s):
        s.aw = np.zeros(s.W.NU, np.float32)
        lib().unit_mean(ptr(s.ptr), ptr(s.post), C.c_uint32(s.W.NU), ptr(s.aw), TH)

    def prune(s, eps=EPS, first=None):
        """drop sources whose typical contribution is below eps. first: per-kind query-side offsets of the first stage"""
        t = s.tgt
        k = (s.w[t] * np.log1p(s.V * s.aw[s.src]) > eps) | (s.src == t % s.NT)
        c = csum(k)
        s.tp2 = c[s.tp.astype(np.int64)]
        s.src2 = s.src[k]
        s.V2 = s.V[k]
        s.cls2 = s.cls[k]
        s.one = s.offsets(np.zeros_like(s.dev) if first is None else first)
        s.two = s.offsets(s.dev)

    def offsets(s, dev):
        r = type('K', (), {})()
        a, x, b, v, w, g = [np.array([s.parts(z)[i] for z in dev], np.float32) for i in range(6)]
        r.al = s.al * np.exp(a)
        r.ax = np.exp(x)
        r.b = np.log(np.maximum(s.be, 1e-09))[None] + b
        r.v = np.exp(v)
        r.w = np.exp(w)
        r.g = np.ascontiguousarray(s.dg[None] + g, np.float32)
        return r

    def weights(s, Q, o):
        kq = Q.kind[Q.q]
        return (s.w[Q.et()] * o.w[kq, s.wc[Q.qt]] * np.exp(o.b[kq[:, None], Q.B].sum(1))).astype(np.float32)

    def search(s, Q, k, extra=(), inner=0):
        """extra: (units[n,K], values[n,K], weights[n]) topic channels. returns ids and scores, n x k"""
        et = Q.et().astype(np.int64)
        kq = Q.kind[Q.q]
        w = s.weights(Q, s.one)
        ix, o = seg(s.tp2[et], s.tp2[et + 1] - s.tp2[et])
        L = np.diff(o)
        U = [s.src2[ix]]
        V = [s.V2[ix] * s.one.v[np.repeat(kq, L), s.cls2[ix]]]
        Ln = [L]
        Wt = [w]
        q = [Q.q]
        for u, v, x in extra:
            m = u != PAD
            U.append(u[m])
            V.append(v[m])
            Ln.append(m.sum(1))
            Wt.append(np.broadcast_to(np.asarray(x, np.float32), Q.n))
            q.append(np.arange(Q.n))
        if extra:
            Ln, Wt, q, U, V = [np.concatenate(x) for x in (Ln, Wt, q, U, V)]
            st = csum(Ln)
            o = np.argsort(q, kind='stable')
            o = o[Ln[o] > 0]
            ix, sp = seg(st[o], Ln[o])
            U, V, Wt, cp = (U[ix], V[ix], Wt[o], csum(np.bincount(q[o], minlength=Q.n)))
        else:
            U, V, Wt, cp, sp = (U[0], V[0], w, Q.qp, o)
        n = Q.n
        oi = np.zeros((n, k), np.uint32)
        os_ = np.zeros((n, k), np.float32)
        lib().chan_search(ptr(s.ptr), ptr(s.post), C.c_long(s.W.N), ptr(u64(cp)), ptr(u64(sp)), ptr(np.ascontiguousarray(U, np.uint32)), ptr(f32(V)),
                ptr(f32(Wt)), C.c_long(n), k, ptr(oi), ptr(os_), inner, TH, None, ptr(s.W.lb), ptr(np.ascontiguousarray(s.one.g[Q.kind, :16])))
        return (oi, os_)
