"""Second stage: evidence features, stored judged questions, answer-form statistics, additive conditional-logit ranker."""
from model import *
FE = [0, 1, 2, 3] + list(range(5, 40)) + [41, 42] + list(range(52, 57)) + list(range(58, 64))
NFEAT = len(FE) + 12
KC = 4
TOPIC = 60
# sums over question words, used as gaps to the best candidate
GAP = [(FE.index(f), 1) for f in (0, 1, 2, 5, 6, 7, 26, 31, 52, 53, 56, 58, 61)] + [(FE.index(10), -1)]
# longest run of consecutive query words in the text; next column: as a share of the query
RUNCOL = FE.index(32)
# kinds for which a text that repeats the query word for word is no reference for the gaps / has no vote on agreement
NOREF = (kinds.LT,)
NOVOTE = (kinds.LT,)

class Memory:
    """stored questions with the bags of their judged passages; idf and norms come from the current corpus"""

    def __init__(s, W, qp, qt, pp, mfp, ment, mdoc, grp):
        s.W = W
        s.qp, s.qt, s.pp, s.mfp, s.ment, s.mdoc, s.grp = (qp.astype(np.uint64), qt.astype(np.uint32), pp.astype(np.uint64), mfp.astype(np.uint64),
                ment.astype(np.uint32), mdoc.astype(np.uint32), grp.astype(np.uint32))
        s.NQ = len(qp) - 1
        r = np.repeat(np.arange(s.NQ), np.diff(s.qp.astype(np.int64)))
        k = np.unique(s.qt.astype(np.int64) << 32 | r)
        t = k >> 32
        r = (k & 4294967295).astype(np.uint32)
        s.ip = csum(np.bincount(t, minlength=W.S)).astype(np.uint64)
        s.iq = r
        s.sn = f32(1 / np.sqrt(np.maximum(np.bincount(r, weights=W.idf[t].astype(np.float64) ** 2, minlength=s.NQ), 1e-09)))
        n = len(mfp) - 1
        s.mnrm = np.zeros(n + 1, np.float32)
        lib().doc_norms(ptr(s.mfp), ptr(s.ment), ptr(W.idf), C.c_uint32(W.S), C.c_long(n), ptr(s.mnrm), TH)
        q = np.repeat(np.arange(n), np.diff(s.mfp.astype(np.int64)))
        s.mlen = f32(np.maximum(1, np.bincount(q, weights=(s.ment >> 24).astype(np.float64) * (s.ment & VM < W.S), minlength=n + 1)))

    def similar(s, Q, k=10, mins=0.4):
        """neighbour questions (other text groups only): offsets, ids, similarities"""
        o = np.zeros((Q.n, k), np.uint32)
        v = np.zeros((Q.n, k), np.float32)
        lib().sim_questions(ptr(s.ip), ptr(s.iq), ptr(s.W.idf), ptr(s.sn), C.c_long(s.NQ), ptr(Q.qp), ptr(Q.qt), C.c_long(Q.n), k, ptr(s.grp),
                ptr(Q.grp), C.c_float(mins), ptr(o), ptr(v), TH)
        m = o != PAD
        return (csum(m.sum(1)).astype(np.uint64), o[m].copy(), v[m].copy())

def topic(fp, ent, ln, W, cq, cd, w, n):
    ou = np.zeros((n, TOPIC), np.uint32)
    ov = np.zeros((n, TOPIC), np.float32)
    lib().topic_terms(ptr(fp), ptr(ent), ptr(ln), ptr(W.pu), C.c_uint32(W.S), ptr(u64(cq)), ptr(np.ascontiguousarray(cd, np.uint32)), ptr(f32(w)),
            C.c_long(n), TOPIC, C.c_float(0.1), C.c_float(4.0), ptr(ou), ptr(ov), TH if n > 1 else 1)
    return (ou, ov * 10)

def two_pass(E, M, Q, k1, k2, inner=0, T=20):
    """pass 1: translated words; pass 2: plus two topic channels (top documents, passages judged for similar stored questions)"""
    W = E.W
    o1, s1 = E.search(Q, k1, inner=inner)
    h = o1[:, :T]
    T = h.shape[1]
    w = np.where(h != PAD, np.exp(np.minimum(0, s1[:, :T] - s1[:, :1])), 0)
    fb = topic(W.fps, W.ents, W.len, W, np.arange(Q.n + 1) * T, np.where(h != PAD, h, 0).ravel(), w.ravel(), Q.n)
    nb = M.similar(Q)
    a, L = (M.pp[nb[1]].astype(np.int64), (M.pp[nb[1].astype(np.int64) + 1] - M.pp[nb[1]]).astype(np.int64))
    ix, o = seg(a, L)
    v = np.where(nb[2] >= 0.5, nb[2] ** 2, 0)
    mm = topic(M.mfp, M.ment, M.mlen, W, o[nb[0].astype(np.int64)], ix, np.repeat(v, L), Q.n)
    o2, s2 = E.search(Q, k2, extra=[(*fb, 1.0), (*mm, 1.0)], inner=inner)
    return (o1, o2, nb)

def features(E, M, Q, l, nb, form, claims, known=None, split=0, form2=None):
    """rows x NFEAT. form: tables indexed by table*NK+kind; claims: one pair of arrays per table; nb None leaves out everything derived from other questions' labels"""
    W = E.W
    X = np.zeros((len(l.cd), 64), np.float32)
    g = Q.tab * kinds.NK + Q.kind
    tw = E.weights(Q, E.two)
    o2 = E.two
    q, cq, ix = (Q, l.cq, slice(None))
    # one question: its candidates are shared out among the threads
    if split:
        ix = np.repeat(np.arange(Q.n), split)
        q = Q.sub(ix)
        tw = tw[seg(Q.qp[ix], np.diff(Q.qp.astype(np.int64))[ix])[0]]
        cq = u64(np.linspace(0, len(l.cd), split + 1).astype(np.int64))
    need = np.unique(g)
    hold = []
    i32 = lambda v: ptr(np.ascontiguousarray(v, np.int32))

    def tables(f):
        """addresses of the answer-form tables in use"""
        if f is None:
            return None
        p = np.zeros(int(need.max(initial=0)) + 1, np.uint64)
        for c in need:
            hold.append(np.ascontiguousarray(f[c], np.float32))
            p[c] = hold[-1].ctypes.data
        return ptr(p)
    lib().feats(C.byref(W.c), C.c_uint32(W.NU), ptr(q.qp), ptr(q.qt), ptr(q.qs), ptr(q.qp), ptr(q.et()), ptr(tw), ptr(cq), ptr(l.cd), C.c_long(q.n),
            ptr(E.tp), ptr(E.src), ptr(E.V), ptr(E.cls), i32(Q.kind[ix]), ptr(o2.v), NV, ptr(o2.al), ptr(o2.g), ptr(o2.ax), ptr(W.idf), ptr(W.sidf),
            C.c_double(W.avgdl), i32(g[ix]), tables(form), tables(form2), ptr(X), TH)
    n = Q.n
    y = np.zeros((len(l.cd), 6), np.float32)
    nb = EMPTY(n) if nb is None else nb
    lib().memory_feats(ptr(W.fps), ptr(W.ents), ptr(W.idf), C.c_uint32(W.S), ptr(W.nrm), ptr(Q.qp), ptr(Q.qt), ptr(l.cq), ptr(l.cd), C.c_long(n),
            ptr(nb[0]), ptr(nb[1]), ptr(nb[2]), ptr(M.pp), ptr(M.mfp), ptr(M.ment), ptr(M.mnrm), ptr(M.mdoc),
            ptr(None if known is None else np.ascontiguousarray(known, np.uint8)), ptr(y), TH if n > 1 else 1)
    z = np.zeros((len(l.cd), 6), np.float32)
    if claims is not None:
        for t in np.unique(Q.tab):
            i = np.nonzero(Q.tab == t)[0]
            q, m, o = (Q, l, z) if len(i) == n else (Q.sub(i), l.sub(i), None)
            o = np.zeros((len(m.cd), 6), np.float32) if o is None else o
            lib().claim_feats(ptr(q.qp), ptr(q.qt), ptr(m.cq), ptr(m.cd), C.c_long(q.n), ptr(M.qp), ptr(M.qt), ptr(M.sn), ptr(W.idf), C.c_uint32(W.S),
                     ptr(claims[t][0]), ptr(claims[t][1]), KC, ptr(M.grp), ptr(q.grp), ptr(o), TH if n > 1 else 1)
            if o is not z:
                z[m.ix] = o
    X = np.ascontiguousarray(np.concatenate([X[:, FE], y, z], 1))
    c, sg = (np.array(v, np.int32) for v in zip(*GAP))
    lib().gap_feats(ptr(X), X.shape[1], ptr(c), ptr(sg), len(c), ptr(l.cq), C.c_long(n), 50, ptr(np.isin(Q.kind, NOREF).astype(np.uint8)), RUNCOL,
            TH if n > 1 else 1)
    return X

def peers(W, Q, l, X):
    """agreement of every candidate with the head of its own list, at three widths; used for declarative queries only"""
    o = np.zeros((len(l.cd), 12), np.float32)
    sk = np.isin(Q.kind, NOVOTE).astype(np.uint8)
    for i, (m, t) in enumerate(((10, 0.7), (30, 1.0), (100, 2.0))):
        v = np.zeros((len(l.cd), 4), np.float32)
        lib().peer_feats(ptr(W.fps), ptr(W.ents), ptr(W.len), ptr(W.idf), ptr(W.pu), C.c_uint32(W.S), ptr(W.nrm), ptr(Q.qp), ptr(Q.qt), ptr(l.cq),
                ptr(l.cd), ptr(X), X.shape[1], RUNCOL, ptr(sk), C.c_long(Q.n), m, C.c_float(t), ptr(v), 4, TH if Q.n > 1 else 1)
        o[:, 4 * i:4 * i + 4] = v
    return np.concatenate([X, o], 1)
EMPTY = lambda n: (np.zeros(n + 1, np.uint64), np.zeros(1, np.uint32), np.zeros(1, np.float32))

def form_tables(W, fp, ent, Q, l, p, folds, kap=30.0):
    """per (table, kind): log ratio of unit frequencies in judged passages against the model expectation, shrunk to the all-kind ratio; table k excludes the questions of fold k, the last table uses everything"""
    G = folds * kinds.NK
    NU = W.NU
    q = np.repeat(np.arange(Q.n), np.diff(l.cq.astype(np.int64)))
    y = l.y > 0
    has = l.has()
    pn = np.where(has[q], p, 0)
    pp = np.where(y, p, 0)
    z = np.bincount(q, weights=pp, minlength=Q.n)
    pp = pp / np.maximum(z[q], 1e-12)
    g = (Q.tab * kinds.NK + Q.kind).astype(np.uint32)
    P = np.zeros((G, NU), np.float32)
    N = np.zeros((G, NU), np.float32)
    for w, o in ((pp, P), (pn, N)):
        lib().form_counts(ptr(fp), ptr(ent), ptr(W.len), ptr(l.cq), ptr(l.cd), ptr(f32(w)), ptr(g), C.c_long(Q.n), G, C.c_uint32(NU), ptr(o), TH)
    P = P.reshape(folds, kinds.NK, NU)
    N = N.reshape(folds, kinds.NK, NU)
    tp, tn = (P.sum(0), N.sum(0))
    out = np.zeros(((folds + 1) * kinds.NK, NU), np.float32)
    for k in range(folds + 1):
        a, b = (tp - P[k], tn - N[k]) if k < folds else (tp, tn)
        r = (a.sum(0) + kap) / (b.sum(0) + kap)
        out[k * kinds.NK:(k + 1) * kinds.NK] = np.log((a + kap * r) / (b + kap))
    return out

def claims_of(l, sc, ids, N):
    """strongest KC (stored question, log probability) pairs per document; ids: stored question of every list"""
    n = len(ids)
    k = int(np.diff(l.cq.astype(np.int64)).max())
    D = np.full((n, k), PAD, np.uint32)
    lp = np.full((n, k), -1000000000.0, np.float32)
    r = np.repeat(np.arange(n), np.diff(l.cq.astype(np.int64)))
    D[r, l.pos()] = l.cd
    lp[r, l.pos()] = sc
    lp -= np.logaddexp.reduce(lp, axis=1, keepdims=True)
    o = np.argsort(-lp, axis=1, kind='stable')
    D = np.ascontiguousarray(np.take_along_axis(D, o, 1))
    lp = f32(np.take_along_axis(lp, o, 1))
    a = np.zeros((N, KC), np.uint32)
    b = np.zeros((N, KC), np.float32)
    lib().invert_claims(ptr(D), ptr(lp), C.c_long(n), k, C.c_long(N), KC, ptr(a), ptr(b))
    m = a != PAD
    a[m] = np.asarray(ids, np.uint32)[a[m]]
    return (a, b)

class Ranker:
    """additive piecewise-linear conditional logit: shared curves, kind deviations, and a correction fitted on the head of the list"""
    K = 12

    def __init__(s, kn=None):
        s.kn = kn

    @classmethod
    def of(cls, m, p):
        g = cls(m[p + 'kn'])
        g.th, g.dev, g.th2, g.head = (m[p + 'th'], m[p + 'dev'], m[p + 'th2'], int(m[p + 'head']))
        return g

    def knots(s, X, seed=0):
        S = X[np.random.RandomState(seed).choice(len(X), min(len(X), 300000), replace=False)]
        K = s.K
        o = np.zeros((X.shape[1], K), np.float32)
        for f in range(X.shape[1]):
            u = np.unique(np.quantile(S[:, f], np.linspace(0.002, 0.998, K)))
            u = u if len(u) > 1 else np.array([u[0], u[0] + 1])
            o[f] = np.interp(np.linspace(0, 1, K), np.linspace(0, 1, len(u)), u) if len(u) >= K else np.concatenate([u, u[-1] + np.arange(1,
                    K - len(u) + 1) * (0.001 + abs(u[-1]))])
        s.kn = o

    def penalty(s, m):
        NF, K = s.kn.shape
        D = np.diff(np.eye(K), 2, axis=0)
        P = m * (60.0 * D.T @ D + 3.0 * np.eye(K) / K)
        R = np.zeros((NF * K, NF * K))
        for f in range(NF):
            R[f * K:(f + 1) * K, f * K:(f + 1) * K] = P
        return R

    def run(s, X, cq, y, th, off=None, grad=False, score=False):
        NF, K = s.kn.shape
        B = NF * K
        g = np.zeros(B) if grad else None
        H = np.zeros((B, B)) if grad else None
        o = np.zeros(len(X), np.float32) if score else None
        st = np.zeros(3)
        n = len(cq) - 1
        lib().gam_pass(ptr(X), NF, ptr(s.kn), K, ptr(np.zeros(n, np.uint8)), 0, ptr(u64(cq)), ptr(y), ptr(None if off is None else f32(off)),
                C.c_long(n), ptr(np.ascontiguousarray(th, np.float64)), ptr(g), ptr(H), ptr(o), ptr(st), TH if n > 1 else 1)
        return (g, H, o, st)

    def solve(s, X, cq, y, off, mult, its, tag):
        R = s.penalty(mult)
        th = np.zeros(len(R))
        last = -1000000000.0
        for it in range(its):
            g, H, _, st = s.run(X, cq, y, th, off, True)
            if tag:
                log(f'ranker {tag} step {it}: LL {st[0]:.4f} MRR {st[1]:.4f} lists {int(st[2])}')
            if abs(st[0] - last) < 2e-05:
                break
            last = st[0]
            d = sl.cho_solve(sl.cho_factor(H + R + 1e-06 * np.eye(len(R)), lower=True, overwrite_a=True, check_finite=False), g - R @ th)
            th += d * min(1, 2.0 / np.abs(d).max())
        return th

    def fit(s, X, l, kind, off=None, head=20, kinds_=True):
        s.knots(X)
        s.th = s.solve(X, l.cq, l.y, off, 1.0, 8, 'shared')
        s.dev = np.zeros((kinds.NK, len(s.th)))
        s0 = s.run(X, l.cq, None, s.th, off, score=True)[2]
        sc = s0.copy()
        a = l.cq.astype(np.int64)
        for c in range(kinds.NK):
            i = np.nonzero(kind == c)[0]
            if len(i) < 200 or not kinds_:
                continue
            ix, o = seg(a[i], a[i + 1] - a[i])
            x = X[ix]
            s.dev[c] = s.solve(x, o, l.y[ix], s0[ix], 15.0, 3, '')
            sc[ix] = s.run(x, o, None, s.dev[c], s0[ix], score=True)[2]
        log('ranker kinds: LL %.4f MRR %.4f' % tuple(s.run(X, l.cq, l.y, np.zeros(len(s.th)), sc)[3][:2]))
        sc = sc if off is None else sc - off
        o = order(sc, l.cq)
        p = np.empty(len(o), np.int64)
        p[o] = l.pos()
        m = p < head
        cq = csum(np.minimum(np.diff(a), head))
        s.head = head
        s.th2 = s.solve(X[m], cq, l.y[m], sc[m], 10.0, 4, 'head')
        return s

    def score(s, X, cq, kind, head=True):
        """final scores of one list or many; the head correction only reorders the current top"""
        assert X.shape[1] == len(s.kn), 'feature matrix and ranker disagree'
        a = np.asarray(cq).astype(np.int64)
        sc = np.zeros(len(X), np.float32)
        for c in np.unique(kind):
            i = np.nonzero(kind == c)[0]
            one = len(i) == len(kind)
            ix, o = (slice(None), a) if one else seg(a[i], a[i + 1] - a[i])
            sc[ix] = s.run(X[ix], o, None, s.th + s.dev[c], score=True)[2]
        if not head:
            return sc
        o = order(sc, a)
        p = np.empty(len(o), np.int64)
        p[o] = np.arange(len(o)) - np.repeat(a[:-1], np.diff(a))
        m = np.nonzero(p < s.head)[0]
        c2 = csum(np.minimum(np.diff(a), s.head))
        h = s.run(np.ascontiguousarray(X[m]), c2, None, s.th2, sc[m], score=True)[2]
        lo = np.zeros(len(a) - 1)
        q = np.repeat(np.arange(len(a) - 1), np.diff(c2))
        np.maximum.at(lo, q, sc[m] - h)
        sc[m] = h + f32(lo[q])
        return sc

def order(sc, cq):
    """indices sorted by list, then score descending, then position (stable)"""
    a = np.asarray(cq).astype(np.int64)
    q = np.repeat(np.arange(len(a) - 1), np.diff(a))
    return np.lexsort((np.arange(len(sc)), -sc, q))

def union(o1, o2):
    cd = []
    n = []
    for a, b in zip(o1, o2):
        b = b[b != PAD]
        a = a[a != PAD]
        x = np.concatenate([b, a[~np.isin(a, b)]])
        cd.append(x)
        n.append(len(x))
    return Lists(csum(n), np.concatenate(cd) if cd else np.zeros(0, np.uint32))

def identical(W, Q, l):
    """marks candidates that end with the whole query word for word and hold little else (a short title at most)"""
    m = np.zeros(len(l.cd), bool)
    a = l.cq.astype(np.int64)
    d = l.cd.astype(np.int64)
    e = W.off[d + 1].astype(np.int64)
    ln = e - W.off[d].astype(np.int64)
    for q in range(Q.n):
        t = Q.qs[int(Q.qp[q]):int(Q.qp[q + 1])]
        n = len(t)
        i = np.arange(a[q], a[q + 1])
        i = i[(ln[i] >= n) & (ln[i] <= 1.25 * n)] if n else i[:0]
        if len(i):
            m[i] = (W.tok[e[i][:, None] + np.arange(-n, 0)] & VM == t).all(1)
    return m

def sample(o1, o2, rs, h2=150, h1=50, tail=40):
    """keep the first h2 of pass 2 and h1 of pass 1, plus tail random others carrying log importance weights"""
    cq = [0]
    cd = []
    of = []
    for a, b in zip(o1, o2):
        a, b = (a[a != PAD], b[b != PAD])
        h = np.concatenate([b[:h2], a[:h1][~np.isin(a[:h1], b[:h2])]])
        r = np.concatenate([b[h2:], a[h1:][~np.isin(a[h1:], b)]])
        r = r[~np.isin(r, h)]
        m = min(tail, len(r))
        t = r[np.sort(rs.permutation(len(r))[:m])]
        cd += [h, t]
        of += [np.zeros(len(h), np.float32), np.full(m, np.log(max(1, len(r)) / max(1, m)), np.float32)]
        cq.append(cq[-1] + len(h) + m)
    l = Lists(np.array(cq), np.concatenate(cd))
    l.off = np.concatenate(of)
    return l
