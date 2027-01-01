"""Two further tasks, made from the corpus and the fit judgements, for situations the fit questions do not cover.
ST declarative queries: every passage of a random sub-corpus loses one sentence (sometimes its first half); lost text becomes the query. Answers: (a) the rest of the same passage (no labels); (b) another passage judged relevant to the same fit question, the source passage being hidden.
LT paragraphs as queries: a whole judged passage (or two) must find another passage judged for the same fit question.
QQ searching among questions: the stored fit questions are the documents, answers are other questions that share a judged passage.
Each task gets its own first-stage offsets, second-stage offsets and additive ranker; the shared model is left untouched."""
from attach import *
ST, QQ, LT = (kinds.ST, kinds.QQ, kinds.LT)

def keep(l, k):
    q = np.repeat(np.arange(len(l.cq) - 1), np.diff(l.cq.astype(np.int64)))
    return Lists(csum(np.bincount(q[k], minlength=len(l.cq) - 1)), l.cd[k], l.y[k])

def carve(W, rs, docs, hot, half=0.15):
    """remove one eligible sentence (5-40 words, passages of 3+ sentences) or the first half from every document. returns the token store of the remainders and the removed token ranges"""
    L = np.diff(W.off.astype(np.int64))[docs]
    ix, o = seg(W.off[docs].astype(np.int64), L)
    t = W.tok[ix].copy()
    n = len(docs)
    dq = np.repeat(np.arange(n), L)
    st = t >> 26 & 7 == 2
    st[o[:-1][L > 0]] = True
    p = np.nonzero(st)[0]
    e = np.append(p[1:], len(t))
    ds = dq[p]
    ln = e - p
    ns = np.bincount(ds, minlength=n)
    ok = (ln >= 5) & (ln <= 40) & (ns[ds] >= 3) & (L[ds] - ln >= 8)
    key = np.where(ok, rs.rand(len(p)), -1)
    best = np.full(n, -1.0)
    np.maximum.at(best, ds, key)
    c = np.nonzero(ok & (key == best[ds]))[0]
    a = np.zeros(n, np.int64)
    b = np.zeros(n, np.int64)
    a[ds[c]] = p[c]
    b[ds[c]] = e[c]
    h = (rs.rand(n) < half) & (L >= 40)
    a[h] = o[:-1][h]
    b[h] = o[:-1][h] + L[h] // 2
    m = np.zeros(len(t) + 1, np.int64)
    np.add.at(m, a, 1)
    np.add.at(m, b, -1)
    cut = np.cumsum(m[:-1]) > 0
    g = b[h & (b < o[1:])]
    t[g] = t[g] & ~np.uint32(7 << 26) | np.uint32(2 << 26)
    kp = t[~cut]
    no = csum(np.bincount(dq[~cut], minlength=n))
    text = lambda i: b' '.join((W.word(int(v)) for v in t[a[i]:b[i]] & VM if v < W.V)).decode('utf8', 'replace') + '.'
    return (kp, no.astype(np.uint64), b > a, text)

def units_of(W, tok, off):
    c = CC.from_buffer_copy(W.c)
    c.tok = ptr(tok)
    c.off = ptr(off)
    c.N = len(off) - 1
    fp = np.zeros(c.N + 1, np.uint64)
    k = lib().ctx_fwd(C.byref(c), None, ptr(fp), None, TH)
    e = np.zeros(max(1, k), np.uint32)
    lib().ctx_fwd(C.byref(c), None, ptr(fp), ptr(e), TH)
    return (fp, e)

def text_table(W, m, rs, avoid, n):
    """word translation table between a sentence and the rest of its passage (EM on n passages, no labels), added to m in model coordinates"""
    d = rs.permutation(W.N)[:n + len(avoid)]
    d = np.sort(d[~np.isin(d, avoid)][:n])
    tok, off, hit, text = carve(W, rs, d, None, 0.0)
    i = np.nonzero(hit)[0]
    qp, qt, _ = W.analyse([text(int(x)) for x in i])
    fp, ent = units_of(W, tok, off)
    tgt, src, p, tot, ll = em(W, fp, ent, W.NU, qp, qt, i.astype(np.uint32))
    log(f'text table: {len(i)} sentence/passage pairs, log-likelihood {ll[0]:.3f} -> {ll[-1]:.3f}, {len(tgt)} entries')
    del fp, ent, tok
    T = Evidence(W)
    T.add_table(tgt, src, p, tot)
    T = T.T[0]
    g = (T['src'] != T['tgt']) & (T['sup'] >= 1.5) & (T['p'] >= 0.0001) | (T['src'] == T['tgt']) & (T['p'] != np.float32(Evidence.SELF))
    tgt, src = (T['tgt'][g].astype(np.int64), T['src'][g].astype(np.int64))
    at = {w: i for i, w in enumerate(W.stems)}
    own = np.array([at[x] for x in unpack(m['stems_b'], m['stems_o'])], np.int64)
    ns = len(own)
    mp = np.full(W.NU, -1, np.int64)
    mp[own] = np.arange(ns)
    used = np.zeros(W.S, bool)
    used[tgt] = True
    used[src[src < W.S]] = True
    new = np.nonzero(used & (mp[:W.S] < 0))[0]
    mp[new] = ns + np.arange(len(new))
    D = len(new)
    mp[W.S:W.S + 5] = ns + D + np.arange(5)
    k = np.nonzero(W.bmap >= 0)[0]
    mp[W.base_b + W.bmap[k]] = ns + D + 5 + k
    m['stems_b'], m['stems_o'] = pack(unpack(m['stems_b'], m['stems_o']) + [W.stems[i] for i in new])
    m['wr'] = np.concatenate([m['wr'], np.ones(D, np.float32)])
    for a in ('src', 'fu'):
        m[a] = m[a] + D * (m[a] >= ns)
    x = m['ment']
    low = x & 4294967295
    m['ment'] = x + D * (low >= ns)
    m.update(t_tgt=mp[tgt].astype(np.int32), t_src=mp[src].astype(np.int32), t_p=T['p'][g], t_cls=T['cls'][g])
    log('text table kept', int(g.sum()), 'entries, new stems', D)

def fit_task(E, S, Q, kind, slot, keys, hide, rs, mark_):
    """offsets and ranker of one task. keys: sorted (query<<32|document) of the answers; hide: same for documents that must not appear; mark_: queries whose answers come from labels (reported separately)"""
    qid = np.arange(Q.n, dtype=np.uint32)
    Q.kind[:] = kind
    Q.tab[:] = 0 if kind == QQ else S.tabs - 1
    nr_ = np.maximum(1, np.bincount((keys >> np.uint64(32)).astype(np.int64), minlength=Q.n))

    def drop(o_):
        l = Lists.from_matrix(o_, hide, qid)
        o = o_.copy()
        o[o != PAD] = np.where(l.y > 0, PAD, l.cd)
        return o

    def lists(k):
        O = []
        for a in range(0, Q.n, 4000):
            O.append(E.search(Q.sub(np.arange(a, min(Q.n, a + 4000))), k + 5)[0])
        return Lists.from_matrix(drop(np.concatenate(O)), keys, qid)

    def show(l, name):
        h = l.y > 0
        p = l.pos()[h]
        q = np.repeat(np.arange(Q.n), np.diff(l.cq.astype(np.int64)))[h]
        f = np.full(Q.n, 1 << 30)
        np.minimum.at(f, q, p)
        r = np.where(f < 10, 1 / (f + 1.0), 0)
        c = np.bincount(q, minlength=Q.n) / nr_
        log(f'task {kind} {name}: MRR@10 {r.mean():.4f} recall {c.mean():.4f}' + ('' if mark_.all() or not mark_.any() else f' | label-derived part MRR@10 {r[mark_].mean():.4f} recall {c[mark_].mean():.4f}'))

    def run(q, l, f0, f2, p=False):
        x = features(E, S.M, q, l, None, f0, None, None, form2=f2)
        return peers(S.W, q, l, x) if p else x

    def chunks(q, step=8000):
        for a in range(0, q.n, step):
            yield np.arange(a, min(q.n, a + step))
    # unjudged passages repeating 7+ consecutive words (or 80%) of the sentence are unknown, not wrong

    def unknown(l, x):
        return (l.y == 0) & ((x[:, 0] >= 7) | (x[:, 1] >= 0.8)) if kind != QQ else np.zeros(len(x), bool)

    def clean(l):
        return keep(l, ~unknown(l, np.concatenate([run(Q.sub(j), l.sub(j), None, None)[:, [RUNCOL,
                RUNCOL + 1]] for j in chunks(Q)]))) if kind != QQ else l
    dev1 = S.dev1
    l = clean(lists(80)).top(60)
    show(l, 'with question parameters')
    E.fit_kind(Q, l, kind, 3, first=dev1)
    E.prune(first=dev1)
    l = lists(100)
    show(l, 'after first-stage offsets')
    l = clean(l)
    E.fit_kind(Q, l.top(60), kind, 2, first=dev1)
    E.prune(first=dev1)
    l = lists(100)
    show(l, 'after two rounds')
    l = clean(l)
    E.fit_kind(Q, l.top(60), kind, 4)
    E.prune(first=dev1)
    O = [two_pass(E, S.M, Q.sub(j), 1000, 1000)[:2] for j in chunks(Q, 4000)]
    l = sample(drop(np.concatenate([o[0] for o in O])), drop(np.concatenate([o[1] for o in O])), rs)
    l.mark(keys, qid)
    of = l.off
    g = np.nonzero(l.has())[0]
    l = l.sub(g)
    of = of[l.ix]
    q = Q.sub(g)
    X = np.concatenate([run(q.sub(j), l.sub(j), S.forms[0], S.forms[1], kind in kinds.PEERS) for j in chunks(q)])
    k = ~unknown(l, X[:, [RUNCOL, RUNCOL + 1]])
    log('unknown rows left out', int((~k).sum()), 'of', len(k))
    l = keep(l, k)
    X = X[k]
    of = of[k]
    k0 = np.full(q.n, kind)
    G = Ranker().fit(X, l, k0, of, kinds_=False)
    return ({f'{slot}0_{k}': np.asarray(getattr(G, k)) for k in ('kn', 'th', 'dev', 'th2', 'head')}, q.n)

def world(W, m, tok, off):
    z = dict(W.z)
    z.update(tok=tok, off=off, cf=np.bincount(tok & VM, minlength=W.V + 1)[:W.V].astype(np.uint32))
    words = lambda k: unpack(m[k + '_b'], m[k + '_o'])
    w = World(z, dict(stems=words('stems'), ctx=words('ctx'), bigs=list(zip(words('big1'), words('big2')))))
    E, o = attach(w, m)
    S = Searcher(w, o, E)
    S.dev1 = m['dev1'].astype(np.float64)
    E.dev = m['dev'].astype(np.float64)
    E.prune(first=S.dev1)
    return (w, E, S)

def fit_statements(W, m, rp, rd, rs, n=1000000, nq=32000, nt=1500000, nl=12000):
    """W: training world; m: arrays of the finished question model, updated in place; (rp,rd): judged passages of the fit questions"""
    two = np.nonzero(np.diff(rp) >= 2)[0]
    A = rd[rp[two]]
    B = rd[rp[two] + 1]
    D = np.where(np.diff(rp)[two] > 2, rd[np.minimum(rp[two] + 2, len(rd) - 1)], -1)
    g = (A != B) & (D != B)
    A, B, D = (A[g], B[g], D[g])
    docs = np.unique(np.concatenate([rs.permutation(W.N)[:n], A, B, D[D >= 0]]))
    tok, off, hit, text = carve(W, rs, docs, None)
    # which passages provide queries is fixed first, so that the text table never sees them
    f = lambda d: np.searchsorted(docs, d)
    i = np.nonzero(hit[f(A)])[0]
    i = i[np.sort(rs.permutation(len(i))[:nq // 2])]
    j = np.nonzero(hit)[0]
    j = j[np.sort(rs.permutation(len(j))[:nq - len(i)])]
    src = np.concatenate([f(A[i]), j])
    goal = np.concatenate([f(B[i]), j])
    u = np.arange(len(src), dtype=np.uint64) << np.uint64(32)
    h = np.sort(rs.permutation(len(A))[:nl])
    if nt:
        text_table(W, m, rs, docs[np.unique(np.concatenate([src, goal, f(A[h]), f(B[h]), f(D[h][D[h] >= 0])]))], nt)
    w, E, S = world(W, m, tok, off)
    Q = Questions(w, [text(int(x)) for x in src], S.qmap)
    log('statement task', w.N, 'passages', Q.n, 'queries', len(i), 'from labels')
    r, k = fit_task(E, S, Q, ST, 's', np.sort(u | goal.astype(np.uint64)), np.sort(u[:len(i)] | src[:len(i)].astype(np.uint64)), rs,
            np.arange(Q.n) < len(i))
    m.update(r)
    # whole passages as queries, two joined where a third judged passage exists; starts from the statement offsets
    full = lambda d: b' '.join((W.word(int(v)) for v in W.tok[int(W.off[d]):int(W.off[d + 1])] & VM if v < W.V)).decode('utf8', 'replace')
    u = np.arange(len(h), dtype=np.uint64) << np.uint64(32)
    two = np.nonzero(D[h] >= 0)[0]
    Q = Questions(w, [full(A[x]) + ('. ' + full(D[x]) if D[x] >= 0 else '') + '.' for x in h], S.qmap)
    log('paragraph task', Q.n, 'queries', len(two), 'with two passages')
    E.dev[LT] = E.dev[ST]
    S.dev1[LT] = S.dev1[ST]
    E.prune(first=S.dev1)
    r, k2 = fit_task(E, S, Q, LT, 't', np.sort(u | f(B[h]).astype(np.uint64)), np.sort(np.concatenate([u | f(A[h]).astype(np.uint64),
            u[two] | f(D[h[two]]).astype(np.uint64)])), rs, np.ones(Q.n, bool))
    m.update(r)
    m.update(dev=E.dev.astype(np.float32), dev1=S.dev1.astype(np.float32))
    return dict(statement_corpus=w.N, statement_queries=len(src), statement_queries_from_labels=len(i), statement_ranker_lists=k,
            paragraph_queries=len(h), paragraph_ranker_lists=k2)

def fit_questions(W, m, tx, rp, rd, grp, rs, nq=24000):
    """documents: all stored questions. answers: differently worded questions with a common judged passage; identical wordings are hidden"""
    b = [t.replace('\x00', ' ').encode('utf8', 'replace') for t in tx]
    o = u64(csum([len(x) for x in b]))
    buf = b''.join(b)
    tok = np.zeros(len(buf) + 16, np.uint32)
    off = np.zeros(len(b) + 1, np.uint64)
    lib().tok_texts(buf, ptr(o), C.c_long(len(b)), ptr(FM), ptr(FC), ptr(W.z['vb']), ptr(W.z['vo']), C.c_uint32(W.V), ptr(tok), C.c_uint64(len(tok)),
            ptr(off), TH)
    tok = tok[:int(off[-1])].copy()
    q = np.repeat(np.arange(len(tx)), np.diff(rp))
    s = np.lexsort((q, rd))
    d, q = (rd[s], q[s])
    P = []
    # pairs sharing a passage
    for h in range(1, 12):
        k = np.nonzero(d[h:] == d[:-h])[0]
        P.append(np.stack([q[k], q[k + h]], 1))
    P = np.concatenate(P)
    P = np.concatenate([P, P[:, ::-1]])
    P = np.unique(P[grp[P[:, 0]] != grp[P[:, 1]]], axis=0)
    u = np.unique(P[:, 0])
    u = u[np.sort(rs.permutation(len(u))[:nq])]
    k = np.isin(P[:, 0], u)
    P = P[k]
    at = np.searchsorted(u, P[:, 0]).astype(np.uint64)
    G = np.argsort(grp, kind='stable')
    gp = csum(np.bincount(grp))
    ln = np.diff(gp)[grp[u]]
    ix, _ = seg(gp[grp[u]], ln)
    hide = np.sort(np.repeat(np.arange(len(u), dtype=np.uint64), ln) << np.uint64(32) | G[ix].astype(np.uint64))
    w, E, S = world(W, m, tok, off)
    Q = Questions(w, [tx[i] for i in u], S.qmap, grp=grp[u])
    log('question task', w.N, 'questions', Q.n, 'queries', len(P), 'answers')
    r, k = fit_task(E, S, Q, QQ, 'q', np.sort(at << np.uint64(32) | P[:, 1].astype(np.uint64)), hide, rs, np.ones(Q.n, bool))
    m.update(dev=E.dev.astype(np.float32), dev1=S.dev1.astype(np.float32), **r)
    return dict(question_task_queries=Q.n, question_task_answers=len(P), question_ranker_lists=k)

def fit_tasks(W, m, tx, rp, rd, grp, seed):
    m['dev1'] = np.zeros_like(m['dev'], np.float32)
    r = lambda k: np.random.RandomState(seed * 1000 + k)
    info = fit_statements(W, m, rp, rd, r(4))
    info.update(fit_questions(W, m, tx, rp, rd, grp, r(5)))
    return info
