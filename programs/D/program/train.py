"""Cross-fitted training: every fit question gets evidence from pair tables that never saw its text group."""
from rank import *
import pickle
FOLDS = 4

def norm(t):
    return ' '.join(re.findall('[a-z0-9]+', t.lower()))

def softmax(sc, cq):
    a = np.asarray(cq).astype(np.int64)
    q = np.repeat(np.arange(len(a) - 1), np.diff(a))
    mx = np.full(len(a) - 1, -1e+30)
    np.maximum.at(mx, q, sc)
    e = np.exp(sc - mx[q])
    return (e / np.bincount(q, weights=e, minlength=len(a) - 1)[q]).astype(np.float32)

def read(train, W):
    """questions with at least one judged passage; positives as internal document numbers"""
    T = [json.loads(x) for x in open(Path(train) / 'queries.jsonl', encoding='utf8')]
    rel = {}
    for x in open(Path(train) / 'qrels.tsv', encoding='utf8'):
        q, d, r = x.rstrip('\n').split('\t')
        if int(r) > 0:
            rel.setdefault(q, []).append(d.encode())
    need = {d for v in rel.values() for d in v}
    inv = np.zeros(W.N, np.int64)
    inv[W.z['perm']] = np.arange(W.N)
    at = {b: int(inv[i]) for i, b in enumerate(unpack(W.z['idb'], W.z['ido'])) if b in need}
    tx = []
    R = []
    for t in T:
        p = [at[d] for d in rel.get(t['id'], []) if d in at]
        if p:
            tx.append(t['text'])
            R.append(p)
    return (tx, R)

class Cache:
    """development only: reuse finished stages when a cache directory is given"""

    def __init__(s, d):
        s.d = None if not d else Path(d)

    def __call__(s, name, fn):
        if s.d is None:
            return fn()
        f = s.d / (name + '.pkl')
        if f.exists():
            log('cached', name)
            return pickle.load(open(f, 'rb'))
        v = fn()
        s.d.mkdir(parents=True, exist_ok=True)
        pickle.dump(v, open(f, 'wb'), protocol=5)
        return v

def mine(E, Q, k, keys, qid, chunk=20000):
    """top-k lists of every question under its own table, with scores and relevance flags"""
    O = []
    S = []
    for a in range(0, Q.n, chunk):
        o, s = E.search(Q.sub(np.arange(a, min(Q.n, a + chunk))), k)
        O.append(o)
        S.append(s)
        if a // chunk % 5 == 4:
            log('mined', a + chunk)
    o, s = (np.concatenate(O), np.concatenate(S))
    l = Lists.from_matrix(o, keys, qid)
    l.s = s[o != PAD]
    return l

def quality(l, rel_n, name):
    h = l.y > 0
    p = l.pos()[h]
    q = np.repeat(np.arange(len(l.cq) - 1), np.diff(l.cq.astype(np.int64)))[h]
    f = np.full(len(l.cq) - 1, 1 << 30)
    np.minimum.at(f, q, p)
    r = lambda k: float((np.bincount(q[p < k], minlength=len(f)) / rel_n).mean())
    t = 'MRR@10 %.4f R@100 %.4f R@1000 %.4f' % (np.where(f < 10, 1 / (f + 1.0), 0).mean(), r(100), r(1000))
    log(name, t)
    return t

def train(corpus, data, out, seed, hold=0, cache=None, cfg=None):
    """hold: per-mille of text groups kept out for development runs (0 in official runs)"""
    cfg = {**dict(mine0=48000, struct=120000, pair_its=6, rank=120000, k2=1000, second_stage=True, tasks=True),
            **(json.loads((HERE / 'config.json').read_text()) if (HERE / 'config.json').exists() else {}), **(cfg or {})}
    ck = Cache(cache)
    rng = lambda k: np.random.RandomState(seed * 1000 + k)
    z = ck('tok', lambda: tokenise(corpus, '.'))
    W = World(z)
    log('world', W.N, 'docs', W.V, 'words', W.S, 'stems')
    tx, R = read(data, W)
    nt = [norm(t) for t in tx]
    hv = np.array([int(hashlib.sha256(('s0:' + t).encode()).hexdigest()[:12], 16) % 1000 for t in nt])
    fold = np.array([int(hashlib.sha256((f'f{seed}:' + t).encode()).hexdigest()[:12], 16) % FOLDS for t in nt])
    u = {}
    grp = np.array([u.setdefault(t, len(u)) for t in nt], np.uint32)
    held = np.nonzero(hv < hold)[0]
    keep = np.nonzero(hv >= hold)[0]
    info = dict(corpus_documents=W.N, questions=len(keep), judged_pairs=int(sum((len(R[i]) for i in keep))), held_out=len(held))
    log(info)
    tH = [tx[i] for i in held]
    RH = [R[i] for i in held]
    gH = grp[held]
    tx = [tx[i] for i in keep]
    R = [R[i] for i in keep]
    fold = fold[keep]
    grp = grp[keep]
    n = len(tx)
    rp = csum([len(r) for r in R])
    rd = np.array([d for r in R for d in r], np.int64)
    first = rd[rp[:-1]].astype(np.uint32)
    qid = np.arange(n, dtype=np.uint32)
    keys = np.sort(np.repeat(np.arange(n, dtype=np.uint64), np.diff(rp)) << np.uint64(32) | rd.astype(np.uint64))
    # frequent adjacent word pairs of judged passages become extra document units
    ix, o = seg(W.off[np.unique(rd)].astype(np.int64), np.diff(W.off.astype(np.int64))[np.unique(rd)])
    t = W.tok[ix]
    v = (t & VM).astype(np.uint64)
    m = (t[1:] >> 26 & 7 != 2) & (v[:-1] < W.V) & (v[1:] < W.V)
    m[o[1:-1] - 1] = False
    key, c = np.unique((v[:-1] << np.uint64(24) | v[1:])[m], return_counts=True)
    key = key[c >= 30]
    sw = lambda i: W.z['vb'][int(W.z['vo'][i]):int(W.z['vo'][i + 1])].tobytes()
    bigs = [(sw(int(k) >> 24), sw(int(k) & VM)) for k in key]
    W.set_bigrams(bigs)
    log('phrases', len(bigs))
    su = W.analyse(tx)[2]
    c = np.bincount(su[su < W.V], minlength=W.V + 1)
    qw = np.argsort(-c, kind='stable')[:NQC]
    qmap = np.full(W.V + 1, NQC, np.int64)
    qmap[qw] = np.arange(NQC)
    qwords = [sw(int(i)) for i in qw]
    Q = Questions(W, tx, qmap, fold, grp)
    fx, ex = W.fwd(None)
    log('questions analysed', Q.n)
    E = Evidence(W)

    def tables():
        r = []
        for k in range(FOLDS + 1):
            i = np.nonzero(fold != k)[0]
            q = Q.sub(i)
            *a, ll = em(W, fx, ex, W.NU, q.qp, q.qt, first[i])
            r.append(a)
            log(f'EM table {k}: {len(i)} pairs, log-likelihood {ll[0]:.3f} -> {ll[-1]:.3f}, {len(a[0])} entries')
        return r
    for a in ck('em', tables):
        E.add_table(*a)
    E.stack()
    snap = lambda: dict(al=E.al, be=E.be, dg=E.dg, th=E.th, dev=E.dev, V=E.V.copy(), w=E.w.copy(), r=[T['r'].copy() for T in E.T],
            wr=[T['wr'].copy() for T in E.T])

    def put(d):
        for k in ('al', 'be', 'dg', 'th', 'dev'):
            setattr(E, k, d[k].copy())
        E.V[:] = d['V']
        E.w[:] = d['w']
        for T, r, w in zip(E.T, d['r'], d['wr']):
            T['r'], T['wr'] = (r.copy(), w.copy())

    def s1():
        E.index()
        E.prune(1.0)
        i = np.sort(rng(1).permutation(n)[:cfg['mine0']])
        q = Q.sub(i)
        l = mine(E, q, 60, keys, i)
        quality(l, np.diff(rp)[i], 'start lists')
        E.fit_shared(q, l, 5, ' A')
        E.index()
        E.prune(1.0)
        l = mine(E, q, 100, keys, i)
        quality(l, np.diff(rp)[i], 'after structure A')
        E.fit_shared(q, l.top(60), 3, ' B')
        return snap()
    put(ck('s1', s1))

    def s2():
        E.index()
        E.prune(1.0)
        l = mine(E, Q, 100, keys, qid)
        quality(l, np.diff(rp), 'lists for pair scaling')
        return l
    l = ck('l1', s2)

    def s3():
        y = l.y.copy()
        q = np.repeat(np.arange(n), np.diff(l.cq.astype(np.int64)))
        y[(y > 0) & (l.cd == first[q])] = 2
        a = Lists(l.cq, l.cd, y)
        a = a.top(80)
        ok = a.has()
        for k in range(FOLDS + 1):
            i = np.nonzero(ok & (fold != k))[0]
            E.fit_pairs(k, Q.sub(i), a.sub(i), cfg['pair_its'])
        info['pair_scaling_lists'] = int(ok.sum())
        i = np.sort(rng(2).permutation(np.nonzero(l.has())[0])[:cfg['struct']])
        E.fit_shared(Q.sub(i), l.top(60).sub(i), 2, ' C')
        return snap()
    put(ck('s3', s3))
    if not cfg['second_stage']:
        if out:
            save_model(out, W, E, None, None, None, None, None, bigs, qwords, info, rp, rd)
        return E
    E.index()
    E.add_assoc(ck('assoc', E.companions))

    def s4():
        E.prune(0.5)
        l = mine(E, Q, 120, keys, qid)
        quality(l, np.diff(rp), 'cross-fitted lists')
        return l
    l = ck('l2', s4)

    def s5():
        a = l.top(60)
        i = np.nonzero(a.has())[0]
        q, a = (Q.sub(i), a.sub(i))
        info['structure_lists'] = len(i)
        E.fit_shared(q, a, 2, ' D')
        E.fit_second(q, a)
        return snap()
    put(ck('s5', s5))
    E.index()
    E.prune()
    M = memory(W, Q, rp, rd, grp)
    form = form_tables(W, fx, ex, Q, l, softmax(l.s, l.cq), FOLDS)
    kc = np.bincount(np.unique(rd * (1 << 32) + grp[np.repeat(np.arange(n), np.diff(rp))]) >> 32, minlength=W.N)
    log('answer forms and memory ready')

    def s6():
        """ranker lists: head of both passes plus a weighted sample of the tail; only lists that contain a judged passage"""
        rs = rng(3)
        i = np.sort(rs.permutation(n)[:cfg['rank']])
        L_ = []
        I = []
        for a in range(0, len(i), 4000):
            j = i[a:a + 4000]
            o1, o2, _ = two_pass(E, M, Q.sub(j), cfg['k2'], cfg['k2'])
            l = sample(o1, o2, rs)
            l.mark(keys, j)
            ok = np.nonzero(l.has())[0]
            x = l.sub(ok)
            x.off = l.off[x.ix]
            L_.append(x)
            I.append(j[ok])
            if a // 4000 % 5 == 0:
                log('ranker lists', a + len(j), 'with positives', sum((len(c) for c in I)))
        r = Lists(csum(np.concatenate([np.diff(x.cq.astype(np.int64)) for x in L_])), np.concatenate([x.cd for x in L_]),
                np.concatenate([x.y for x in L_]))
        return (np.concatenate(I), r, np.concatenate([x.off for x in L_]))
    i6, l6, of = ck('r6', s6)
    info.update(em_pairs_per_table=[int((fold != k).sum()) for k in range(FOLDS + 1)], form_and_claim_questions=int(l.has().sum()),
            stored_questions=n, ranker_sampled=min(n, cfg['rank']), ranker_lists=len(i6), ranker_rows=len(l6.cd))
    a6 = l6.cq.astype(np.int64)

    def feats(q0, l, fn, claims=None, form2=None, labels=True, step=10000):
        """features of many lists in chunks; fn(chunk start row, lists, questions, matrix). labels=False: nothing derived from other questions' judgements"""
        c = l.cq.astype(np.int64)
        for a in range(0, q0.n, step):
            j = np.arange(a, min(q0.n, a + step))
            q = q0.sub(j)
            m = l.sub(j)
            fn(int(c[a]), m, q, features(E, M, q, m, M.similar(q) if labels else None, form, claims, kc[m.cd] - (m.y > 0) > 0 if labels else None,
                    form2=form2))
    q6 = Q.sub(i6)

    def rows(claims=None, form2=None, labels=True):
        X = np.zeros((len(l6.cd), NFEAT), np.float32)
        feats(q6, l6, lambda a, m, q, x: X.__setitem__(slice(a, a + len(x)), x), claims, form2, labels)
        return X

    def scored(G, q0, l):
        sc = np.zeros(len(l.cd), np.float32)
        feats(q0, l, lambda a, m, q, x: sc.__setitem__(slice(a, a + len(x)), G.score(x, m.cq, q.kind, head=False)), labels=False)
        return sc

    def test(name, ranker, claims, form2, labels=True):
        S = type('S', (), {})()
        S.E, S.M, S.G, S.form, S.form2, S.claims, S.known, S.tab, S.labels = (E, M, ranker, form, form2, claims, kc > 0, FOLDS, labels)
        if len(held):
            evaluate(S, W, tH, RH, gH, qmap, name)
        return S
    # preliminary ranker without any label-derived cross-question feature: its posteriors give competition statistics and residual answer forms
    X = ck('x0', lambda: rows(labels=False))
    log('ranker matrix', X.shape)
    G0 = ck('gam0', lambda: Ranker().fit(X, l6, q6.kind, of))
    del X
    test('holdout, preliminary ranker', G0, None, None, False)
    form2 = form_tables(W, fx, ex, Q, l, softmax(ck('s0', lambda: scored(G0, Q, l)), l.cq), FOLDS)
    l60 = l.top(60)

    def compete():
        """table k: how strongly the questions outside fold k, scored with table k, claim each document (no influence of fold k's judgements)"""
        r = []
        for k in range(FOLDS + 1):
            i = np.nonzero(fold != k)[0]
            q = Q.sub(i)
            q.tab[:] = k
            m = l60.sub(i)
            r.append(claims_of(m, scored(G0, q, m), i, W.N))
            log('claims under table', k)
        return r
    claims = ck('claims', compete)
    X = ck('x1', lambda: rows(claims, form2))
    G = ck('gam1', lambda: Ranker().fit(X, l6, q6.kind, of))
    del X
    S = test('holdout, final ranker', G, claims, form2)
    if out:
        save_model(out, W, E, M, G, form[FOLDS * kinds.NK:], form2[FOLDS * kinds.NK:], claims[FOLDS], bigs, qwords, info, rp, rd)
    if out and cfg['tasks']:
        from tasks import fit_tasks
        del l, l6, of
        m = {f.stem: np.load(f) for f in Path(out).glob('*.npy')}
        info.update(fit_tasks(W, m, tx, rp, rd, grp, seed))
        [np.save(Path(out) / f'{k}.npy', v) for k, v in m.items()]
        (Path(out) / 'info.json').write_text(json.dumps(info, indent=1))
        log('extra tasks saved', info)
    return S

def memory(W, Q, rp, rd, grp):
    a = W.fps[rd].astype(np.int64)
    ix, o = seg(a, W.fps[rd + 1].astype(np.int64) - a)
    return Memory(W, Q.qp, Q.qt, rp, o, W.ents[ix], rd, grp)

def rank_batch(S, Q, k1=1000, k2=2000):
    o1, o2, nb = two_pass(S.E, S.M, Q, k1, k2)
    l = union(o1, o2)
    X = features(S.E, S.M, Q, l, nb if S.labels else None, S.form, S.claims, S.known[l.cd] if S.labels else None, form2=S.form2)
    return (l, S.G.score(X, l.cq, Q.kind), X)

def evaluate(S, W, tx, R, grp, qmap, name='holdout', k=1000):
    keys = np.sort(np.array([i << 32 | d for i, r in enumerate(R) for d in r], np.uint64))
    T = []
    for a in range(0, len(tx), 2000):
        i = np.arange(a, min(len(tx), a + 2000))
        q = Questions(W, [tx[j] for j in i], qmap, S.tab, grp[i])
        l, sc, _ = rank_batch(S, q)
        o = order(sc, l.cq)
        l = Lists(l.cq, l.cd[o])
        l.mark(keys, i)
        T.append((l, np.array([len(R[j]) for j in i])))
    y = Lists(csum(np.concatenate([np.diff(t[0].cq.astype(np.int64)) for t in T])), np.concatenate([t[0].cd for t in T]),
            np.concatenate([t[0].y for t in T]))
    return quality(y, np.concatenate([t[1] for t in T]), name)

def save_model(out, W, E, M, G, form, form2, claims, bigs, qwords, info, rp, rd):
    """everything is keyed by word strings or content fingerprints, never by document numbers. M is None for a first-stage-only model"""
    T = E.T[-1]
    m = (T['cls'] < 256) & ~((T['src'] == T['tgt']) & (T['r'] == 1) & (T['p'] == np.float32(E.SELF)))
    S = W.S
    used = np.zeros(S, bool)
    used[T['tgt'][m]] = True
    s = T['src'][m]
    used[s[s < S]] = True
    used[T['wr'] != 1] = True
    if M:
        e = M.ment & VM
        used[M.qt] = used[e[e < S]] = True
        form2 = np.zeros_like(form) if form2 is None else form2
        keepf = np.maximum(np.abs(form).max(0), np.abs(form2).max(0)) > 0.01
        used |= keepf[:S]
    ids = np.nonzero(used)[0]
    mp = np.full(W.NU, -1, np.int64)
    mp[ids] = np.arange(len(ids))
    mp[S:] = len(ids) + np.arange(W.NU - S)
    d = dict(al=E.al, be=E.be, dg=E.dg, th=E.th, dev=E.dev.astype(np.float32), tgt=mp[T['tgt'][m]], src=mp[s], p=T['p'][m], r=T['r'][m],
            cls=T['cls'][m], wr=T['wr'][ids], stage=np.array(2 if M else 1))
    if M:
        f = np.nonzero(keepf)[0]
        fp = W.prints()
        oc = occurrence(fp)
        c = np.nonzero(claims[0][:, 0] != PAD)[0]
        d.update(qp=M.qp, qt=mp[M.qt], pp=M.pp, mfp=M.mfp, ment=mp[e] | (M.ment >> 24).astype(np.int64) << 32, grp=M.grp, **{f'g0_{k}': getattr(G,
                k) for k in ('kn', 'th', 'dev', 'th2', 'head')}, fu=mp[f], fv=form[:, f].astype(np.float16), fv2=form2[:, f].astype(np.float16),
                mprint=fp[rd], mocc=oc[rd], cprint=fp[c], cocc=oc[c], cq=claims[0][c], cp=claims[1][c])
    for k, v in (('stems', [W.stems[i] for i in ids]), ('ctx', W.cw), ('qwords', qwords), ('big1', [b[0] for b in bigs]), ('big2',
            [b[1] for b in bigs])):
        d[k + '_b'], d[k + '_o'] = pack(v)
    for k, v in d.items():
        np.save(Path(out) / f'{k}.npy', np.asarray(v))
    (Path(out) / 'info.json').write_text(json.dumps(info, indent=1))
    log('model saved', info)

def occurrence(fp):
    """rank of each document among documents with identical content"""
    o = np.argsort(fp, kind='stable')
    f = fp[o]
    st = np.concatenate([[True], f[1:] != f[:-1]])
    i = np.arange(len(fp))
    r = np.empty(len(fp), np.int64)
    r[o] = i - np.maximum.accumulate(np.where(st, i, 0))
    return r.astype(np.uint16)
