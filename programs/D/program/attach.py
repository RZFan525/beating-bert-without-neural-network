"""Bring a trained model to a (new) corpus: the trained pair table is re-based on this corpus' background; companions, rarity and spelling variants are estimated here without labels."""
from rank import *
ED = 'ptr post aw tp src V cls w wc al be dg dev'.split()

def questions_only(W):
    """texts of at most 40 words whose first and last sentence both open like a question"""
    lead = W.surface([x.encode() for x in sorted(kinds.LEAD)])
    a = W.off.astype(np.int64)
    n = np.diff(a)
    st = np.nonzero(W.tok >> 26 & 7 == 2)[0]
    q = np.isin(W.tok & VM, lead[lead != PAD]) if len(W.tok) else np.zeros(1, bool)
    last = np.maximum(st[np.maximum(np.searchsorted(st, a[1:]) - 1, 0)] if len(st) else 0, a[:-1])
    f = lambda i: q[np.minimum(i, len(q) - 1)]
    return ((n > 0) & (n <= 40) & f(a[:-1]) & f(last)).astype(np.uint8)

def attach(W, m):
    """W: World whose vocabulary already contains the model's stems (W.mmap) and phrases (W.bmap); m: model arrays. returns the evidence model and all other arrays needed for search"""
    E = Evidence(W)
    [setattr(E, k, m[k].copy()) for k in ('al', 'be', 'dg', 'th', 'dev')]
    um = np.concatenate([W.mmap, W.S + np.arange(5), np.where(W.bmap >= 0, W.base_b + W.bmap, -1)])
    src = um[m['src']]
    ok = src >= 0
    w = np.ones(W.S, np.float32)
    w[W.mmap] = m['wr']
    w *= np.exp(E.parts(E.th)[4]).astype(np.float32)[E.wc]
    E.add_table(W.mmap[m['tgt'][ok]], src[ok], m['p'][ok].astype(np.float64), None, m['cls'][ok], m['r'][ok], w, mixed=True)
    # second table: declarative queries
    if 't_tgt' in m:
        src = um[m['t_src']]
        ok = src >= 0
        E.add_table(W.mmap[m['t_tgt'][ok]], src[ok], m['t_p'][ok].astype(np.float64), None, m['t_cls'][ok], np.ones(int(ok.sum()), np.float32), None,
                mixed=True)
    E.stack()
    E.tails()
    E.index()
    if m['stage'] > 1:
        E.add_assoc(E.companions())
    log('pairs', len(E.src), 'postings', len(E.post))
    o = dict(stage=m['stage'], qw_b=m['qwords_b'], qw_o=m['qwords_o'], **{k: getattr(E, k) for k in ED})
    if m['stage'] > 1:
        fp = W.prints()
        r = np.argsort(fp, kind='stable')
        f = fp[r]

        def find(pr, oc):
            i = np.searchsorted(f, pr) + oc.astype(np.int64)
            ok = i < len(f)
            ok[ok] = f[i[ok]] == pr[ok]
            z = np.full(len(pr), PAD, np.uint32)
            z[ok] = r[i[ok]]
            return z
        md = find(m['mprint'], m['mocc'])
        x = m['ment']
        cd = find(m['cprint'], m['cocc'])
        g = cd != PAD
        cq = np.full((W.N, KC), PAD, np.uint32)
        cp = np.full((W.N, KC), -1000000000.0, np.float32)
        cq[cd[g]] = m['cq'][g]
        cp[cd[g]] = m['cp'][g]
        known = np.zeros(W.N, np.uint8)
        known[md[md != PAD]] = 1
        log('stored passages present', int((md != PAD).sum()), 'documents with claims', int(g.sum()))
        fu = um[m['fu']]
        h = fu >= 0
        o.update(qt=W.mmap[m['qt']].astype(np.uint32), ment=um[x & 4294967295].astype(np.uint32) | (x >> 32).astype(np.uint32) << 24, mdoc=md, cq=cq,
                cp=cp, known=known, fu=fu[h], fv=m['fv'][:, h], fv2=m['fv2'][:, h], **{k: m[k] for k in ('qp', 'pp', 'mfp', 'grp')}, **{k: v for k,
                v in m.items() if k[:3] in ('g0_', 's0_', 'q0_', 't0_') or k == 'dev1'})
        o['isq'] = questions_only(W)
    return (E, o)

class Searcher:
    """everything needed to rank documents for a question on one corpus"""

    def __init__(s, W, m, E=None):
        s.W, s.m = (W, m)
        if E is None:
            E = object.__new__(Evidence)
            E.W, E.NT, E.T, E.D = (W, W.S, [0], m['dev'].shape[1])
            [setattr(E, k, m[k]) for k in ED]
            E.tgt = np.repeat(np.arange(len(E.tp) - 1), np.diff(E.tp.astype(np.int64)))
        s.E = E
        E.tails()
        E.prune(first=m.get('dev1'))
        w = W.surface(unpack(m['qw_b'], m['qw_o']))
        s.qmap = np.full(W.V + 1, NQC, np.int64)
        ok = w != PAD
        s.qmap[w[ok]] = np.nonzero(ok)[0]
        s.two = m['stage'] > 1
        s.route = 's0_th' in m
        s.tabs = (len(E.tp) - 1) // W.S
        if s.two:
            s.M = Memory(W, *[m[k] for k in ('qp', 'qt', 'pp', 'mfp', 'ment', 'mdoc', 'grp')])
            s.G = {k: Ranker.of(m, p) for k, p in ((0, 'g0_'), (kinds.ST, 's0_'), (kinds.QQ, 'q0_'), (kinds.LT, 't0_')) if p + 'th' in m}
            s.form = np.zeros((2, kinds.NK, W.NU), np.float32)
            s.form[0][:, m['fu']] = m['fv']
            s.form[1][:, m['fu']] = m['fv2']
            s.forms = [list(f) * s.tabs for f in s.form]

    def ask(s, text, k):
        W = s.W
        Q = Questions(W, [text], s.qmap, route=s.route)
        k = int(k)
        if k <= 0 or not len(Q.qt):
            return []
        if Q.kind[0] in (kinds.ST, kinds.LT):
            Q.tab[:] = s.tabs - 1
        if not s.two:
            o = s.E.search(Q, min(W.N, k), inner=1)[0][0]
            return W.ids(o[o != PAD])
        go = lambda: two_pass(s.E, s.M, Q, min(W.N, max(1000, k)), min(W.N, max(2000, 2 * k)), inner=1)
        o1, o2, nb = go()
        t = o1[0, :20]
        t = t[t != PAD]
        # what was found are questions, not answers
        if len(t) and kinds.QQ in s.G and (Q.kind[0] < kinds.ST) and (s.m['isq'][t].mean() > 0.5):
            Q.kind[:] = kinds.QQ
            o1, o2, nb = go()
        l = union(o1, o2)
        same = np.zeros(0, np.uint32)
        # a text used as a query may itself be in the corpus: it comes first, the others are ranked as if it were absent
        if Q.kind[0] >= kinds.ST:
            c = identical(W, Q, l)
            same, l = (l.cd[c], Lists(csum([(~c).sum()]), l.cd[~c]))
        if not len(l.cd):
            return W.ids(same[:k])
        X = features(s.E, s.M, Q, l, nb, s.forms[0], [(s.m['cq'], s.m['cp'])] * s.tabs, s.m['known'][l.cd], split=TH, form2=s.forms[1])
        g = int(Q.kind[0]) if Q.kind[0] >= kinds.ST else 0
        if g in kinds.PEERS:
            X = peers(W, Q, l, X)
        return W.ids(np.concatenate([same, l.cd[order(s.G[g].score(X, l.cq, Q.kind), l.cq)]])[:k])
