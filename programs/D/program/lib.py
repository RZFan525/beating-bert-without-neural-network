"""Shared machinery: native code, token store, evidence model, retrieval passes, additive ranker. No neural components."""
import os
TH = int(os.environ.get('NR_TH', min(16, len(os.sched_getaffinity(0)))))
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, str(TH))
import ctypes as C, hashlib, json, re, subprocess, sys, time, unicodedata
from pathlib import Path
import numpy as np, scipy.linalg as sl
HERE = Path(__file__).resolve().parent
T0 = time.time()
PAD = 4294967295
VM = 16777215

def log(*a):
    print('[%6.0fs]' % (time.time() - T0), *a, file=sys.stderr, flush=True)

def ptr(a):
    return None if a is None else a.ctypes.data_as(C.c_void_p)

def u64(a):
    return np.ascontiguousarray(a, np.uint64)

def f32(a):
    return np.ascontiguousarray(a, np.float32)

def csum(x):
    return np.concatenate([[0], np.cumsum(np.asarray(x, np.int64))])
L = None
F = dict(pos=0, sent=16, next=32, prev=3040, case=6048, tf=6112, len=6120, kind=6136, bpos=6140, blen=6156, n=6172)
NAL = F['n']

def compile_to(d):
    so = Path(d) / 'nr.so'
    subprocess.run([os.getenv('CXX', 'g++'), *'-O3 -std=c++17 -fPIC -shared -fopenmp -mavx2 -mfma -mbmi2 -mpopcnt -fno-math-errno'.split(), *map(str,
            sorted(HERE.glob('*.cpp'))), '-o', str(so)], check=True, stdout=sys.stderr)
    return use(so)

def use(so):
    global L
    L = C.CDLL(str(so))
    for f in ('spell_pairs', 'an_speller'):
        getattr(L, f).restype = None
    for f in ('tok_texts', 'prep_corpus', 'fwd_build', 'ctx_fwd', 'm1_size', 'm1_export', 'irls_dim', 'an_run'):
        getattr(L, f).restype = C.c_long
    L.m1_train.restype = C.c_void_p
    L.an_new.restype = C.c_void_p
    x = np.zeros(11, np.int32)
    L.layout(ptr(x))
    assert dict(zip(F, map(int, x))) == F
    return L

def fold_tables():
    N = 12288
    m = np.zeros((N, 4), np.uint8)
    c = np.zeros(N, np.uint8)
    for cp in range(128, N):
        ch = chr(cp)
        cat = unicodedata.category(ch)
        d = ''.join((x for x in unicodedata.normalize('NFKD', ch.casefold()) if not unicodedata.combining(x)))
        if cat[0] == 'M' or cat == 'Cf' or cp == 173:
            c[cp] = 3
            continue
        if cat[0] in 'LN' and d and d.isascii() and d.isalnum() and (len(d) <= 3) and (cat != 'No') or (cat == 'No' and len(d) == 1 and d.isascii() and d.isdigit()):
            b = d.lower().encode()
            m[cp, :len(b)] = list(b)
        elif cat[0] == 'L':
            c[cp] = 1
    for ch, r in {'æ': 'ae', 'œ': 'oe', 'ø': 'o', 'đ': 'd', 'ð': 'd', 'þ': 'th', 'ł': 'l', 'ı': 'i', 'Æ': 'ae', 'Œ': 'oe', 'Ø': 'o', 'Đ': 'd',
            'Ł': 'l'}.items():
        m[ord(ch)] = 0
        b = r.encode()
        m[ord(ch), :len(b)] = list(b)
        c[ord(ch)] = 0
    for cp in (700, 712, 716, 720, 697, 698):
        m[cp] = 0
        c[cp] = 3
    m[186] = 0
    m[170] = 0
    c[186] = 0
    c[170] = 0
    return (m, c)
FM, FC = fold_tables()
NCTX = 3000
NB = 120
NW = 48
NCL = 16 + 240 * 3

class CC(C.Structure):
    _fields_ = [('tok', C.c_void_p), ('off', C.c_void_p), ('N', C.c_long), ('stem', C.c_void_p), ('V', C.c_uint32), ('S', C.c_uint32), ('isnum',
            C.c_void_p), ('idfb', C.c_void_p), ('ctxid', C.c_void_p), ('bkey', C.c_void_p), ('bval', C.c_void_p), ('bmask', C.c_uint64), ('base_b',
            C.c_uint32), ('ub', C.c_void_p), ('ls', C.c_float), ('lp', C.c_float)]

def pack(strs):
    o = csum([len(x) for x in strs]).astype(np.uint64)
    return (np.frombuffer(b''.join(strs) or b'\x00', np.uint8).copy(), o)

def unpack(p, o):
    b = p.tobytes()
    o = o.astype(np.int64)
    return [b[o[i]:o[i + 1]] for i in range(len(o) - 1)]

def tokenise(corpus, d):
    """corpus.jsonl -> token store in a fixed-seed random document order (file order carries no signal)."""
    d = Path(d)
    n = L.prep_corpus(os.fsencode(corpus), ptr(FM), ptr(FC), os.fsencode(d), TH)
    if n <= 0:
        raise RuntimeError('cannot read corpus')
    tok = np.fromfile(d / 'tok.u32', np.uint32)
    off = np.fromfile(d / 'off.u64', np.uint64)
    tl = np.fromfile(d / 'tlen.u16', np.uint16)
    perm = np.random.RandomState(0).permutation(n).astype(np.uint32)
    a = np.zeros(len(tok), np.uint32)
    o = np.zeros(n + 1, np.uint64)
    t = np.zeros(n, np.uint16)
    L.permute(ptr(tok), ptr(off), ptr(tl), C.c_long(n), ptr(perm), ptr(a), ptr(o), ptr(t), TH)
    return dict(tok=a, off=o, tlen=t, perm=perm, **{k: np.fromfile(d / f, ty) for k, f, ty in (('vb', 'vocab.bin', np.uint8), ('vo', 'vocab.off',
            np.uint64), ('cf', 'cf.u32', np.uint32), ('stem', 'stem.u32', np.uint32), ('sb', 'svocab.bin', np.uint8), ('so', 'svocab.off', np.uint64),
             ('idb', 'ids.bin', np.uint8), ('ido', 'ids.off', np.uint64))})

def lenbins(n):
    return np.searchsorted([8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 224, 400], n, side='right').astype(np.uint8)

class World:
    """token store + vocabulary unified with the model's stems; computes all corpus statistics"""

    def __init__(s, z, model=None):
        s.z = z
        s.tok, s.off, s.cf = (z['tok'], z['off'], z['cf'])
        s.N = len(s.off) - 1
        s.V = len(z['vo']) - 1
        st = unpack(z['sb'], z['so'])
        s.Sc = len(st)
        mst = [] if model is None else model['stems']
        idx = {w: i for i, w in enumerate(st)}
        s.mmap = np.zeros(len(mst), np.int64)
        for i, w in enumerate(mst):
            j = idx.get(w)
            if j is None:
                j = idx[w] = len(st)
                st.append(w)
            s.mmap[i] = j
        s.stems = st
        s.S = len(st)
        s.stem = np.ascontiguousarray(z['stem'], np.uint32)
        s.sb, s.so = pack(st)
        s.surf = None
        s.isnum = np.zeros(max(1, s.V), np.uint8)
        vb, vo = (z['vb'].tobytes(), z['vo'].astype(np.int64))
        first = z['vb'][vo[:-1]] if s.V else np.zeros(0, np.uint8)
        for i in np.nonzero((first >= 48) & (first <= 57))[0]:
            w = vb[vo[i]:vo[i + 1]]
            if w.replace(b'.', b'', 1).isdigit():
                s.isnum[i] = 2 if len(w) == 4 and w.isdigit() and (b'1000' <= w <= b'2100') else 1
        s.len = np.maximum(1, np.diff(s.off.astype(np.int64))).astype(np.float32)
        s.avgdl = float(s.len.mean())
        s.lb = lenbins(np.diff(s.off.astype(np.int64)))
        s.fps = np.zeros(s.N + 1, np.uint64)
        a = [ptr(s.tok), ptr(s.off), C.c_long(s.N), ptr(s.stem), C.c_uint32(s.V), C.c_uint32(s.S), ptr(s.isnum), ptr(s.fps)]
        n = L.fwd_build(*a, None, TH)
        s.ents = np.zeros(max(1, n), np.uint32)
        L.fwd_build(*a, ptr(s.ents), TH)
        s.df = np.bincount(s.ents[:n] & VM, minlength=s.S + 5)[:s.S + 5]
        s.ub = np.clip(np.floor(np.log2(s.N / np.maximum(1, s.df))), 0, 15).astype(np.uint8)
        s.idf = f32(np.log(1 + (s.N - s.df + 0.5) / (s.df + 0.5)))
        s.sidf = f32(np.log(1 + s.N / (np.minimum(s.cf, s.N) + 0.5))) if s.V else np.zeros(1, np.float32)
        s.pcs = (np.bincount(s.stem, weights=s.cf, minlength=s.S) + 0.5) / max(1.0, float(s.cf.sum()))
        s.pu = f32(np.maximum(s.pcs[:s.S], 1e-12))
        s.nrm = np.zeros(s.N + 1, np.float32)
        L.doc_norms(ptr(s.fps), ptr(s.ents), ptr(s.idf), C.c_uint32(s.S), C.c_long(s.N), ptr(s.nrm), TH)
        s.cw = [vb[vo[i]:vo[i + 1]] for i in range(min(NCTX, s.V))] if model is None else model['ctx']
        s.an = C.c_void_p(L.an_new(ptr(z['vb']), ptr(z['vo']), C.c_uint32(s.V), ptr(s.sb), ptr(s.so), C.c_uint32(s.S), ptr(FM), ptr(FC)))
        s.sdf = s.df[:s.S].astype(np.float64).copy()
        s.wcf = s.cf.astype(np.float64).copy() if s.V else np.zeros(1)
        s.speller()
        s.ctxid = np.full(max(1, s.V), NCTX, np.uint32)
        j = s.surface(s.cw)
        ok = j != PAD
        s.ctxid[j[ok]] = np.nonzero(ok)[0]
        s.idfb = s.ub[s.stem] if s.V else np.zeros(1, np.uint8)
        s.set_bigrams([] if model is None else model['bigs'])

    def speller(s):
        L.an_speller(s.an, ptr(s.wcf), C.c_double(max(3.0, s.N / 200000)), ptr(s.stem))

    def word(s, i):
        return s.z['vb'][int(s.z['vo'][i]):int(s.z['vo'][i + 1])].tobytes()

    def surface(s, words):
        b, o = pack(words)
        r = np.zeros(max(1, len(words)), np.uint32)
        L.surf_lookup(s.an, ptr(b), ptr(o), C.c_long(len(words)), ptr(r))
        return r[:len(words)]

    def set_bigrams(s, pairs):
        """pairs: list of (bytes,bytes) surface words; the ones absent from this corpus are dropped"""
        a = s.surface([p[0] for p in pairs]).astype(np.uint64)
        b = s.surface([p[1] for p in pairs]).astype(np.uint64)
        ok = (a != PAD) & (b != PAD)
        s.bmap = np.where(ok, np.cumsum(ok) - 1, -1)
        keys = a[ok] << np.uint64(24) | b[ok]
        n = len(keys)
        H = 16
        while H < 4 * n:
            H *= 2
        s.bk = np.zeros(H, np.uint64)
        s.bv = np.zeros(H, np.uint32)
        k = keys + np.uint64(1)
        h = k * np.uint64(11400714819323198485) >> np.uint64(20) & np.uint64(H - 1)
        for i in range(n):
            j = int(h[i])
            while s.bk[j]:
                j = j + 1 & H - 1
            s.bk[j] = k[i]
            s.bv[j] = i
        s.nb = n
        s.ba = keys
        s.bt = [p for p, o in zip(pairs, ok) if o]
        s.base_b = s.S + 5
        s.NU = s.base_b + n
        s.c = CC(ptr(s.tok), ptr(s.off), s.N, ptr(s.stem), s.V, s.S, ptr(s.isnum), ptr(s.idfb), ptr(s.ctxid), ptr(s.bk) if n else None, ptr(s.bv),
                H - 1, s.base_b, ptr(s.ub))
        s.ucf = np.zeros(s.NU)
        L.unit_counts(C.byref(s.c), C.c_uint32(s.NU), ptr(s.ucf), TH)

    def bstem(s):
        return np.ascontiguousarray(np.stack([s.stem[(s.ba >> np.uint64(24)).astype(np.int64)],
                s.stem[(s.ba & np.uint64(16777215)).astype(np.int64)]], 1).astype(np.uint32)).ravel() if s.nb else np.zeros(2, np.uint32)

    def fwd(s, al=None, docs=None):
        """units per document: counts (al=None) or learned weights quantised to 8 bits"""
        c = s.c
        if docs is not None:
            ln = (s.off[docs + 1] - s.off[docs]).astype(np.int64)
            o = csum(ln)
            ix = np.repeat(s.off[docs].astype(np.int64) - o[:-1], ln) + np.arange(o[-1])
            s._t = s.tok[ix]
            s._o = o.astype(np.uint64)
            c = CC.from_buffer_copy(s.c)
            c.tok = ptr(s._t)
            c.off = ptr(s._o)
            c.N = len(docs)
        N = c.N
        fp = np.zeros(N + 1, np.uint64)
        a = None if al is None else f32(al)
        n = L.ctx_fwd(C.byref(c), ptr(a), ptr(fp), None, TH)
        e = np.zeros(max(1, n), np.uint32)
        L.ctx_fwd(C.byref(c), ptr(a), ptr(fp), ptr(e), TH)
        return (fp, e)

    def analyse(s, texts):
        """-> (offsets, stem ids, surface ids)"""
        b = [t.replace('\x00', ' ').encode('utf8', 'replace') for t in texts]
        o = csum([len(x) for x in b]).astype(np.uint64)
        buf = b''.join(b)
        cap = len(buf) + 16
        su = np.zeros(cap, np.uint32)
        st = np.zeros(cap, np.uint32)
        q = np.zeros(len(b) + 1, np.uint64)
        n = L.an_run(s.an, buf, ptr(o), C.c_long(len(b)), ptr(su), ptr(st), C.c_uint64(cap), ptr(q), TH)
        return (q, st[:n].copy(), su[:n].copy())
    KEEP = 'tok off N V S stem isnum idfb ctxid bk bv nb base_b NU len avgdl fps ents ub idf sidf pu nrm lb sb so ucf pcs sdf wcf'.split()

    def save(s, d):
        """arrays needed for search"""
        for k in s.KEEP:
            np.save(Path(d) / f'w_{k}.npy', np.asarray(getattr(s, k)))
        for k in ('vb', 'vo', 'idb', 'ido', 'perm'):
            np.save(Path(d) / f'z_{k}.npy', s.z[k])

    @classmethod
    def load(cls, d):
        s = object.__new__(cls)
        s.z = {k: np.load(Path(d) / f'z_{k}.npy') for k in ('vb', 'vo', 'idb', 'ido', 'perm')}
        for k in s.KEEP:
            a = np.load(Path(d) / f'w_{k}.npy')
            setattr(s, k, a if a.ndim else a.item())
        s.c = CC(ptr(s.tok), ptr(s.off), s.N, ptr(s.stem), s.V, s.S, ptr(s.isnum), ptr(s.idfb), ptr(s.ctxid), ptr(s.bk) if s.nb else None, ptr(s.bv),
                len(s.bk) - 1, s.base_b, ptr(s.ub))
        s.an = C.c_void_p(L.an_new(ptr(s.z['vb']), ptr(s.z['vo']), C.c_uint32(s.V), ptr(s.sb), ptr(s.so), C.c_uint32(s.S), ptr(FM), ptr(FC)))
        s.speller()
        return s

    def ids(s, docs):
        b, o, p = (s.z['idb'], s.z['ido'].astype(np.int64), s.z['perm'])
        return [b[o[i]:o[i + 1]].tobytes().decode() for i in p[np.asarray(docs, np.int64)]]

    def prints(s):
        o = np.zeros(s.N, np.uint64)
        L.doc_prints(ptr(s.tok), ptr(s.off), C.c_long(s.N), ptr(s.z['vb']), ptr(s.z['vo']), C.c_uint32(s.V), ptr(o), TH)
        return o
