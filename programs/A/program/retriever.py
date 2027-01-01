"""Non-neural first-stage retriever. One query passes through: candidates from BM25 and from a soft retrieval through a word translation table; a sparse linear choice model over hashed
word-pattern features; a second look with the words of the best passages (more candidates, and the order below rank ten).

fit    learns from the development collection and its judged queries:
         which query words are function words (their presence in the judged passage says little) and what a hit on any word is worth (counts, shrunken log odds),
         background document frequencies, spectral word vectors (co-occurrence counts -> PPMI -> truncated SVD),
         the first level: a conditional logit over the features (dual block coordinate ascent, closed-form one-dimensional steps). The alternatives of a judged passage are drawn from rank bands of BM25;
         after some epochs the passages that the model itself ranks highest join them,
         a lexical translation table from judged pairs and unlabelled sentences (IBM model 1, expectation maximisation),
         the second level: one weight per feature template, shifted by simple properties of the query (conditional logit, Newton steps, on queries the first level never saw);
         then those queries join the first level and the table as well.
build  indexes any collection with the frozen model: token streams, postings, document frequencies, passage vectors; words that the frozen translation table hardly knows get rows from the
         collection's own sentences.
load   returns search(text, k).
No neural network, no gradient descent, no pretrained resource.
"""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

THREADS = min(16, len(os.sched_getaffinity(0)))
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))
import numpy as np  # noqa: E402  (thread limits must be set first)

HERE = Path(__file__).resolve().parent
GROUPS = ["cross", "match", "ctx", "pair", "base", "crossbi", "qctx", "win", "sent", "soft", "xsent"]
FIRST = len(GROUPS) + 2  # groups of columns that belong to the first level: features and two bilinear scores
CONFIG = dict(
    groups=["cross", "match", "ctx", "pair", "base", "crossbi", "qctx", "win", "sent", "soft", "xsent"],
    scales=dict(cross=1.0, match=0.5, ctx=0.4, pair=0.5, base=3.0, crossbi=1.0, qctx=0.5, win=0.4, sent=0.4, soft=0.5, xsent=0.5),
    bilinear=[1.0, 1.0], min_groups=8, C=0.1, epochs=12, refit=3, rivals=dict(after=8, most=30),
    pool=1000, bands=[[30, 10], [200, 10], [1000, 5]],
    function_words=dict(share=6e-4, evidence=2.0), prior_hits=30.0,
    vectors=dict(words=120000, window=6, dim=160, min_weight=2.0),
    translation=dict(sentences=100000000, weight=0.068, rounds=5, prune=1e-3, own_pairs=4e6, own_most=10, own_weight=1.0, own_prior=1.0, own_novel=3.0),
    calibration=dict(queries=50000, first=10000, pool=5000, top=60, openings=8, ridge=1e-3, ridge_templates=3000.0, ridge_properties=1000.0),
    background=1e6, unseen_idf=16.7, depth=10000, work=1.5e9, long_mode=2,
    look=dict(keep=10, tops=20, terms=30, extra=2000, agree=20.0, gamma=0.7), soft=dict(extra=2000, tau=0.02, most=512))


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def ptr(a):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)


def compile_core(target):
    subprocess.run(["g++", "-O3", "-march=x86-64-v3", "-ffast-math", "-fopenmp", "-shared", "-fPIC", "-std=c++17",
                    str(HERE / "core.cpp"), "-o", str(target)], check=True, stdout=2)
    return open_core(target)


def open_core(path):
    lib = ctypes.CDLL(str(path))
    P, I, L, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float
    S = ctypes.c_char_p
    for name, res, args in (
            ("nr_ingest", L, [S, S, I]), ("nr_open", P, [S, I]), ("nr_dims", None, [P, P]),
            ("nr_function_words", None, [P, P, L]), ("nr_evidence", None, [P, P, P, L, P, I]), ("nr_word_use", None, [P, P, P, P, L, P, P]),
            ("nr_bind", None, [P, P, P, P, I, P, F]), ("nr_tables", None, [P, P, L, P, P, L]),
            ("nr_vectors", None, [P, P, I]), ("nr_background", None, [P, P, P, L]), ("nr_bind_trans", None, [P, S]), ("nr_own_table", None, [P, S, S, I, I, F, F, F, F, ctypes.c_uint64, I]),
            ("nr_translate", None, [P, P, P, P, L, L, F, I, F, ctypes.c_uint64, S, I]), ("nr_queries", P, [P, S, P, L]), ("nr_queries_free", None, [P]),
            ("nr_query_words", L, [P, P, P]), ("nr_properties", I, [P, P, L, P, I, P]), ("nr_openings", None, [P, P, L, P]), ("nr_bm25", None, [P, P, P, L, I, P, I]),
            ("nr_groups", L, [P, I, P, L, P, P, P, P, I, ctypes.c_uint64, P, P, P, P]),
            ("nr_columns", I, [P]), ("nr_rivals", None, [P, P, P, P, I, P, P, L, P, P, P, I, I, I, P, P, I]), ("nr_model", P, [ctypes.c_uint32, I, P, P, I]), ("nr_model_free", None, [P]),
            ("nr_admitted", ctypes.c_uint64, [P]),
            ("nr_train", ctypes.c_double, [P, P, P, P, P, P, P, L, I, F, I, I, P, I]),
            ("nr_parts", None, [P, P, P, P, L, P, I, P, I]), ("nr_model_save", None, [P, S]), ("nr_model_load", P, [S]),
            ("nr_search", I, [P, P, P, P, I, I, ctypes.c_double, F, I, P, S, I, I, P, P, I]),
            ("nr_cooc", P, [P, P, ctypes.c_uint64, P, I, I, F, ctypes.c_uint64, I]), ("nr_cooc_size", ctypes.c_uint64, [P]),
            ("nr_cooc_get", None, [P, P, P, P]), ("nr_spmm", None, [P, P, P, ctypes.c_uint64, P, P, I, I])):
        f = getattr(lib, name)
        f.restype, f.argtypes = res, args
    return lib


class Collection:
    """An ingested corpus plus everything the scoring model needs to read it."""

    def __init__(self, lib, folder):
        self.lib, self.dir = lib, Path(folder)
        self.h = lib.nr_open(str(folder).encode(), THREADS)
        d = np.empty(3, np.uint64)
        lib.nr_dims(self.h, ptr(d))
        self.N, self.V, self.tokens = (int(x) for x in d)
        self.stem = np.fromfile(self.dir / "stem.u32", np.uint32)
        self.ht = np.fromfile(self.dir / "ht.u32", np.uint32)
        self.df = np.diff(np.fromfile(self.dir / "poff.u64", np.uint64)).astype(np.float64)

    def bind(self, func, evidence, bg_hash, bg_df, bg_n, emb_hash, emb, req_hash, req_count, conf, vectors=None):
        """Own statistics drive BM25; features use document rates blended with the development collection's rates,
        so that "a rare word" keeps the meaning it had during fitting even in a small collection."""
        self.lib.nr_function_words(self.h, ptr(func), len(func))
        n, df = self.N, self.df
        order = np.argsort(bg_hash, kind="stable")
        bh, bd = np.ascontiguousarray(bg_hash[order], np.uint32), bg_df[order]
        pos = np.minimum(np.searchsorted(bh, self.ht), max(0, len(order) - 1))
        back = np.where(bh[pos] == self.ht, bd[pos], 0.5).astype(np.float64) / bg_n
        k = conf["background"]

        def rarity(here, there):
            return np.minimum(-np.log(np.maximum((here + k * there) / (n + k), 1e-300)), conf["unseen_idf"]).astype(np.float32)
        self.idfb = rarity(df, back)
        self._b = (bh, rarity(0.0, bd.astype(np.float64) / bg_n))
        order = np.argsort(emb_hash, kind="stable")
        pos = np.minimum(np.searchsorted(emb_hash[order], self.ht), max(0, len(order) - 1))
        self.er = np.where(emb_hash[order][pos] == self.ht, order[pos], -1).astype(np.int32)
        self.emb, self.vec = np.ascontiguousarray(emb, np.float32), vectors
        self._t = (np.ascontiguousarray(emb_hash, np.uint32), np.ascontiguousarray(req_hash, np.uint32),
                   np.ascontiguousarray(req_count, np.uint32))
        self.unseen = conf["unseen_idf"]
        self.lib.nr_background(self.h, ptr(self._b[0]), ptr(self._b[1]), len(bh))
        self.lib.nr_tables(self.h, ptr(self._t[0]), len(emb_hash), ptr(self._t[1]), ptr(self._t[2]), len(req_hash))
        self._bind()
        eh, el, eb = evidence
        self.lib.nr_evidence(self.h, ptr(eh), ptr(el), len(eh), ptr(eb), THREADS)

    def _bind(self):
        self.lib.nr_bind(self.h, ptr(self.idfb), ptr(self.er), ptr(self.emb), self.emb.shape[1], ptr(self.vec), self.unseen)

    def make_vectors(self):
        v = np.empty((self.N, self.emb.shape[1]), np.int8)
        self.lib.nr_vectors(self.h, ptr(v), THREADS)
        self.vec = v
        self._bind()
        return v

    def queries(self, texts):
        raw = [t.encode("utf8", "ignore") for t in texts]
        off = np.concatenate([[0], np.cumsum([len(r) for r in raw])]).astype(np.uint64)
        return self.lib.nr_queries(self.h, b"".join(raw), ptr(off), len(raw))

    def bm25(self, q, ids, k):
        ids = np.ascontiguousarray(ids, np.int32)
        out = np.empty((len(ids), k), np.int32)
        self.lib.nr_bm25(self.h, q, ptr(ids), len(ids), k, ptr(out), THREADS)
        return out


def logit(p):
    return np.log(p / (1 - p))


def word_evidence(lib, col, q, qi, pd, conf, prior):
    """How often does the judged passage contain a word of its query? Returns
    the function words: words of enough queries whose log odds of being in the judged passage exceed those of being in any passage by less than conf["evidence"] nats
    (hashes of surface words), and the log odds of being in the judged passage per stem class (hash, value), shrunken towards the rate of all words of similar rarity,
    with that rate for the 17 rarity classes."""
    n, hit = np.zeros(col.V, np.uint32), np.zeros(col.V, np.uint32)
    lib.nr_word_use(col.h, q, ptr(qi), ptr(pd), len(qi), ptr(n), ptr(hit))
    cn, ch = (np.bincount(col.stem, weights=x, minlength=col.V) for x in (n, hit))
    b = np.minimum(16, col.idfb.astype(np.int64))
    mean = (np.bincount(b, weights=ch, minlength=17) + 1) / (np.bincount(b, weights=cn, minlength=17) + 2)
    c = np.nonzero(cn > 0)[0]
    p = np.clip((ch[c] + prior * mean[b[c]]) / (cn[c] + prior), .001, .999)
    table = col.ht[c], logit(p).astype(np.float32), logit(mean).astype(np.float32)
    v = np.nonzero(n >= max(20, conf["share"] * len(qi)))[0]
    n, hit, rate = n[v].astype(np.float64), hit[v].astype(np.float64), (col.df[col.stem[v]] + .5) / (col.N + 1)
    odds = np.log((hit + .5) / (n - hit + .5)) - logit(rate)
    return np.unique(np.fromfile(col.dir / "hr.u32", np.uint32)[v[odds < conf["evidence"]]]), table


def spectral(lib, col, conf, seed):
    """Word vectors from the collection alone: harmonic window counts, positive PMI with smoothed contexts, randomised truncated SVD."""
    t0 = time.time()
    V = min(conf["words"], int((np.bincount(col.stem, minlength=col.V) > 0).sum()))
    order = np.argsort(-col.df, kind="stable")[:V]
    row = np.full(col.V, 0xFFFFFFFF, np.uint32)
    row[order] = np.arange(V)
    mapped = row[col.stem]
    tok, off = np.memmap(col.dir / "tok.u32", np.uint32, "r"), np.fromfile(col.dir / "off.u64", np.uint64)
    h = lib.nr_cooc(ptr(tok), ptr(off), col.N, ptr(mapped), conf["window"], 1, conf["min_weight"], 1, THREADS)
    n = lib.nr_cooc_size(h)
    r, c, v = np.empty(n, np.uint32), np.empty(n, np.uint32), np.empty(n, np.float32)
    lib.nr_cooc_get(h, ptr(r), ptr(c), ptr(v))
    rs = np.bincount(r, weights=v, minlength=V)
    cs = rs ** .75
    cs /= max(cs.sum(), 1e-9)
    pmi = np.log(v / (rs[r] * cs[c])).astype(np.float32)
    keep = pmi > 0
    r, c, pmi = r[keep], c[keep], pmi[keep]
    o = np.lexsort((c, r))
    r, c, pmi = r[o], c[o], pmi[o]
    start = np.concatenate([[0], np.cumsum(np.bincount(r, minlength=V))]).astype(np.uint64)

    def mul(x):
        x = np.ascontiguousarray(x, np.float32)
        y = np.empty_like(x)
        lib.nr_spmm(ptr(start), ptr(c), ptr(pmi), V, ptr(x), ptr(y), x.shape[1], THREADS)
        return y
    dim = conf["dim"]
    q = np.linalg.qr(mul(np.random.default_rng(seed).standard_normal((V, min(V, dim + 40))).astype(np.float32)))[0]
    for _ in range(5):
        q = np.linalg.qr(mul(q))[0]
    b = q.T @ mul(q)
    w, u = np.linalg.eigh((b + b.T) / 2)
    o = np.argsort(-np.abs(w))[:dim]
    e = (q @ u[:, o]) * np.sqrt(np.abs(w[o]))
    e /= np.maximum(1e-9, np.linalg.norm(e, axis=1, keepdims=True))
    if e.shape[1] < dim:
        e = np.pad(e, ((0, 0), (0, dim - e.shape[1])))
    log(f"spectral vectors: {V} words, {len(pmi) / 1e6:.1f}M positive PMI cells, {time.time() - t0:.0f}s")
    return col.ht[order].astype(np.uint32), e.astype(np.float32)


def newton(design, y, ok, start, ridge, iters=30, chunk=500):
    """Conditional logit, maximised by Newton's method with step halving:
    sum_q sum_j y[q, j] log softmax_j(design[q, j] . w) - sum_k ridge[k]/2 (w[k] - start[k])^2, columns on a common scale.
    design(a, b): columns [q, n, k] of the queries a..b-1; y sums to one per query; ok marks real candidates."""
    x = design(0, 2000)
    k = ok[:2000][..., None]
    mean = (x * k).sum(1, keepdims=True) / np.maximum(1, k.sum(1, keepdims=True))
    sd = np.sqrt((np.where(k, x - mean, 0) ** 2).sum((0, 1)) / max(1, k.sum()))
    use = np.nonzero(sd > 1e-6)[0]
    sd, ridge = sd[use].astype(np.float64), np.asarray(ridge, np.float64)[use]
    w0 = np.asarray(start, np.float64)[use] * sd

    def value(w, full):
        L, g, H = 0.0, np.zeros(len(w)), np.zeros((len(w), len(w)))
        for a in range(0, len(y), chunk):
            x, m, t = (design(a, a + chunk)[:, :, use] / sd).astype(np.float32), ok[a:a + chunk], y[a:a + chunk]
            s = np.where(m, (x @ w.astype(np.float32)).astype(np.float64), -np.inf)
            top = s.max(1, keepdims=True)
            p = np.exp(s - top)
            z = p.sum(1, keepdims=True)
            p /= z
            L -= (t * np.where(m, s - top - np.log(z), 0)).sum()
            if full:
                f = p.astype(np.float32)
                mu = np.einsum("qn,qnf->qf", f, x, optimize=True)
                g += np.einsum("qn,qnf->f", (t - p).astype(np.float32), x, optimize=True)
                r = (x * np.sqrt(f)[..., None]).reshape(-1, len(w))
                H += r.T @ r - mu.T @ mu
        d = w - w0
        return L + (ridge * d) @ d / 2, g - ridge * d, H + np.diag(ridge)
    w = w0.copy()
    cur, g, H = value(w, True)
    for _ in range(iters):
        step, t = np.linalg.solve(H, g), 1.0
        while t > 1e-4 and not value(w + t * step, False)[0] <= cur:
            t /= 2
        if t <= 1e-4:
            break
        w = w + t * step
        old = cur
        cur, g, H = value(w, True)
        if old - cur < 1e-7 * abs(cur):
            break
    out = np.zeros(len(start))
    out[use] = w / sd
    return out


def read_training(train):
    ids, texts = [], []
    with open(train / "queries.jsonl", encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            ids.append(r["id"])
            texts.append(r["text"])
    at = {q: i for i, q in enumerate(ids)}
    pairs = []
    with open(train / "qrels.tsv", encoding="utf8") as f:
        for line in f:
            q, d, v = line.rstrip("\n").split("\t")
            if int(v) > 0 and q in at:
                pairs.append((at[q], d))
    return texts, pairs


def fit(corpus, train, out, seed):
    t0 = time.time()
    conf = dict(CONFIG)
    work = Path.cwd() / "fit-store"
    work.mkdir()
    lib = compile_core(Path.cwd() / "core.so")
    rows = lib.nr_ingest(str(corpus).encode(), str(work).encode(), THREADS)
    col = Collection(lib, work)
    log(f"collection: {rows} rows, {col.tokens} tokens, {time.time() - t0:.0f}s")
    texts, pairs = read_training(train)
    # judged ids -> rows
    raw = (work / "ids.txt").read_bytes()
    ido = np.fromfile(work / "idoff.u64", np.uint64)
    want = {d for _, d in pairs}
    where = {}
    for i in range(col.N):
        name = raw[int(ido[i]):int(ido[i + 1])].decode("utf8")
        if name in want:
            where[name] = i
    rel = [[] for _ in texts]
    for q, d in pairs:
        if d in where:
            rel[q].append(where[d])
    del raw
    classes = np.nonzero(col.stem == np.arange(col.V))[0]
    np.save(out / "bg_hash.npy", col.ht[classes])
    np.save(out / "bg_df.npy", col.df[classes].astype(np.float32))
    ehash, emb = spectral(lib, col, conf["vectors"], seed)
    np.save(out / "emb_hash.npy", ehash)
    np.save(out / "emb.npy", emb)
    # two disjoint query sets: the first level never sees the queries that calibrate it
    perm = np.random.default_rng(seed).permutation(len(texts))
    held = min(conf["calibration"]["queries"], len(texts) // 10)
    cal, first = np.sort(perm[:held]), np.sort(perm[held:])
    empty = np.zeros(0, np.uint32)
    bg = (col.ht[classes], col.df[classes].astype(np.float32), col.N)
    none = empty, np.zeros(0, np.float32), np.zeros(17, np.float32)
    col.bind(empty, none, *bg, ehash, emb, empty, empty, conf)
    qi = np.array([i for i in first for _ in rel[i]], np.int32)
    pd = np.array([d for i in first for d in rel[i]], np.int32)
    q = col.queries(texts)
    func, evidence = word_evidence(lib, col, q, qi, pd, conf["function_words"], conf["prior_hits"])
    lib.nr_queries_free(q)
    for name, x in zip(("func_hash", "hit_hash", "hit_odds", "hit_class"), (func, *evidence)):
        np.save(out / f"{name}.npy", x)
    log(f"{len(func)} function words, evidence weights for {len(evidence[0])} words, {time.time() - t0:.0f}s")
    # request words (cost, definition, average ...): frequent non-function words of the first-level queries
    col.bind(func, evidence, *bg, ehash, emb, empty, empty, conf)
    q = col.queries([texts[i] for i in first])
    n = lib.nr_query_words(q, None, None)
    hs, st = np.empty(n, np.uint32), np.empty(n, np.uint8)
    lib.nr_query_words(q, ptr(hs), ptr(st))
    lib.nr_queries_free(q)
    rh, rc = np.unique(hs[st == 0], return_counts=True)
    rc = 1e6 * rc / len(first)  # per million queries
    keep = rc >= 700
    rh, rc = rh[keep], rc[keep].astype(np.uint32)
    np.save(out / "req_hash.npy", rh)
    np.save(out / "req_count.npy", rc)
    col.bind(func, evidence, *bg, ehash, emb, rh, rc, conf)
    col.make_vectors()
    q = col.queries(texts)
    log(f"statistics and vectors ready, {time.time() - t0:.0f}s")
    # first level
    ro = np.concatenate([[0], np.cumsum([len(r) for r in rel])]).astype(np.uint64)
    rd = np.array([d for r in rel for d in r], np.int32)
    first32 = first.astype(np.int32)
    edge, cnt = (np.array([b[i] for b in conf["bands"]], np.int32) for i in (0, 1))
    B = int(cnt.sum())

    def choice_sets(which):
        pool = col.bm25(q, which, conf["pool"])

        def groups(*o):
            return lib.nr_groups(ptr(pool), pool.shape[1], ptr(which), len(which), ptr(ro), ptr(rd), ptr(edge), ptr(cnt), len(edge), seed, *[ptr(x) for x in o])
        n = groups(None, None, None, None)
        o = np.empty(n, np.int32), np.empty(n, np.int32), np.empty((n, B), np.int32), np.empty((n, B), np.float32)
        groups(*o)
        return o, pool

    def with_rivals(sets, pool, which):
        """Add the passages of the pool that the present model ranks highest."""
        gq, gp, neg, off = sets
        more = conf["rivals"]["most"]
        neg = np.pad(neg, ((0, 0), (0, more)), constant_values=-1)
        off = np.pad(off, ((0, 0), (0, more)))
        lib.nr_rivals(m, col.h, q, ptr(pool), pool.shape[1], ptr(np.searchsorted(which, gq).astype(np.int32)), ptr(gq), len(gq), ptr(ro), ptr(rd), ptr(edge), len(edge), B, more, ptr(neg), ptr(off), THREADS)
        return gq, gp, neg, off
    sets, pool = choice_sets(first32)
    G = len(sets[0])
    log(f"training pools, {time.time() - t0:.0f}s")
    sc = np.array([conf["scales"][g] for g in GROUPS], np.float32)
    on = sum(1 << GROUPS.index(g) for g in conf["groups"])
    m = lib.nr_model(on, conf["min_groups"], ptr(sc), ptr(np.array(conf["bilinear"], np.float32)), emb.shape[1])

    def train(sets, alpha, first, last):
        """Epochs first..last-1 of the dual ascent; alternatives that joined since the last call start with zero dual variables, a feasible point of the larger problem."""
        n, k = sets[2].shape
        a = np.zeros((n, k), np.float32)
        a[:len(alpha), :alpha.shape[1]] = alpha
        return a, lib.nr_train(m, col.h, q, *[ptr(x) for x in sets], n, k, conf["C"], first, last, ptr(a), THREADS)
    alpha, _ = train(sets, np.zeros((0, 0), np.float32), 0, conf["rivals"]["after"])
    sets = with_rivals(sets, pool, first32)
    del pool
    log(f"alternatives that the model itself ranks high: {(sets[2] >= 0).sum(1).mean():.1f} per choice set, {time.time() - t0:.0f}s")
    alpha, loss = train(sets, alpha, conf["rivals"]["after"], conf["epochs"])
    log(f"first level: {G} choice sets, loss {loss:.4f}, {time.time() - t0:.0f}s")
    # translation table: judged pairs of the same queries, and one sentence against the rest of its passage
    tr = conf["translation"]

    def translate(qi, pd):
        lib.nr_translate(col.h, q, ptr(qi), ptr(pd), len(qi), tr["sentences"], tr["weight"], tr["rounds"], tr["prune"], seed, str(out / "trans").encode(), THREADS)
    translate(qi, pd)
    lib.nr_bind_trans(col.h, str(out / "trans").encode())
    log(f"translation table ready, {time.time() - t0:.0f}s")
    # the commonest opening words of the training queries
    w = np.empty(len(first32), np.uint32)
    lib.nr_openings(q, ptr(first32), len(first32), ptr(w))
    h, c = np.unique(w, return_counts=True)
    openings = h[np.lexsort((h, -c))][:conf["calibration"]["openings"]].astype(np.uint32)
    np.save(out / "openings.npy", openings)
    # second level: weights of the first level's score columns and of the translation evidence, on held-out queries
    second = calibrate(lib, col, m, q, cal, rel, openings, conf["calibration"])
    np.save(out / "second.npy", np.ascontiguousarray(second, np.float32))
    # refit: the queries that calibrated the second level join the training of the first one and the judged pairs of the translation table
    cal32 = cal.astype(np.int32)
    sets = [np.concatenate(x) for x in zip(sets, with_rivals(*choice_sets(cal32), cal32))]
    alpha, loss = train(sets, alpha, conf["epochs"], conf["epochs"] + conf["refit"])
    lib.nr_model_save(m, str(out / "first.bin").encode())
    qi, pd = (np.array(x, np.int32) for x in zip(*[(i, d) for i, r in enumerate(rel) for d in r]))
    translate(qi, pd)
    log(f"refitted with the calibration queries: {len(sets[0])} choice sets, {len(qi)} judged pairs, {time.time() - t0:.0f}s")
    conf.update(corpus_rows=int(rows), bg_n=int(col.N), avg_words=col.tokens / max(1, col.N), queries_total=len(texts), judged_pairs=len(pairs), first_level_queries=len(first),
                first_level_choice_sets=int(G), refit_choice_sets=len(sets[0]), second_level_queries=len(cal), translation_judged_pairs=len(qi), function_words_found=len(func), admitted=int(lib.nr_admitted(m)), loss=float(loss), seed=int(seed),
                second=[round(float(x), 4) for x in second[:, 0]], fit_seconds=time.time() - t0)
    (out / "config.json").write_text(json.dumps(conf, indent=1))


def calibrate(lib, col, m, q, cal, rel, openings, conf):
    """The second level: weights [column, 1 + property of the query] for the score columns of the first level (one per feature template), the two bilinear scores, eight translation readings and BM25.
    The weight of a template is that of its group of features plus a deviation that is shrunk towards zero; the properties of the query shift the weights of whole groups.
    Round one, on a part of the queries and with one weight per group, decides which passages enter the lists of round two."""
    group = np.empty(lib.nr_columns(None), np.int32)
    lib.nr_columns(ptr(group))
    cols, groups, top, props = len(group), int(group.max()) + 1, conf["top"], lib.nr_properties(None, None, 0, None, len(openings), None)
    own = np.eye(groups, dtype=np.float32)[group]
    level = (np.arange(groups) < FIRST).astype(np.float64)  # start from the first level as it is
    for part, last in ((cal[np.linspace(0, len(cal) - 1, min(len(cal), conf["first"])).astype(np.int64)], False), (cal, True)):
        X, Y, K, ids = [], [], [], []
        for i in range(0, len(part), 250):
            c = part[i:i + 250].astype(np.int32)
            pool = col.bm25(q, c, conf["pool"])
            p = np.empty(pool.shape + (cols,), np.float32)
            lib.nr_parts(m, col.h, q, ptr(c), len(c), ptr(pool), pool.shape[1], ptr(p), THREADS)
            s = p @ level[group].astype(np.float32)
            s[pool < 0] = -1e30
            o = np.argsort(-s, 1, kind="stable")[:, :top]
            d = np.take_along_axis(pool, o, 1)
            y = np.stack([np.isin(d[j], rel[x]) & (d[j] >= 0) for j, x in enumerate(c)]).astype(np.float64)
            has = y.sum(1) > 0
            X.append(np.take_along_axis(p, o[..., None], 1)[has])
            Y.append(y[has] / y[has].sum(1, keepdims=True))
            K.append(d[has] >= 0)
            ids.append(c[has])
        X, Y, K, ids = (np.concatenate(v) for v in (X, Y, K, ids))
        G = X @ own  # sums of the groups
        if not last:
            level = newton(lambda a, b: G[a:b], Y, K, level, np.full(groups, conf["ridge"]))
            log(f"second level, round one: {len(ids)} queries")
    Z = np.zeros((len(ids), props), np.float32)
    lib.nr_properties(q, ptr(ids), len(ids), ptr(openings), len(openings), ptr(Z))
    parts = groups, cols, groups * props
    w = newton(lambda a, b: np.concatenate([G[a:b], X[a:b], (G[a:b, :, :, None] * Z[a:b, None, None, :]).reshape(len(G[a:b]), top, -1)], 2), Y, K,
               np.concatenate([level, np.zeros(parts[1] + parts[2])]), np.repeat([conf["ridge"], conf["ridge_templates"], conf["ridge_properties"]], parts))
    level, own, shift = np.split(w, np.cumsum(parts)[:2])
    log(f"second level, round two: {len(ids)} queries, groups " + " ".join(f"{x:.2f}" for x in level))
    return np.concatenate([(level[group] + own)[:, None], shift.reshape(groups, props)[group]], 1)


def tables(model):
    x = [np.load(model / f"{n}.npy") for n in ("func_hash", "hit_hash", "hit_odds", "hit_class", "bg_hash", "bg_df", "emb_hash", "emb", "req_hash", "req_count")]
    return [x[0], x[1:4], *x[4:]]


def build(corpus, model, index):
    t0 = time.time()
    conf = json.loads((model / "config.json").read_text())
    lib = compile_core(index / "core.so")
    rows = lib.nr_ingest(str(corpus).encode(), str(index).encode(), THREADS)
    col = Collection(lib, index)
    fw, ev, bh, bd, eh, e, rh, rc = tables(model)
    col.bind(fw, ev, bh, bd, conf["bg_n"], eh, e, rh, rc, conf)
    np.save(index / "vectors.npy", col.make_vectors())
    tr = conf["translation"]
    per = int(min(tr["own_most"], max(1, tr["own_pairs"] // max(1, col.N))))
    lib.nr_own_table(col.h, str(model / "trans").encode(), str(index / "trans").encode(), per, tr["rounds"], tr["prune"], tr["own_weight"], tr["own_prior"], tr["own_novel"], conf["seed"], THREADS)
    (index / "build.json").write_text(json.dumps(dict(rows=int(rows), tokens=col.tokens, words=col.V, seconds=time.time() - t0)))


def load(model, index):
    conf = json.loads((model / "config.json").read_text())
    lib = open_core(index / "core.so")
    col = Collection(lib, index)
    fw, ev, bh, bd, eh, e, rh, rc = tables(model)
    col.bind(fw, ev, bh, bd, conf["bg_n"], eh, e, rh, rc, conf, np.load(index / "vectors.npy"))
    lib.nr_bind_trans(col.h, str(index / "trans").encode())
    m = lib.nr_model_load(str(model / "first.bin").encode())
    second = np.ascontiguousarray(np.load(model / "second.npy"), np.float32)
    openings = np.ascontiguousarray(np.load(model / "openings.npy"), np.uint32)
    look = np.array([conf["look"][x] for x in ("keep", "tops", "terms", "extra", "agree", "gamma")] + [conf["soft"][x] for x in ("extra", "tau", "most")], np.float32)
    names, off = (index / "ids.txt").read_bytes(), np.fromfile(index / "idoff.u64", np.uint64)

    def search(text, k):
        raw = text.encode("utf8", "ignore")
        ids = np.empty(max(1, k), np.uint32)
        n = lib.nr_search(col.h, m, ptr(second), ptr(openings), len(openings), conf["depth"], conf["work"], conf["avg_words"], conf["long_mode"], ptr(look), raw, len(raw), k, ptr(ids), None, THREADS)
        return [names[int(off[i]):int(off[i + 1])].decode("utf8") for i in ids[:n]]
    return search
