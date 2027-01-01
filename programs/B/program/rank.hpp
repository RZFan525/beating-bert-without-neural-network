// The retriever: one query goes through first stage, stage one and stage two. Training runs the same code with the query's own labels removed from every table.
#pragma once
#include "events.hpp"
#include "gam.hpp"
#include "variants.hpp"

constexpr int CAP = 40, EXPAND = 25, N_BASE = 40, N_TERM = 158 + 4 * 49, N_FMT = 3, N_DEN = 2, N_VAR = 8, KF = 10, KR = 3, NRES = NALL + NY_, N_NUM = 176, N_TOT = 3;
enum { C_BASE = 0, C_TOPIC = 47, C_POOL = 59, C_REV = 373, C_TERM = 529, C_FMT = C_TERM + N_TERM, N_S1 = C_FMT + N_FMT, C_CTX = N_S1, C_ASK = C_CTX + 34, C_MEM = C_ASK + 50, C_MUT = C_MEM + 10, C_ONE = C_MUT + 14, C_DEN = C_ONE + 3, C_VAR = C_DEN + N_DEN, C_RES = C_VAR + N_VAR, C_NUM = C_RES + NRES, C_TOT = C_NUM + N_NUM, N_ALL = C_TOT + N_TOT };
struct Hit { float s; uint32_t d; };
static inline bool better(const Hit& a, const Hit& b) { return a.s != b.s ? a.s > b.s : a.d < b.d; }

// ---------------------------------------------------------------- first stage: exhaustive scoring over byte impacts
struct Lexical {
    static constexpr uint32_t BS = 1u << 16; const Store* S = nullptr; vector<uint8_t> imp, dense; vector<int32_t> dix; size_t DS = 0; float scale = 1;
    void build(const Store& s, double k1, double b, int nt) {
        S = &s; size_t P = s.pdoc.count<uint32_t>(); imp.resize(P); scale = float((k1 + 1) / 255);
        parallel(nt, [&](int t) { for (size_t i = P * t / nt; i < P * (t + 1) / nt; i++) { double f = s.PF[i]; imp[i] = (uint8_t)max(1.0, floor(0.5 + 255 * f / (f + k1 * (1 - b + b * s.DL[s.PD[i]] / s.avg)))); } });
        // stems found in more than 1/24 of the documents also get a byte column, added with SIMD
        dix.assign(s.V, -1); vector<uint32_t> c; for (size_t w = 0; w < s.V; w++) if (size_t(s.df(w)) * 24 > s.N) { dix[w] = c.size(); c.push_back(w); }
        DS = (s.N + BS - 1) / BS * BS; dense.assign(DS * c.size(), 0); atomic<size_t> k{0}; parallel(nt, [&](int) { for (size_t i; (i = k++) < c.size();) { uint8_t* o = dense.data() + DS * i; for (uint64_t a = s.PO[c[i]]; a < s.PO[c[i] + 1]; a++) o[s.PD[a]] = imp[a]; } });
    }
    struct Cur { uint64_t a, z; float w; const uint8_t* d; };
    struct Buf { float* acc = nullptr; vector<Hit> c; vector<Cur> cu; float th = 0; Buf() { acc = (float*)aligned_alloc(64, BS * 4); memset(acc, 0, BS * 4); } Buf(const Buf&) = delete; Buf(Buf&& o) : acc(o.acc), c(move(o.c)), cu(move(o.cu)) { o.acc = nullptr; } ~Buf() { free(acc); } };
    void search(const vector<uint32_t>& t, const vector<float>& w, int k, const Par& par, vector<Buf>& bf, vector<Hit>& out) const {
        while ((int)bf.size() < par.size()) bf.emplace_back(); for (auto& b : bf) { b.c.clear(); b.th = 1e-12f; } vector<Cur> q; for (size_t j = 0; j < t.size(); j++) if (t[j] != ~0u && w[j] > 0 && S->PO[t[j]] < S->PO[t[j] + 1]) q.push_back({S->PO[t[j]], S->PO[t[j] + 1], w[j] * scale, dix[t[j]] < 0 ? nullptr : dense.data() + DS * dix[t[j]]}); out.clear(); if (q.empty()) return;
        int nb = int(DS / BS); atomic<float> shared{1e-12f};
        par.each(nb, par.size() == 1 ? nb : max(1, nb / (3 * par.size())), [&](int th, int64_t b0, int64_t b1) {
            Buf& B = bf[th]; float* acc = B.acc; auto& c = B.c; B.cu = q; const uint32_t* pd = S->PD; const uint8_t* im = imp.data(); if (b0) for (auto& u : B.cu) if (!u.d) u.a = lower_bound(pd + u.a, pd + u.z, uint32_t(b0) * BS) - pd;
            for (int64_t b = b0; b < b1; b++) {
                uint32_t lo = uint32_t(b) * BS, lim = min<size_t>(S->N, size_t(lo) + BS); bool touched = false;
                for (auto& u : B.cu) {
                    if (u.d) { touched = true; __m256 W = _mm256_set1_ps(u.w); const uint8_t* x = u.d + lo; for (uint32_t j = 0; j < BS; j += 8) _mm256_store_ps(acc + j, _mm256_fmadd_ps(W, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(x + j)))), _mm256_load_ps(acc + j))); continue; }
                    uint64_t a = u.a, z = u.z; if (a < z && pd[a] < lim) { touched = true; float W = u.w; do { acc[pd[a] - lo] += W * im[a]; a++; } while (a < z && pd[a] < lim); u.a = a; }
                }
                if (!touched) continue; B.th = max(B.th, shared.load(memory_order_relaxed)); __m256 T = _mm256_set1_ps(B.th); int m = (lim - lo + 7) / 8;
                for (int j = 0; j < m; j++) { int g = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(acc + 8 * j), T, _CMP_GE_OQ)); while (g) { int x = __builtin_ctz(g); g &= g - 1; c.push_back({acc[8 * j + x], lo + 8 * j + x}); } }
                memset(acc, 0, BS * 4);
                if ((int)c.size() > 3 * k) { nth_element(c.begin(), c.begin() + k - 1, c.end(), better); B.th = c[k - 1].s; c.resize(k); float s = shared.load(); while (s < B.th && !shared.compare_exchange_weak(s, B.th)) {} }
            }
        });
        for (auto& b : bf) out.insert(out.end(), b.c.begin(), b.c.end()); size_t n = min<size_t>(k, out.size()); if (n < out.size()) { nth_element(out.begin(), out.begin() + n, out.end(), better); out.resize(n); } sort(out.begin(), out.end(), better);
    }
};

// ---------------------------------------------------------------- hat bases for term-level evidence
template <int N> struct Knots { float k[N]; static constexpr int n = N; inline void at(float x, int& j, float& t) const { if (!(x > k[0])) { j = 0; t = 0; return; } if (x >= k[N - 1]) { j = N - 2; t = 1; return; } j = 0; while (x >= k[j + 1]) j++; t = (x - k[j]) / (k[j + 1] - k[j]); } };
static const Knots<5> KT{{1, 2, 3, 5, 9}}, KL{{12, 30, 55, 90, 160}}; static const Knots<9> KP{{0, 1, 2, 4, 8, 16, 32, 64, 128}}; static const Knots<6> KW{{1, 3, 5, 7, 9, 12}}, KRr{{.05f, .2f, .4f, .6f, .8f, .95f}}, KN{{1, 2, 3, 4, 6, 9}}, KS{{0, .1f, .2f, .35f, .6f, 1}}; static const Knots<7> KD{{1, 2, 3, 5, 9, 17, 40}}, KI{{0, 1, 2, 4, 8, 16, 40}}, KA{{-7, -5, -4, -3, -2, -1, 0}}; static const Knots<4> KM{{0, 2, 5, 9}}; static const Knots<3> K3{{3, 6, 9}}; static const Knots<8> KLg{{-3, -1, 0, 1, 2, 3.5f, 5, 6.5f}};
template <class A, class B> static inline void tensor(float* o, const A& a, float x, const B& b, float y, float w) { int i, j; float s, t; a.at(x, i, s); b.at(y, j, t); int n = B::n; o[i * n + j] += w * (1 - s) * (1 - t); o[i * n + j + 1] += w * (1 - s) * t; o[(i + 1) * n + j] += w * s * (1 - t); o[(i + 1) * n + j + 1] += w * s * t; }
template <class A> static inline void hat1(float* o, const A& a, float x, float w) { int i; float s; a.at(x, i, s); o[i] += w * (1 - s); o[i + 1] += w * s; }
enum { B_A = 0, B_B = B_A + 25, B_C = B_B + 54, B_D = B_C + 36, B_E = B_D + 36, B_F = B_E + 72, B_H = B_F + 56, B_I = B_H + 21, N_POOL = B_I + 14 };

static inline uint64_t K2(uint32_t a, uint32_t b) { return uint64_t(a) << 32 | b; }
struct Arr { const void* p = nullptr; int64_t r = 0, c = 0; template <class T> const T* as() const { return (const T*)p; } explicit operator bool() const { return p; } };
struct AskRow { float x[18]; uint32_t s; int ls; };                    // one content stem of a passage
constexpr int ACLS = 3008, HB = 1 << 22;                               // neighbour classes; hashed bigrams
struct Scratch { View v; vector<int> rc, pr, pos1, bj; vector<float> bx, form, lrev; vector<float> rv, x, acc; vector<uint32_t> mark, ymark; uint32_t stamp = 0; vector<vector<int>> pos; vector<uint64_t> sm; vector<AskRow> ask; vector<float> eta; vector<uint32_t> es; vector<double> cr; };
// `skip`: a passage that is not a candidate. `thin` < 1: only this share of the corpus exists for the query (chosen by hash and `id`), plus its answers.
struct Query { vector<uint32_t> t, s; int64_t self = -1, id = 0; uint32_t skip = ~0u; float thin = 1; const uint32_t *pos = nullptr, *neg = nullptr; int np = 0, nn = 0; bool answer(uint32_t d) const { return find(pos, pos + np, d) != pos + np; } };

// Everything derived from one query. In training, `q.self` >= 0 and all table lookups exclude what that query contributed.
struct Ctx {
    vector<vector<Relative>> rl; vector<pair<uint32_t, int>> alias; vector<int> ya; vector<float> seen;   // spelling relatives per stem, those accepted as matches, reverse target and training count per stem
    Query q; vector<float> w, f, r;                                    // per token: necessity weight, idf, probability that a relevant passage contains the stem
    vector<uint8_t> keep; int n = 0; vector<uint32_t> u, us; vector<float> uw, uf, ur; vector<int> seq; float tw = 0, tfw = 0; int key = 0, key2 = -1; Slots um, em; vector<uint32_t> et; vector<float> ew; QWords qw;
    float format[N_FMT] = {0}, density[N_DEN] = {0}; vector<int> xt, xf, xy; vector<float> ft, fm; float ht = 0, hf = 0; vector<float> tp, tn, lh, lc, fa, fn, fr; vector<uint8_t> isq;
    vector<int> yy; vector<float> yw; vector<uint32_t> y1, y2; int n1 = 0, ykey = 0; vector<vector<int>> lc_; vector<vector<float>> lv_; vector<float> lu; vector<double> li, lr; unordered_map<int, int> lt; vector<double> ltr;   // reverse regression and its leave-one-out terms
    vector<uint32_t> au; vector<float> aw; int akey = -1;             // content stems for askedness
    vector<float> ma; vector<int32_t> slot; vector<vector<pair<int, float>>> pl; int np = 0; vector<pair<float, uint32_t>> ans; double mtw = 0; float mtop = 0; vector<uint32_t> tch;
    vector<uint32_t> qt; vector<float> qv; vector<Lexical::Buf> bf; vector<Hit> pool; vector<int> rk; vector<float> base, z; vector<int> ord; float mx[5]; vector<uint32_t> mt, td; vector<float> tz, mut; vector<double> w1, w2;   // coefficients of the two rankers for this query
};

struct Ranker {
    const Store& S; int nt; unordered_map<string, Arr> A; Lexical lex; Variants var; mutable Speller sp; mutable once_flag spelled; double N0 = 0;
    vector<float> rate, lcor, bidf, lidf, midf; vector<uint8_t> mskip;
    int ny = 0, nt1 = 0, nt2 = 0, nf1 = 0, nf2 = 0, nxt = 0, nxf = 0; vector<int32_t> ycol, t1, f1; Flat t2, f2; vector<float> ymean; vector<uint8_t> yok;
    vector<int32_t> xm, hm, ym; Flat pm; int oh = 0, op = 0, oc = 0, nx = 0, ny1 = 0;
    vector<vector<pair<uint32_t, float>>> inv; vector<float> mqn; vector<float> askst; Flat fm; const float* fs = nullptr; Classes cl; int nxy = 0, nnum = 0; Gam one, two, ask; vector<unique_ptr<Ctx>> free_; mutex mu;
    Ranker(const Store& s, int nt_) : S(s), nt(nt_) {}
    const Arr& arr(const string& k) const { static const Arr none; auto i = A.find(k); return i == A.end() ? none : i->second; }

    // ------------------------------------------------------------ derived structures, rebuilt when the tables they need arrive
    static int band(double df) { return min(15, 1 + int(log10(max(df, 1.)) * 2 + 1e-9)); }
    void ready_lexical() { lex.build(S, .6, .7, nt); lidf.resize(S.V); bidf.resize(S.V); for (size_t i = 0; i < S.V; i++) { double d = S.df(i); lidf[i] = float(log(S.N / max(1., d))); bidf[i] = float(log(1 + (S.N - d + .5) / (d + .5))); } }
    void ready_need() { N0 = *arr("need.docs").as<double>(); auto n = arr("need.n"), y = arr("need.y"), b = arr("need.rate"); rate.resize(S.V); lcor.resize(S.V); for (size_t i = 0; i < S.V; i++) { double d = S.df(i), c = (d + .5) / (S.N + 1), r = b.as<float>()[band(d * N0 / S.N)], a = int64_t(i) < n.r ? n.as<float>()[i] : 0, e = int64_t(i) < n.r ? y.as<float>()[i] : 0; rate[i] = float((e + 20 * r) / (a + 20)); lcor[i] = float(log((1 - c) / c)); } }
    static void index1(const Arr& a, size_t V, vector<int32_t>& o) { o.assign(V, -1); for (int64_t i = 0; i < a.r; i++) o[a.as<int64_t>()[i]] = i; }
    void ready_topic() {
        auto y = arr("topic.y"); ny = y.r; index1(y, S.V, ycol); index1(arr("topic.x1"), S.V, t1); nt1 = arr("topic.x1").r; nt2 = arr("topic.x2").r; t2.build(arr("topic.x2").as<uint64_t>(), nt2); nxt = nt1 + nt2 + 1; ymean.assign(ny, 0); yok.assign(ny, 0);
        atomic<int> k{0}; parallel(nt, [&](int) { for (int j; (j = k++) < ny;) { uint32_t s = y.as<int64_t>()[j]; double z = 0; for (uint64_t e = S.PO[s]; e < S.PO[s + 1]; e++) z += S.PF[e] / (S.PF[e] + .6 * (.3 + .7 * S.DL[S.PD[e]] / S.avg)); ymean[j] = float(z / S.N); yok[j] = size_t(S.df(s)) * 24 < S.N; } }); }
    void ready_frame() { index1(arr("frame.x1"), S.V, f1); nf1 = arr("frame.x1").r; nf2 = arr("frame.x2").r; f2.build(arr("frame.x2").as<uint64_t>(), nf2); nxf = 3 * nf1 + nf2 + 12; nxy = nxf + 3 * (cl.K + 1); }
    void ready_forms() { auto k = arr("form.k"); fm.build(k.as<uint64_t>(), k.r); fs = arr("form.s").as<float>(); }
    void ready_classes() { auto c = arr("class.id"); cl.set(c.as<int16_t>(), c.r); nxy = nxf + 3 * (cl.K + 1); }
    void ready_numeric() { nnum = arr("num.col").r; }
    void ready_variants() { auto k = arr("rel.k"); if (k) { var.known.build(k.as<uint64_t>(), k.r); auto c = arr("rel.c").as<float>(); var.kc.assign(c, c + k.r); } if (var.S) { var.annotate(); return; } if (auto o = arr("var.o")) var.load(S, o.as<int64_t>(), arr("var.r").as<Relative>()); else var.build(S, nt); }
    void ready_rev() { index1(arr("topic.y"), S.V, xm); index1(arr("rev.open"), S.V, hm); index1(arr("rev.y1"), S.V, ym); ny1 = arr("rev.y1").r; auto p = arr("rev.pair"); pm.build(p.as<uint64_t>(), p.r); oh = arr("topic.y").r; op = oh + arr("rev.open").r; oc = op + p.r; nx = oc + 65; }
    void ready_ask() { auto t = arr("ask.stem"); int64_t V0 = t.c; auto b = arr("ask.rate").as<float>(); int nf = t.r; askst.resize(nf * S.V); for (int f = 0; f < nf; f++) for (size_t i = 0; i < S.V; i++) askst[f * S.V + i] = int64_t(i) < V0 ? t.as<float>()[f * V0 + i] : b[band(S.df(i) * N0 / S.N)]; }
    void ready_memory() {
        auto id = arr("mem.idf"); midf = S.idf; for (int64_t i = 0; i < id.r; i++) midf[i] = id.as<float>()[i]; mskip.assign(S.V, 0); auto sk = arr("mem.skip"); for (int64_t i = 0; i < sk.r; i++) mskip[i] = sk.as<uint8_t>()[i];
        auto qo = arr("mem.qo").as<int64_t>(); auto qt = arr("mem.qt").as<uint32_t>(); int64_t n = arr("mem.qo").r - 1; inv.assign(S.V, {}); mqn.assign(n, 0); vector<uint32_t> u; for (int64_t i = 0; i < n; i++) { u.assign(qt + qo[i], qt + qo[i + 1]); sort(u.begin(), u.end()); u.erase(unique(u.begin(), u.end()), u.end()); double s = 0; for (auto t : u) if (t != ~0u) s += midf[t] * midf[t]; mqn[i] = float(1 / sqrt(max(s, 1e-9))); for (auto t : u) if (t != ~0u && !mskip[t]) inv[t].push_back({(uint32_t)i, midf[t] * midf[t] * mqn[i]}); } }
    bool ready(const string& p) { if (p == "lexical") ready_lexical(); else if (p == "need") ready_need(); else if (p == "topic") ready_topic(); else if (p == "frame") ready_frame(); else if (p == "rev") ready_rev(); else if (p == "ask") ready_ask(); else if (p == "memory") ready_memory(); else if (p == "variants") ready_variants(); else if (p == "forms") ready_forms(); else if (p == "classes") ready_classes(); else if (p == "numeric") ready_numeric(); else if (p == "one" || p == "two" || p == "ask.gam") { auto t = arr(p + ".t"), k = arr(p + ".k"), w = arr(p + ".w"); (p == "one" ? one : p == "two" ? two : ask).set(t.r, t.as<int32_t>(), k.as<float>(), k.r, w.as<double>(), w.r); } else return false; return true; }

    // ------------------------------------------------------------ query analysis
    // Words that the corpus lacks are read as their closest common spelling, unless they are ordinary words of the training corpus.
    void parse(string_view s, Query& q) const { q.t.clear(); q.s.clear(); scan(s, [&](const Tok& t) { if (t.punct || q.t.size() >= 4096) return; auto b = S.su.find(t.s); uint32_t id = b == S.su.end() ? ~0u : b->second, st = id != ~0u ? S.s2[id] : ~0u; if (id == ~0u) if (auto a = S.sv.find(stem_of(t.s)); a != S.sv.end()) st = a->second; if ((st == ~0u || !S.df(st)) && !ordinary(st)) if (int v = respell(t.s, 0); v >= 0) { id = v; st = S.s2[v]; } q.s.push_back(id); q.t.push_back(st); }); }
    bool ordinary(uint32_t s) const { auto& f = arr("mem.idf"); return s != ~0u && int64_t(s) < f.r && f.as<float>()[s] < 9.2f; }      // in more than one of 10,000 training passages
    bool rare(uint32_t s) const { return S.df(s) <= max<size_t>(2, S.N / 10000); }
    int respell(string_view w, uint32_t df) const { call_once(spelled, [&] { sp.index(S); }); return sp.find(w, max<uint32_t>({5, uint32_t(S.N / 100000), 20 * df})); }
    // Do two surfaces of one stem mean the same? 1 = identical, -1 = not known.
    float form_sim(uint32_t a, uint32_t b) const { if (a == b) return 1; if (a == ~0u || !fs) return -1; int i = fm.get(K2(min(a, b), max(a, b))); return i < 0 ? -1 : fs[i]; }
    bool has(uint32_t d, uint32_t s) const { auto a = S.BT + S.BO[d], z = S.BT + S.BO[d + 1]; auto p = lower_bound(a, z, s); return p < z && *p == s; }
    // Regression inputs of a query: frequent stems, frequent adjacent pairs, constant.
    void topic_inputs(const Query& q, vector<int>& x) const { x.clear(); int n = q.t.size(); for (int j = 0; j < n; j++) if (q.t[j] != ~0u) { if (t1[q.t[j]] >= 0) x.push_back(t1[q.t[j]]); if (j + 1 < n && q.t[j + 1] != ~0u) { int k = t2.get(K2(q.t[j], q.t[j + 1])); if (k >= 0) x.push_back(nt1 + k); } } x.push_back(nt1 + nt2); sort(x.begin(), x.end()); x.erase(unique(x.begin(), x.end()), x.end()); }
    // Question frame: very frequent stems and pairs, first and last word, length.
    void frame_inputs(const Query& q, vector<int>& x) const { x.clear(); int n = q.t.size(); auto id = [&](uint32_t s) { return s == ~0u ? -1 : f1[s]; }; for (int j = 0; j < n; j++) if (q.t[j] != ~0u) { if (id(q.t[j]) >= 0) x.push_back(id(q.t[j])); if (j + 1 < n && q.t[j + 1] != ~0u) { int k = f2.get(K2(q.t[j], q.t[j + 1])); if (k >= 0) x.push_back(nf1 + k); } } int b = nf1 + nf2; x.push_back(b++); if (n) { int a = id(q.t[0]), z = id(q.t[n - 1]); if (a >= 0) x.push_back(b + a); if (z >= 0) x.push_back(b + nf1 + z); } x.push_back(b + 2 * nf1 + min(n, 10)); sort(x.begin(), x.end()); x.erase(unique(x.begin(), x.end()), x.end()); }
    static float leverage(const vector<int>& x, const Arr& P) { double z = 0; for (int a : x) for (int b : x) z += P.as<float>()[size_t(a) * P.c + b]; return float(z); }
    void weights(Ctx& c) const {
        auto& q = c.q; int n = q.t.size(); c.w.assign(n, 0); c.f.assign(n, 0); c.r.assign(n, .5f); auto cn = arr("need.n"), cy = arr("need.y"), br = arr("need.rate"); unordered_map<uint32_t, int> at; vector<pair<float, int>> dist;
        for (int j = 0; j < n; j++) if (q.t[j] != ~0u) { uint32_t s = q.t[j]; float r = rate[s]; if (q.self >= 0) { double y = has(q.pos[0], s); r = float((cy.as<float>()[s] - y + 20 * br.as<float>()[band(S.df(s) * N0 / S.N)]) / (cn.as<float>()[s] - 1 + 20)); } c.r[j] = r; float p = min(max(r, .01f), .99f); c.w[j] = max(0.f, logf(p / (1 - p)) + lcor[s]); c.f[j] = bidf[s]; if (at.emplace(s, j).second) dist.push_back({-c.w[j], j}); }
        c.keep.assign(n, 1); if ((int)dist.size() > CAP) { sort(dist.begin(), dist.end()); unordered_map<uint32_t, int> ok; for (int i = 0; i < CAP; i++) ok[q.t[dist[i].second]] = 1; for (int j = 0; j < n; j++) c.keep[j] = q.t[j] != ~0u && ok.count(q.t[j]); }
        c.u.clear(); c.us.clear(); c.uw.clear(); c.uf.clear(); c.ur.clear(); c.seq.clear(); c.um.reset(CAP * 5); c.tw = c.tfw = 0;
        for (int j = 0; j < n; j++) { uint32_t s = q.t[j]; if (s == ~0u || !c.keep[j] || !S.df(s)) { c.seq.push_back(-1); continue; } int k = c.um.get(s); if (k < 0) { k = c.u.size(); c.um.add(s, k); c.u.push_back(s); c.us.push_back(q.s[j]); c.uw.push_back(c.w[j]); c.uf.push_back(c.f[j]); c.ur.push_back(c.r[j]); c.tw += c.w[j]; c.tfw += c.f[j]; } c.seq.push_back(k); }
        c.n = c.u.size(); c.key = 0; for (int a = 1; a < c.n; a++) if (c.uw[a] > c.uw[c.key]) c.key = a; c.key2 = -1; for (int a = 0; a < c.n; a++) if (a != c.key && (c.key2 < 0 || c.uw[a] > c.uw[c.key2])) c.key2 = a; c.tw = max(c.tw, 1e-3f); c.tfw = max(c.tfw, 1e-3f); 
        // Spelling relatives (percent / percentage, misspellings) count as occurrences unless their contexts are known to differ.
        c.alias.clear(); c.rl.resize(max<size_t>(c.rl.size(), CAP)); for (int k = 0; k < c.n; k++) { c.rl[k].clear(); if (!var.S || c.uw[k] <= 1) continue; var.get(c.u[k], c.rl[k]); int m = 0; for (auto& r : c.rl[k]) if (r.dice >= .6f && (r.cos < 0 ? r.lift >= 2 : r.cos >= .2f) && m < 4 && c.um.get(r.s) < 0) { c.um.add(r.s, k); c.alias.push_back({r.s, k}); m++; }
            if (rare(c.u[k]) && c.us[k] != ~0u && m < 4) if (int v = respell(S.surf[c.us[k]], S.df(c.u[k])); v >= 0 && c.um.get(S.s2[v]) < 0) { c.um.add(S.s2[v], k); c.alias.push_back({S.s2[v], k}); } }
        c.qw.set(c.u, c.uw, c.alias);
    }
    // Sum of table rows for the active inputs.
    static void sum_rows(const vector<int>& x, const float* W, size_t C, vector<float>& o, const Par& par) { o.resize(C); par.each(C, 8192, [&](int, int64_t a, int64_t b) { fill(o.begin() + a, o.begin() + b, 0.f); for (int i : x) { const float* r = W + size_t(i) * C; float* y = o.data(); for (int64_t j = a; j < b; j++) y[j] += r[j]; } }); }
    void remove_bags(vector<float>& v, float g, const uint32_t* D, int n) const { int m = 0; for (int i = 0; i < n; i++) m += D[i] != ~0u; if (m) for (int i = 0; i < n; i++) if (D[i] != ~0u) for (uint64_t e = S.BO[D[i]]; e < S.BO[D[i] + 1]; e++) { int j = ycol[S.BT[e]]; if (j >= 0) v[j] -= g / m * S.sat(e, D[i]); } for (auto& x : v) x /= 1 - g; }
    // Expected passage vocabulary for this query: under relevance, and among hard negatives.
    void topics(Ctx& c, const Par& par, bool negatives) const {
        topic_inputs(c.q, c.xt); sum_rows(c.xt, arr("topic.pos").as<float>(), ny, c.tp, par); c.ht = c.q.self >= 0 ? leverage(c.xt, arr("topic.inv")) : 0; if (c.ht > 0) remove_bags(c.tp, c.ht, c.q.pos, c.q.np);
        if (negatives) { sum_rows(c.xt, arr("topic.neg").as<float>(), ny, c.tn, par); if (c.ht > 0) remove_bags(c.tn, c.ht, c.q.neg, c.q.nn); c.lh.resize(ny); c.lc.resize(ny); par.each(ny, 4096, [&](int, int64_t a, int64_t b) { for (int64_t j = a; j < b; j++) { float p = max(c.tp[j], 0.f); c.lh[j] = logf((p + 2e-3f) / (max(c.tn[j], 0.f) + 2e-3f)); c.lc[j] = logf((p + 2e-4f) / (ymean[j] + 2e-4f)); } }); }
        for (int j : c.tch) if (j < (int)c.isq.size()) c.isq[j] = 0; c.tch.clear(); c.isq.resize(ny, 0); for (uint32_t s : c.q.t) if (s != ~0u && ycol[s] >= 0) { c.isq[ycol[s]] = 1; c.tch.push_back(ycol[s]); }
        static thread_local vector<pair<float, int>> g; g.clear(); for (int j = 0; j < ny; j++) if (c.tp[j] > .004f && yok[j] && !c.isq[j]) { float l = logf((c.tp[j] + 2e-4f) / (ymean[j] + 2e-4f)); if (l > 0) g.push_back({-c.tp[j] * l, j}); }
        int m = min<int>(EXPAND, g.size()); partial_sort(g.begin(), g.begin() + m, g.end()); c.et.clear(); c.ew.clear(); c.em.reset(EXPAND); auto y = arr("topic.y").as<int64_t>(); for (int j = 0; j < m; j++) { int k = g[j].second; c.em.add(y[k], c.et.size()); c.et.push_back(y[k]); c.ew.push_back(logf((c.tp[k] + 2e-4f) / (ymean[k] + 2e-4f))); }
    }
    void first(Ctx& c, int depth, const Par& par, bool expand = true) const { c.qt.clear(); c.qv.clear(); for (size_t j = 0; j < c.q.t.size(); j++) if (c.q.t[j] != ~0u) { c.qt.push_back(c.q.t[j]); c.qv.push_back(c.w[j]); } for (auto& a : c.alias) { c.qt.push_back(a.first); c.qv.push_back(.5f * c.uw[a.second]); } if (expand) for (size_t j = 0; j < c.et.size(); j++) { c.qt.push_back(c.et[j]); c.qv.push_back(.2f * c.ew[j]); } const auto& q = c.q; if (q.thin < 1) depth = max(depth, int(min(60000.f, 300 / q.thin))); lex.search(c.qt, c.qv, depth, par, c.bf, c.pool);
        if ((int)c.pool.size() < depth) { bool more = false; for (size_t j = 0, i = 0; j < c.q.t.size(); j++) if (c.q.t[j] != ~0u) { float f = .01f * c.f[j]; if (c.qv[i] < f) { c.qv[i] = f; more = true; } i++; } if (more) lex.search(c.qt, c.qv, depth, par, c.bf, c.pool); }   // few passages share a telling word with the query: admit those that share only its common words
        if (q.skip != ~0u) erase_if(c.pool, [&](const Hit& x) { return x.d == q.skip; }); if (q.thin < 1) erase_if(c.pool, [&](const Hit& x) { return mix(x.d, uint32_t(q.id)) >= q.thin * 4294967296.0 && !q.answer(x.d); }); }
    // Query-level columns: length, how much the text looks like the questions behind the tables (a linear score of frame inputs), size of the corpus.
    void format(Ctx& c) const { c.format[0] = log1pf(c.q.t.size()); c.format[1] = 0; c.format[2] = log10f(max(1.f, S.N * c.q.thin)); if (auto w = arr("format.w")) { frame_inputs(c.q, c.xf); for (int i : c.xf) c.format[1] += w.as<float>()[i]; } blend("one", c.format[1], c.w1); blend("two", c.format[1], c.w2); }
    // Each ranker has two sets of coefficients for the same terms: .w for texts of any form, .q for questions that look for answers. A query uses the mixture given by how much it looks like a question;
    // the larger the part of the corpus that consists of questions itself, the less the second set counts.
    static float question(float likeness) { return min(1.f, max(0.f, (likeness + .5f) / .7f)); }
    void blend(const char* name, float likeness, vector<double>& o) const { auto w = arr(string(name) + ".w"), q = arr(string(name) + ".q"); auto share = arr("corpus.q"); double r = q ? question(likeness) * (share ? 1 - *share.as<double>() : 1) : 0; o.resize(w.r); for (int64_t i = 0; i < w.r; i++) o[i] = r > 0 ? (1 - r) * w.as<double>()[i] + r * q.as<double>()[i] : w.as<double>()[i]; }

    // ------------------------------------------------------------ lexical columns
    // Word positions of every matched stem; returns the number of words.
    void positions(const Ctx& c, uint32_t d, Scratch& z) const;
    void base_row(const Ctx& c, uint32_t d, float* F, Scratch& z) const;
    void pool_row(const Ctx& c, uint32_t d, float* o, Scratch& z) const;
    void topic_row(const Ctx& c, uint32_t d, float* f) const;
    // ------------------------------------------------------------ reverse regression
    void rev_inputs(uint32_t d, vector<int>& c, vector<float>& v, vector<int>& pr) const;
    void rev_prepare(Ctx& c, Scratch& z) const;
    void rev_loo_target(Ctx& c, int y, bool typed, double* o) const;
    void rev_row(const Ctx& c, uint32_t d, float* o, Scratch& z) const;
    void term_prepare(Ctx& c) const;
    void term_row(const Ctx& c, uint32_t d, float* o, Scratch& z) const;   // after pool_row and rev_row of the same passage
    // ------------------------------------------------------------ stage two
    void frames(Ctx& c, const Par& par, Scratch& z) const;
    void residuals(Ctx& c, const Par& par, const float* const* fixed = nullptr) const;
    void numeric_bins(const float* x, uint8_t* o) const;
    void numeric_columns(const Ctx& c, const uint8_t* bins, float* o) const;
    void class_inputs(const Ctx& c, vector<int>& x) const;
    void variant_row(const Ctx& c, uint32_t d, float* o) const;
    void event_row(const Ctx& c, uint32_t d, float* anchored, float* residual, Scratch& z) const;
    int ask_rows(uint32_t d, int fold, vector<AskRow>& o) const;
    void ask_context(Ctx& c, uint32_t d, vector<AskRow>& o, Scratch& z) const;
    void ask_doc(uint32_t d, Scratch& z) const;                        // log-odds for every content stem, full tables
    void ask_prepare(Ctx& c) const;
    void ask_row(const Ctx& c, const uint32_t* st, const float* eta, int n, float* o) const;
    void memory_prepare(Ctx& c) const;
    void memory_row(const Ctx& c, uint32_t d, float* o, Scratch& z) const;
    void mutual(Ctx& c, const vector<uint32_t>& d, const vector<float>& s, vector<float>& out, const Par& par, vector<Scratch>& sc) const;
    // ------------------------------------------------------------ pipeline
    void one_row(const Ctx& c, int i, float* x, Scratch& z) const;     // all stage-one columns of pool entry i
    void stage_one(Ctx& c, const Par& par, vector<Scratch>& sc) const;
    void full_row(Ctx& c, int j, float* x, Scratch& z) const;          // all columns of the j-th best passage after stage one
    static void totals(float* x) { float s[N_TOT] = {0}; for (int j = 0; j < NRES; j++) s[j >= NALL] += x[C_RES + j]; for (int j = 0; j < N_NUM; j++) s[2] += x[C_NUM + j]; memcpy(x + C_TOT, s, sizeof s); }   // sums of the three residual tables
    void until_one(Ctx& c, int depth, const Par& par, vector<Scratch>& sc) const;
    void until_two(Ctx& c, int keep, const Par& par, vector<Scratch>& sc) const;
    Query fit_query(int64_t i) const;
};
struct Handle { Store store; Ranker rank; unique_ptr<Pool> pool; vector<Scratch> sc; Ctx ctx; Handle(const string& d, int nt) : store(d), rank(store, nt) {} };
