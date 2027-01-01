// Discrete events describing what surrounds the matched query words in a passage. Event ids index tables learned from labels.
// "Anchored" events look around the best run of matched words; "local" events are tied to the role of each query word or to hashed patterns.
#pragma once
#include "index.hpp"

struct Slots {                                                         // small open-addressing map: stem id -> index
    vector<uint32_t> k; vector<int16_t> v; uint32_t m = 0;
    void reset(int cap) { uint32_t c = 64; while (c < uint32_t(cap) * 4) c *= 2; if (k.size() != c) { k.assign(c, ~0u); v.assign(c, -1); } else fill(k.begin(), k.end(), ~0u); m = c - 1; }
    static uint32_t h(uint32_t x) { x *= 0x9E3779B1u; return x ^ x >> 15; }
    bool add(uint32_t x, int y) { uint32_t i = h(x) & m; while (k[i] != ~0u) { if (k[i] == x) return false; i = (i + 1) & m; } k[i] = x; v[i] = int16_t(y); return true; }
    int get(uint32_t x) const { uint32_t i = h(x) & m; while (k[i] != ~0u) { if (k[i] == x) return v[i]; i = (i + 1) & m; } return -1; }
};
// Distinct query stems with weights; role 0 is the heaviest stem.
struct QWords {
    vector<uint32_t> st; vector<float> w; vector<int> role; float tw = 0, thr = 0; int n = 0; Slots m;
    // alias: spelling relatives that count as occurrences of a query stem
    void set(const vector<uint32_t>& s, const vector<float>& w_, const vector<pair<uint32_t, int>>& alias) { st = s; w = w_; n = st.size(); m.reset(max<int>(n + alias.size(), 1)); tw = 0; float mx = 0; for (int i = 0; i < n; i++) { m.add(st[i], i); tw += w[i]; mx = max(mx, w[i]); } thr = min(1.5f, .4f * mx); for (auto& a : alias) m.add(a.first, a.second); role.assign(n, 0); vector<int> o(n); for (int i = 0; i < n; i++) o[i] = i; stable_sort(o.begin(), o.end(), [&](int a, int b) { return w[a] > w[b]; }); for (int i = 0; i < n; i++) role[o[i]] = i; }
};
// A passage seen through a query: surface ids, index of the matched query stem (or -1), the two best runs of matched stems.
struct View {
    int n = 0; const uint32_t* raw = nullptr; vector<uint32_t> t; vector<int> k; float bw = -1, w2 = -1; int bs = 0, be = 0, s1 = 0, e1 = 0;
    void set(const Store& S, const QWords& q, uint32_t d) {
        uint64_t a = S.O[d]; n = int(S.O[d + 1] - a); raw = S.T + a; t.resize(n); k.resize(n); bw = w2 = -1; bs = be = s1 = e1 = 0;
        for (int i = 0; i < n; i++) { t[i] = raw[i] & ID; k[i] = t[i] >= P_COUNT ? q.m.get(S.s2[t[i]]) : -1; }
        for (int i = 0; i < n;) {                                      // runs of consecutive matched stems, trimmed to stems that carry weight
            if (k[i] < 0) { i++; continue; } int j = i; while (j < n && k[j] >= 0) j++; int s = i, e = j; while (s < e && q.w[k[s]] < q.thr) s++; while (e > s && q.w[k[e - 1]] < q.thr) e--;
            if (s < e) { float w = 0; uint64_t seen = 0; for (int x = s; x < e; x++) if (!(seen >> (k[x] & 63) & 1)) { w += q.w[k[x]]; seen |= 1ull << (k[x] & 63); }
                if (w > bw * 1.0001f) { w2 = bw; s1 = bs; e1 = be; bw = w; bs = s; be = e; } else if (w > w2 * 1.0001f) { w2 = w; s1 = s; e1 = e; } }
            i = j;
        }
    }
    bool stop(int i) const { return stop_mark(t[i]); }
};
static inline int near_bucket(int b) { return b == 0 ? 0 : b == 1 ? 1 : b == 2 ? 2 : b <= 4 ? 3 : b <= 8 ? 4 : b <= 16 ? 5 : b <= 32 ? 6 : 7; }

constexpr int DW = 10000;                                              // stems that count as passage-word events
enum { O_N1 = 0, O_P1 = O_N1 + A_, O_N2 = O_P1 + A_, O_P2 = O_N2 + A_, O_F1 = O_P2 + A_, O_S = O_F1 + A_, O_NN = O_S + A_, O_PN = O_NN + J_ * J_, O_POS = O_PN + J_ * J_, O_D = O_POS + 64, O_W = O_D + DW, O_SH = O_W + A_, O_M = O_SH + 128, O_K1 = O_M + 4000, O_K2 = O_K1 + A_, O_R2 = O_K2 + A_, O_PJ = O_R2 + A_, O_END = O_PJ + 8 * J_ };
constexpr int NA_ = 17;                                                // families of anchored events
template <class F> static void anchored_events(const Store& S, const QWords& q, const View& v, F&& emit) {
    const auto& t = v.t; const auto& k = v.k; int n = v.n, bs = v.bs, be = v.be; if (n <= 0) return;
    auto C = [&](int i) { return i < 0 || i >= n ? 0 : (int)S.cls[t[i]]; }; auto J = [&](int i) { return i < 0 || i >= n ? 0 : (int)S.jc[t[i]]; };
    emit(4, O_F1 + C(0));
    if (v.bw >= 0) {
        emit(0, O_N1 + C(be)); emit(1, O_P1 + C(bs - 1)); emit(2, O_N2 + C(be + 1)); emit(3, O_P2 + C(bs - 2)); emit(6, O_NN + J(be) * J_ + J(be + 1)); emit(7, O_PN + J(bs - 1) * J_ + J(be));
        int c = q.tw > 0 ? min(3, int(4 * v.bw / (q.tw * 1.0001f))) : 0; emit(8, O_POS + near_bucket(bs) * 4 + c);
        int l = bs, r = be; while (l > 0 && !v.stop(l - 1)) l--; while (r < n && !v.stop(r)) r++; if (r < n) r++;
        for (int i = l; i < r; i++) if (i < bs || i >= be) emit(5, O_S + C(i));
        for (int i = max(0, bs - 6); i < min(n, be + 6); i++) if (i < bs || i >= be) emit(10, O_W + C(i));
        emit(16, O_PJ + near_bucket(bs) * J_ + J(be)); if (v.w2 >= 0) emit(15, O_R2 + C(v.e1));
    } else emit(8, O_POS + 32);
    int len = 0, st = 1, num = 0, cur = 0, qu = 0, col = 0, cap = 0, comma = 0; uint64_t hit = 0;
    for (int i = 0; i < n; i++) { if (t[i] >= P_COUNT) { len++; num += S.ncl[t[i]] > 0; cap += casebits(v.raw[i]) != 0; if (k[i] >= 0) hit |= 1ull << (k[i] & 63); } else { st += t[i] == P_STOP; cur += t[i] == P_CUR; qu += t[i] == P_QUES; col += t[i] == P_COLON; comma += t[i] == P_COMMA; } }
    auto lg = [](int x) { int b = 0; while (x > 0) { x >>= 1; b++; } return min(b, 7); }; int o = O_SH;
    emit(11, o + min(15, len / 12)); emit(11, o + 16 + min(st, 9)); emit(11, o + 32 + lg(num)); emit(11, o + 40 + min(cur, 7)); emit(11, o + 48 + min(qu, 7)); emit(11, o + 56 + min(col, 7)); emit(11, o + 64 + min(15, len ? 32 * cap / len : 0)); emit(11, o + 80 + lg(comma)); emit(11, o + 88 + (t[n - 1] == P_STOP ? 0 : t[n - 1] < P_COUNT ? 1 : 2)); emit(11, o + 92 + (casebits(v.raw[0]) ? 1 : 0));
    for (int x = 0; x < q.n; x++) if (q.st[x] < 2000) emit(12, O_M + 2 * q.st[x] + (hit >> (x & 63) & 1));
    int k1 = -1, k2 = -1; for (int x = 0; x < q.n; x++) if (k1 < 0 || q.w[x] > q.w[k1]) { k2 = k1; k1 = x; } else if (k2 < 0 || q.w[x] > q.w[k2]) k2 = x;
    bool d1 = false, d2 = false; for (int i = 0; i < n; i++) if (k[i] >= 0) { if (k[i] == k1 && !d1) { emit(13, O_K1 + C(i + 1)); d1 = true; } if (k[i] == k2 && !d2) { emit(14, O_K2 + C(i + 1)); d2 = true; } }
    for (int i = 0; i < n; i++) if (t[i] >= P_COUNT && k[i] < 0 && S.s2[t[i]] < DW) emit(9, O_D + (int)S.s2[t[i]]);
}

constexpr int H1_ = 1 << 15, H2_ = 1 << 13;
enum { F_N = 0, F_P = F_N + 3 * A_, F_GAP = F_P + 3 * A_, F_SB = F_GAP + A_, F_TR = F_SB + H1_, F_DS = F_TR + H1_, F_SP = F_DS + H2_, F_NU = F_SP + 64, F_NP = F_NU + A_, F_COV = F_NP + A_, F_ORD = F_COV + 256, F_S1 = F_ORD + 64, F_WB = F_S1 + 10000, F_Q = F_WB + 10000, F_END = F_Q + 4096 };
constexpr int NL_ = 14, NALL = NL_ + NA_, DALL = F_END + O_END;        // local families; all families; size of the joint event space
static inline uint32_t mix(uint32_t a, uint32_t b, uint32_t c = 0) { uint64_t h = a * 0x9E3779B97F4A7C15ull ^ (b + 0x7F4A7C15ull) * 0xBF58476D1CE4E5B9ull ^ (c + 77ull) * 0x94D049BB133111EBull; h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; return uint32_t(h >> 32); }
template <class F> static void local_events(const Store& S, const QWords& q, const View& v, F&& emit) {
    const auto& t = v.t; const auto& k = v.k; int n = v.n, bs = v.bs, be = v.be; if (n <= 0) return;
    auto C = [&](int i) { return i < 0 || i >= n ? 0u : (uint32_t)S.cls[t[i]]; };
    int cnt[3] = {0, 0, 0}, fp[3] = {-1, -1, -1}; uint32_t cov = 0;
    for (int i = 0; i < n; i++) if (k[i] >= 0) { int r = q.role[k[i]]; if (r < 5) cov |= 1u << r; if (r < 3) { if (fp[r] < 0) fp[r] = i; if (cnt[r] < 3) { cnt[r]++; emit(0, F_N + r * A_ + C(i + 1)); emit(1, F_P + r * A_ + C(i - 1)); } } }
    emit(9, F_COV + (min(q.n, 7) * 32 + cov) % 256); emit(5, F_DS + mix(C(0), C(1), C(2)) % (H2_ / 2)); emit(5, F_DS + H2_ / 2 + mix(C(0), C(1)) % (H2_ / 2));
    int o = 0, g = 0; if (fp[0] >= 0 && fp[1] >= 0) o = fp[0] < fp[1] ? 1 : 2; if (o) { int x = abs(fp[0] - fp[1]); g = x == 1 ? 0 : x == 2 ? 1 : x <= 4 ? 2 : x <= 10 ? 3 : x <= 25 ? 4 : 5; } int h = fp[2] >= 0 ? (fp[2] < max(fp[0], 0) ? 1 : 2) : 0; emit(10, F_ORD + o * 21 + g * 3 + h);
    if (v.bw < 0) return;
    if (v.w2 >= 0) { int l = min(be, v.e1), r = max(bs, v.s1); if (r - l <= 12) for (int i = l; i < r; i++) emit(2, F_GAP + C(i)); }
    int l = bs, r = be, si = 0, ns = 0; while (l > 0 && !v.stop(l - 1)) l--; while (r < n && !v.stop(r)) r++; if (r < n) r++; for (int i = 0; i < n; i++) if (v.stop(i)) { ns++; if (i < l) si++; } emit(6, F_SP + min(si, 7) * 8 + min(ns, 7));
    // Matched words are replaced by one symbol, so the pattern is counted and not the topic.
    auto G = [&](int i) { return i < 0 || i >= n ? 0u : k[i] >= 0 ? 3007u : C(i); };
    for (int i = l; i + 1 < r; i++) if (k[i] < 0 || k[i + 1] < 0) emit(3, F_SB + mix(G(i), G(i + 1)) % H1_);
    emit(4, F_TR + mix(G(bs - 1), G(be), G(be + 1)) % (H1_ / 2)); emit(4, F_TR + H1_ / 2 + mix(G(be), G(be + 1), G(be + 2)) % (H1_ / 4)); emit(4, F_TR + 3 * (H1_ / 4) + mix(G(bs - 3), G(bs - 2), G(bs - 1)) % (H1_ / 4));
    for (int i = l; i < r; i++) if (S.ncl[t[i]] > 0 && S.ncl[t[i]] < 5) { emit(7, F_NU + C(i + 1)); emit(8, F_NP + C(i - 1)); }
    for (int i = l; i < r; i++) if (t[i] >= P_COUNT && k[i] < 0) { uint32_t s = S.s2[t[i]]; if (s < 10000) { emit(11, F_S1 + (int)s); if (i >= bs - 8 && i < be + 8) emit(12, F_WB + (int)s); } }
    for (int i = max(l, bs - 4); i < min(r, be + 4); i++) if (t[i] >= P_COUNT && k[i] < 0) for (int x = 0; x < min(q.n, 6); x++) if (q.st[x] < 1500) emit(13, F_Q + mix(q.st[x], C(i)) % 4096);
}

// The same surroundings with words replaced by corpus-derived word classes (names, places, companies, units, ...).
constexpr int NY_ = 23, HT_ = 1 << 15;
struct Classes {
    int K = 0, D = 0, off[NY_ + 1] = {0}; const int16_t* c = nullptr; size_t n = 0;
    void set(const int16_t* c_, size_t n_) { c = c_; n = n_; K = 0; for (size_t i = 0; i < n; i++) K = max(K, c[i] + 1); int M = K + 18; const int sz[NY_] = {M, M, M, M, M, M, M, 3 * M, 3 * M, HT_, HT_, 2 * M, M, 5 * M, HT_ / 2, M, DW, DW, DW, HT_ / 2, HT_, HT_, HT_ / 2}; D = 0; for (int i = 0; i < NY_; i++) { off[i] = D; D += sz[i]; } off[NY_] = D; }
    int of(uint32_t surface) const { return surface < n && c[surface] >= 0 ? c[surface] : K; }
};
template <class F> static void typed_events(const Store& S, const Classes& y, const QWords& q, const View& v, F&& emit) {
    const auto& t = v.t; const auto& k = v.k; int n = v.n, bs = v.bs, be = v.be, K = y.K; if (n <= 0) return; const int* off = y.off; const int M = K + 18;
    auto G = [&](int i) { return i < 0 || i >= n ? K + 1 : t[i] < P_COUNT ? K + 2 + (int)t[i] : y.of(t[i]); }; auto C = [&](int i) { return i < 0 || i >= n ? 0u : (uint32_t)S.cls[t[i]]; };
    emit(11, off[11] + G(0)); emit(11, off[11] + M + G(1)); int cnt[3] = {0, 0, 0}; for (int i = 0; i < n; i++) if (k[i] >= 0) { int r = q.role[k[i]]; if (r < 3 && cnt[r] < 3) { cnt[r]++; emit(7, off[7] + r * M + G(i + 1)); emit(8, off[8] + r * M + G(i - 1)); } }
    for (int i = 0; i < n; i++) if (t[i] >= P_COUNT && k[i] < 0) { int g = G(i); emit(6, off[6] + g); if (casebits(v.raw[i])) emit(15, off[15] + g); }
    for (int i = 0; i + 1 < n; i++) if (S.ncl[t[i]] > 0) emit(13, off[13] + (S.ncl[t[i]] - 1) * M + G(i + 1));
    if (v.bw < 0) return;
    emit(0, off[0] + G(be)); emit(1, off[1] + G(bs - 1)); emit(2, off[2] + G(be + 1)); emit(3, off[3] + G(bs - 2)); if (v.w2 >= 0) emit(12, off[12] + G(v.e1));
    int l = bs, r = be; while (l > 0 && !v.stop(l - 1)) l--; while (r < n && !v.stop(r)) r++; if (r < n) r++;
    for (int i = l; i < r; i++) if (k[i] < 0) emit(4, off[4] + G(i)); for (int i = max(0, bs - 6); i < min(n, be + 6); i++) if (k[i] < 0) emit(5, off[5] + G(i));
    emit(9, off[9] + mix(C(be), G(be + 1), 1) % HT_); emit(9, off[9] + mix(C(be) * 4096 + C(be + 1), G(be + 2), 2) % HT_); emit(10, off[10] + mix(G(bs - 2), C(bs - 1), 3) % HT_); emit(14, off[14] + mix(G(be), G(be + 1), 4) % (HT_ / 2)); emit(14, off[14] + mix(G(bs - 1), G(be), 5) % (HT_ / 2));
    // Words with direction: up to eight after the match, up to eight before it, the next three; how the best sentence starts; each matched stem with its neighbours; a passage that opens with the match.
    auto W = [&](int i) { return i < 0 || i >= n ? 0u : k[i] >= 0 ? 3007u : C(i); }; auto stem = [&](int i) { return t[i] >= P_COUNT && k[i] < 0 ? S.s2[t[i]] : ~0u; };
    for (int i = be; i < min(r, be + 8); i++) if (uint32_t s = stem(i); s < uint32_t(DW)) { emit(16, off[16] + (int)s); if (i < be + 3) emit(18, off[18] + (int)s); } for (int i = max(l, bs - 8); i < bs; i++) if (uint32_t s = stem(i); s < uint32_t(DW)) emit(17, off[17] + (int)s);
    emit(19, off[19] + mix(W(l), W(l + 1), W(l + 2)) % (HT_ / 2)); int c2[3] = {0, 0, 0}; for (int i = 0; i < n; i++) if (k[i] >= 0) { int r = q.role[k[i]]; if (r < 3 && c2[r] < 2) { c2[r]++; emit(20, off[20] + mix(q.st[k[i]], C(i + 1), 7) % HT_); emit(21, off[21] + mix(q.st[k[i]], C(i - 1), 8) % HT_); } }
    if (bs <= 2) emit(22, off[22] + mix(C(be), C(be + 1), bs) % (HT_ / 2));
}
