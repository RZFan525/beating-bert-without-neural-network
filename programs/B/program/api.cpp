// C interface used by Python.
#include "rank.hpp"
#include <unordered_set>
extern "C" {
void* rk_open(const char* dir, int nt) { return new Handle(dir, nt); }
void rk_info(void* h, double* o) { auto& s = ((Handle*)h)->store; o[0] = s.N; o[1] = s.V; o[2] = s.S; o[3] = s.avg; o[4] = double(s.BO[s.N]); }
void rk_close(void* h) { delete (Handle*)h; }
void rk_widen(const uint16_t* a, float* o, int64_t n, int nt) { atomic<int64_t> k{0}; constexpr int64_t B = 1 << 20; parallel(nt, [&](int) { for (int64_t i; (i = k.fetch_add(B)) < n;) from_half(a + i, o + i, min(B, n - i)); }); }
void rk_set(void* h, const char* name, const void* p, int64_t r, int64_t c) { ((Handle*)h)->rank.A[name] = Arr{p, r, c}; }
int rk_ready(void* h, const char* part) { return ((Handle*)h)->rank.ready(part); }
void rk_df(void* h, int64_t* o) { auto& s = ((Handle*)h)->store; for (size_t i = 0; i < s.V; i++) o[i] = s.df(i); }
int rk_id(void* h, uint32_t d, char* b, int cap) { auto& S = ((Handle*)h)->store; auto s = S.ids[S.part[d]]; int n = min<int>(cap, s.size()); memcpy(b, s.data(), n); return n; }
// Token stream of many texts: offsets o (n + 1) and stem and surface ids. Returns the token count; call with t = null to size.
int64_t rk_parse(void* h, int64_t n, const int64_t* to, const char* text, int64_t* o, uint32_t* t, uint32_t* s, int nt) {
    auto& H = *(Handle*)h; vector<Query> q(n); atomic<int64_t> k{0}; parallel(nt, [&](int) { for (int64_t a; (a = k.fetch_add(256)) < n;) for (int64_t i = a; i < min(n, a + 256); i++) H.rank.parse(string_view(text + to[i], to[i + 1] - to[i]), q[i]); }); int64_t m = 0; for (int64_t i = 0; i < n; i++) { o[i] = m; if (t) { copy(q[i].t.begin(), q[i].t.end(), t + m); copy(q[i].s.begin(), q[i].s.end(), s + m); } m += q[i].t.size(); } o[n] = m; return m;
}
// Numbers of documents given by concatenated ids; ~0 when unknown. In a store without split documents these are the rows.
void rk_rows(void* h, int64_t n, const int64_t* o, const char* b, uint32_t* out) { auto& s = ((Handle*)h)->store; unordered_map<string_view, uint32_t> m; m.reserve(s.N); for (size_t i = 0; i < s.ids.n; i++) m.emplace(s.ids[i], i); for (int64_t i = 0; i < n; i++) { auto e = m.find(string_view(b + o[i], o[i + 1] - o[i])); out[i] = e == m.end() ? ~0u : e->second; } }
// Share of the corpus that itself looks like questions (0 to 1), from at most `most` evenly spaced rows.
double rk_questions(void* h, int64_t most, int nt) {
    auto& H = *(Handle*)h; auto& S = H.store; auto w = H.rank.arr("format.w"); int64_t n = min<int64_t>(most, S.N); if (!w || !n) return 0; vector<float> v(n); atomic<int64_t> k{0};
    parallel(nt, [&](int) { Query q; vector<int> x; for (int64_t a; (a = k.fetch_add(256)) < n;) for (int64_t i = a; i < min(n, a + 256); i++) { size_t d = size_t(double(i) * S.N / n); q.t.clear(); for (uint64_t e = S.O[d]; e < S.O[d + 1]; e++) if ((S.T[e] & ID) >= P_COUNT) q.t.push_back(S.s2[S.T[e] & ID]); float z = 0; if (!q.t.empty()) { H.rank.frame_inputs(q, x); for (int j : x) z += w.as<float>()[j]; z = Ranker::question(z); } v[i] = z; } }); double z = 0; for (float a : v) z += a; return z / n;
}
// One query, all steps. Returns the number of results; optionally the stage at which each result was scored.
// Rows in order of their scores -> documents. A document is as likely as all its pieces together: log of the summed exponentials of their scores.
static void documents(const Store& S, vector<uint32_t>& row, vector<float>& score) {
    unordered_map<uint32_t, int> at; vector<uint32_t> best; vector<double> sum; vector<float> mx; for (size_t i = 0; i < row.size(); i++) { auto e = at.emplace(S.part[row[i]], (int)best.size()); if (e.second) { best.push_back(row[i]); mx.push_back(score[i]); sum.push_back(0); } int k = e.first->second; if (score[i] > mx[k]) { mx[k] = score[i]; best[k] = row[i]; } }
    for (size_t i = 0; i < row.size(); i++) { int k = at[S.part[row[i]]]; sum[k] += exp(double(score[i]) - mx[k]); } row = best; score.resize(best.size()); for (size_t k = 0; k < best.size(); k++) score[k] = float(mx[k] + log(sum[k]));
}
int rk_search(void* h, const char* text, int64_t len, int depth, int keep, int k, uint32_t* out, float* score) {
    auto& H = *(Handle*)h; auto& R = H.rank; auto& c = H.ctx; if (!H.pool) { H.pool = make_unique<Pool>(R.nt); H.sc.resize(R.nt); } Par par{H.pool.get()}; c.q = Query(); R.parse(string_view(text, len), c.q); R.until_one(c, max(depth, k), par, H.sc); if (c.pool.empty()) return 0;
    bool two = bool(R.arr("two.w")), split = H.store.ids.n < H.store.N; int m = min<int>(two ? max(keep, k) : c.pool.size(), c.pool.size()); vector<float> s(m); vector<uint32_t> d(m);
    if (two) { R.until_two(c, m, par, H.sc); par.each(m, 8, [&](int t, int64_t a, int64_t b) { auto& x = H.sc[t].x; x.resize(N_ALL); for (int64_t j = a; j < b; j++) { R.full_row(c, j, x.data(), H.sc[t]); s[j] = float(R.two(x.data(), c.w2.data())); } }); }
    for (int j = 0; j < m; j++) { d[j] = c.pool[c.ord[j]].d; if (!two) s[j] = c.z[c.ord[j]]; } if (split) documents(H.store, d, s); vector<int> o(d.size()); for (size_t j = 0; j < o.size(); j++) o[j] = j; stable_sort(o.begin(), o.end(), [&](int a, int b) { return s[a] > s[b]; });
    int n = min<int>(k, o.size()); for (int j = 0; j < n; j++) { out[j] = d[o[j]]; if (score) score[j] = s[o[j]]; }
    if (split && n < k) { unordered_set<uint32_t> seen; for (uint32_t x : d) seen.insert(H.store.part[x]); for (size_t j = m; j < c.ord.size() && n < k; j++) { uint32_t x = c.pool[c.ord[j]].d; if (seen.insert(H.store.part[x]).second) { out[n] = x; if (score) score[n] = -1e9f; n++; } } }   // documents whose pieces were not ranked by stage two follow in the order of stage one
    return n;
}
void rk_batch(void* h, int64_t n, const int64_t* qo, const uint32_t* qt, const uint32_t* qs, int depth, int keep, uint32_t* top, float* z1, float* z2, uint16_t* X, int nt) {
    auto& R = ((Handle*)h)->rank; atomic<int64_t> nx{0}; bool two = bool(R.arr("two.w")); parallel(nt, [&](int) { vector<Scratch> sc(1); Ctx c; Par par; vector<float> x(N_ALL); for (int64_t i; (i = nx++) < n;) { c.q = Query(); c.q.t.assign(qt + qo[i], qt + qo[i + 1]); c.q.s.assign(qs + qo[i], qs + qo[i + 1]); R.until_one(c, depth, par, sc); int m = min<int>(keep, c.pool.size()); if (two || X) R.until_two(c, keep, par, sc);
        for (int j = 0; j < keep; j++) { size_t at = size_t(i) * keep + j; if (j >= m) { top[at] = ~0u; z1[at] = z2[at] = -1e9f; if (X) memset(X + at * N_ALL, 0, N_ALL * 2); continue; } top[at] = c.pool[c.ord[j]].d; z1[at] = z2[at] = c.z[c.ord[j]]; if (two || X) { R.full_row(c, j, x.data(), sc[0]); if (two) z2[at] = float(R.two(x.data(), c.w2.data())); if (X) to_half(x.data(), X + at * N_ALL, N_ALL); } } } });
}
}
