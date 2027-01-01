// Statistics of the unlabelled corpus used by `fit`: stem co-occurrence moments, agreement of word forms, contexts of surfaces.
#include "rank.hpp"
static inline Store& S_(void* h) { return ((Handle*)h)->store; }
static float lift1(float m, double e) { return max(0.f, logf((m + 1) / float(e + 1))); }
extern "C" {
void st_counts(void* h, int64_t* o, int nt) { auto& S = S_(h); vector<vector<int64_t>> c(nt); parallel(nt, [&](int t) { c[t].assign(S.S, 0); for (uint64_t x = S.O[S.N] * t / nt; x < S.O[S.N] * (t + 1) / nt; x++) c[t][S.T[x] & ID]++; }); for (auto& v : c) for (size_t i = 0; i < S.S; i++) o[i] += v[i]; }
// mean[a] = average saturated frequency of column a; M[a][b] = sum over passages of the products (skipped when M is null). Columns are the stems y.
void st_moments(void* h, int ny, const int64_t* y, double* mean, float* M, int nt) {
    auto& S = S_(h); vector<int32_t> col(S.V, -1); for (int i = 0; i < ny; i++) col[y[i]] = i; atomic<int> k{0};
    parallel(nt, [&](int) { vector<double> acc(M ? ny : 0); for (int a; (a = k++) < ny;) { fill(acc.begin(), acc.end(), 0.); uint32_t s = y[a]; double m = 0; uint64_t z = S.PO[s + 1]; for (uint64_t e = S.PO[s]; e < z; e++) { uint32_t d = S.PD[e]; double f = S.PF[e], x = f / (f + .6 * (.3 + .7 * S.DL[d] / S.avg)); m += x; if (!M) continue; if (e + 8 < z) { __builtin_prefetch(S.BT + S.BO[S.PD[e + 8]]); __builtin_prefetch(S.BF + S.BO[S.PD[e + 8]]); } for (uint64_t i = S.BO[d]; i < S.BO[d + 1]; i++) { int j = col[S.BT[i]]; if (j >= 0) acc[j] += x * S.sat(i, d); } } mean[a] = m / S.N; if (M) for (int j = 0; j < ny; j++) M[size_t(a) * ny + j] = float(acc[j]); } });
}
// Cosine of the passage-level co-occurrence profiles (positive log lift) of every two surfaces of one stem. Call with key = null to compute and size, again to copy.
int64_t st_forms(void* h, int ny, const int64_t* y, const double* mean, int least, int cap, uint64_t* key, float* sim, float* na, float* nb, int nt) {
    struct P { uint64_t k; float s, a, b; }; static vector<P> out; auto& S = S_(h);
    if (key) { for (size_t i = 0; i < out.size(); i++) { key[i] = out[i].k; sim[i] = out[i].s; na[i] = out[i].a; nb[i] = out[i].b; } int64_t n = out.size(); vector<P>().swap(out); return n; }
    vector<int32_t> col(S.V, -1); for (int i = 0; i < ny; i++) col[y[i]] = i; vector<vector<uint32_t>> fam(S.V); for (size_t s = P_COUNT; s < min<size_t>(S.S, 400000); s++) { uint32_t t = S.s2[s]; if (t < S.V && fam[t].size() < 24) fam[t].push_back(s); }
    vector<uint32_t> L; for (size_t t = 0; t < S.V; t++) if (fam[t].size() > 1 && S.df(t) >= uint32_t(least)) L.push_back(t); atomic<size_t> k{0}; vector<vector<P>> part(nt);
    parallel(nt, [&](int th) { vector<vector<float>> acc; vector<int> cnt, fs; for (size_t i; (i = k++) < L.size();) { uint32_t t = L[i]; auto& F = fam[t]; int m = F.size(); acc.resize(max<size_t>(acc.size(), m)); for (int a = 0; a < m; a++) acc[a].assign(ny, 0); cnt.assign(m, 0); size_t st = max<size_t>(1, S.df(t) / cap);
        for (uint64_t e = S.PO[t]; e < S.PO[t + 1]; e += st) { uint32_t d = S.PD[e]; fs.clear(); for (uint64_t x = S.O[d]; x < S.O[d + 1]; x++) { uint32_t id = S.T[x] & ID; if (id < P_COUNT || S.s2[id] != t) continue; int a = find(F.begin(), F.end(), id) - F.begin(); if (a < m && find(fs.begin(), fs.end(), a) == fs.end()) fs.push_back(a); } for (int a : fs) cnt[a]++; for (uint64_t b = S.BO[d]; b < S.BO[d + 1]; b++) { int j = col[S.BT[b]]; if (j < 0 || S.BT[b] == t) continue; float v = S.sat(b, d); for (int a : fs) acc[a][j] += v; } }
        vector<double> nn(m, 0); for (int a = 0; a < m; a++) if (cnt[a] >= 15) for (int j = 0; j < ny; j++) { float v = lift1(acc[a][j], mean[j] * cnt[a]); acc[a][j] = v; nn[a] += v * v; }
        for (int a = 0; a < m; a++) for (int b = a + 1; b < m; b++) { if (cnt[a] < 15 || cnt[b] < 15) continue; double s = 0; for (int j = 0; j < ny; j++) s += acc[a][j] * acc[b][j]; bool w = F[a] < F[b]; part[th].push_back({K2(min(F[a], F[b]), max(F[a], F[b])), float(s / sqrt(max(nn[a] * nn[b], 1e-9))), float(cnt[w ? a : b] * st), float(cnt[w ? b : a] * st)}); } } });
    out.clear(); for (auto& p : part) out.insert(out.end(), p.begin(), p.end()); sort(out.begin(), out.end(), [](auto& a, auto& b) { return a.k < b.k; }); return out.size();
}
// The same cosine between a stem and its spelling relatives, from the co-occurrence moments.
int64_t st_relatives(void* h, int ny, const int64_t* y, const double* mean, const float* M, uint64_t* key, float* c, int nt) {
    static vector<pair<uint64_t, float>> out; auto& R = ((Handle*)h)->rank; auto& S = R.S; if (key) { for (size_t i = 0; i < out.size(); i++) { key[i] = out[i].first; c[i] = out[i].second; } int64_t n = out.size(); vector<pair<uint64_t, float>>().swap(out); return n; }
    vector<int32_t> col(S.V, -1); for (int i = 0; i < ny; i++) col[y[i]] = i; atomic<int> k{0}; vector<vector<pair<uint64_t, float>>> part(nt);
    parallel(nt, [&](int th) { vector<Relative> r; vector<float> a(ny); for (int i; (i = k++) < ny;) { uint32_t t = y[i]; R.var.get(t, r); bool any = false; for (auto& x : r) any |= x.s > t && col[x.s] >= 0; if (!any) continue; double na = 0; const float* m = M + size_t(i) * ny; for (int j = 0; j < ny; j++) { a[j] = j == i ? 0 : lift1(m[j], S.N * mean[i] * mean[j]); na += a[j] * a[j]; }
        for (auto& x : r) { int b = x.s > t ? col[x.s] : -1; if (b < 0) continue; const float* q = M + size_t(b) * ny; double nb = 0, s = 0; for (int j = 0; j < ny; j++) { float v = j == b ? 0 : lift1(q[j], S.N * mean[b] * mean[j]); nb += v * v; s += v * a[j]; } part[th].push_back({K2(t, x.s), float(s / sqrt(max(na * nb, 1e-9)))}); } } });
    out.clear(); for (auto& p : part) out.insert(out.end(), p.begin(), p.end()); sort(out.begin(), out.end()); return out.size();
}
// Counts of the two words on either side of the W most frequent surfaces, over 1,022 context symbols per position.
constexpr int NCX = 1022;
int st_context_dim() { return 4 * NCX; }
void st_contexts(void* h, int W, float* C, int nt) {
    auto& S = S_(h); vector<uint16_t> cx(S.S); for (size_t i = 0; i < S.S; i++) cx[i] = S.ncl[i] ? 1016 + S.ncl[i] - 1 : i < 1016 ? i : 1021;
    parallel(nt, [&](int t) { for (size_t d = 0; d < S.N; d++) { int64_t a = S.O[d], z = S.O[d + 1]; for (int64_t x = a; x < z; x++) { uint32_t w = S.T[x] & ID; if (w >= uint32_t(W) || int(w % nt) != t || w < P_COUNT) continue; float* c = C + size_t(w) * 4 * NCX; c[x - 2 >= a ? cx[S.T[x - 2] & ID] : 0]++; c[NCX + (x - 1 >= a ? cx[S.T[x - 1] & ID] : 0)]++; c[2 * NCX + (x + 1 < z ? cx[S.T[x + 1] & ID] : 0)]++; c[3 * NCX + (x + 2 < z ? cx[S.T[x + 2] & ID] : 0)]++; } } });
}
// Spelling relatives of every common stem, to be stored with an index: offsets (V + 1), then records. Call with o = null to size.
int64_t st_variants(void* h, int64_t* o, void* r) { auto& v = ((Handle*)h)->rank.var; if (o) { copy(v.o.begin(), v.o.end(), o); memcpy(r, v.r.data(), v.r.size() * sizeof(Relative)); } return v.r.size(); }
}
