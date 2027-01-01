// Spelling relatives: stems that share most letter trigrams and tend to occur in the same passages (employ / employe, medicin / medic).
#pragma once
#include "index.hpp"
struct Flat {                                                          // hash of 64-bit keys to their position
    vector<uint64_t> k; vector<int> v; uint64_t m = 0;
    static uint64_t h(uint64_t x) { x *= 0x9E3779B97F4A7C15ull; return x ^ x >> 32; }
    void build(const uint64_t* a, int64_t n) { size_t c = 16; while (c < size_t(n) * 3) c *= 2; k.assign(c, ~0ull); v.assign(c, -1); m = c - 1; for (int64_t i = 0; i < n; i++) { uint64_t x = h(a[i]) & m; while (k[x] != ~0ull) x = (x + 1) & m; k[x] = a[i]; v[x] = i; } }
    int get(uint64_t x) const { uint64_t i = h(x) & m; while (k[i] != ~0ull) { if (k[i] == x) return v[i]; i = (i + 1) & m; } return -1; }
};
// Misspellings: the most common word within one keystroke (two from eight letters on) of a word that the corpus lacks or hardly has.
struct Speller {
    struct Word { uint32_t letters, id; }; const Store* S = nullptr; vector<Word> by[32];
    static bool plain(string_view w) { for (char c : w) if (c < 'a' || c > 'z') return false; return w.size() >= 4 && w.size() < 32; }
    static uint32_t letters(string_view w) { uint32_t m = 0; for (char c : w) m |= 1u << (c - 'a'); return m; }
    void index(const Store& s) { S = &s; for (size_t i = P_COUNT; i < s.S; i++) if (auto w = s.surf[i]; plain(w) && s.s2[i] != ~0u && s.df(s.s2[i]) >= 2) by[w.size()].push_back({letters(w), uint32_t(i)}); }
    // insertions, deletions, substitutions and swaps of neighbours; anything above `most` returns most + 1
    static int distance(string_view a, string_view b, int most) {
        int n = a.size(), m = b.size(), p[33], q[33], c[33]; for (int j = 0; j <= m; j++) q[j] = j;
        for (int i = 1; i <= n; i++) { int low = c[0] = i; for (int j = 1; j <= m; j++) { int v = min({q[j] + 1, c[j - 1] + 1, q[j - 1] + (a[i - 1] != b[j - 1])}); if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) v = min(v, p[j - 2] + 1); c[j] = v; low = min(low, v); } if (low > most) return most + 1; copy(q, q + m + 1, p); copy(c, c + m + 1, q); }
        return min(q[m], most + 1);
    }
    // Surface id of the correction, or -1. `least`: passages that the correction must occur in.
    int find(string_view w, uint32_t least) const {
        if (!plain(w) || w.size() < 5) return -1; int most = w.size() >= 8 ? 2 : 1, best = -1, bd = most + 1; uint32_t bf = 0, l = letters(w);
        for (int n = max<int>(4, w.size() - most); n <= min<int>(31, w.size() + most); n++) for (auto& x : by[n]) { if (__builtin_popcount(x.letters ^ l) > 2 * most) continue; uint32_t f = S->df(S->s2[x.id]); if (f < least) continue; int d = distance(w, S->surf[x.id], bd > most ? most : bd); if (!d || d > most) continue; if (d < bd || (d == bd && (f > bf || (f == bf && int(x.id) < best)))) { bd = d; bf = f; best = x.id; } }
        return best;
    }
};
struct Relative { uint32_t s; float dice, lift, cos; };            // cos < 0: not known
struct Variants {
    static constexpr int KEEP = 8; const Store* S = nullptr; vector<vector<uint32_t>> grams; vector<uint8_t> len; vector<int64_t> o; vector<Relative> r; uint32_t floor_ = 0; Flat known; vector<float> kc;
    static int letter(char c) { return c >= 'a' && c <= 'z' ? c - 'a' : c == '^' ? 26 : c == '$' ? 27 : -1; }
    // distinct padded trigrams; empty when the word has anything but letters
    static void codes(string_view w, vector<int>& c) { c.clear(); string p = "^" + string(w) + "$"; for (char x : w) if (x < 'a' || x > 'z') return; for (size_t i = 0; i + 3 <= p.size(); i++) c.push_back(letter(p[i]) * 784 + letter(p[i + 1]) * 28 + letter(p[i + 2])); sort(c.begin(), c.end()); c.erase(unique(c.begin(), c.end()), c.end()); }
    float lift(uint32_t a, uint32_t b) const { if (S->df(a) > S->df(b)) swap(a, b); const uint32_t *p = S->PD + S->PO[a], *e = S->PD + S->PO[a + 1], *q = S->PD + S->PO[b], *z = S->PD + S->PO[b + 1]; double c = 0, n = e - p; size_t step = max<size_t>(1, size_t(n) / 20000); if (!n || q == z) return 0; double seen = 0; for (; p < e; p += step) { size_t g = 1; while (q + g < z && q[g] < *p) g *= 2; q = lower_bound(q, min(z, q + g + 1), *p); seen++; if (q == z) break; c += *q == *p; } return float(c * step * S->N / (n * double(S->df(b)))); }
    void find(uint32_t t, vector<Relative>& out, vector<uint8_t>& cnt, vector<uint32_t>& tch) const {
        out.clear(); auto w = S->stem[t]; if (w.size() < 4 || w.size() > 30) return; static thread_local vector<int> c; codes(w, c); if (c.empty()) return; cnt.resize(S->V, 0); tch.clear(); for (int g : c) for (uint32_t v : grams[g]) { if (!cnt[v]) tch.push_back(v); cnt[v]++; }
        for (uint32_t v : tch) { float d = 2.f * cnt[v] / (c.size() + len[v]); cnt[v] = 0; if (v != t && d >= .5f) out.push_back({v, d, 0, -1}); } size_t k = min<size_t>(KEEP, out.size()); partial_sort(out.begin(), out.begin() + k, out.end(), [](auto& a, auto& b) { return a.dice != b.dice ? a.dice > b.dice : a.s < b.s; }); out.resize(k); for (auto& x : out) { x.lift = lift(t, x.s); int i = known.k.empty() ? -1 : known.get(uint64_t(min(t, x.s)) << 32 | max(t, x.s)); if (i >= 0) x.cos = kc[i]; }
    }
    void index(const Store& s) {
        S = &s; grams.assign(28 * 784, {}); len.assign(s.V, 0); vector<int> c; uint32_t least = max<uint32_t>(1, s.N / 3000000); for (size_t v = 0; v < s.V; v++) { auto w = s.stem[v]; if (s.df(v) < least || w.size() < 3 || w.size() > 30) continue; codes(w, c); if (c.empty()) continue; len[v] = c.size(); for (int g : c) grams[g].push_back(v); }
        floor_ = max<uint32_t>(1, s.N / 200000);
    }
    void annotate() { for (size_t t = 0; t < S->V; t++) for (int64_t i = o[t]; i < o[t + 1]; i++) { int j = known.get(uint64_t(min<uint32_t>(t, r[i].s)) << 32 | max<uint32_t>(t, r[i].s)); r[i].cos = j < 0 ? -1 : kc[j]; } }
    void build(const Store& s, int nt) {
        index(s); vector<vector<Relative>> a(s.V); atomic<size_t> k{0}; parallel(nt, [&](int) { vector<uint8_t> cnt; vector<uint32_t> tch; for (size_t t; (t = k++) < s.V;) if (s.df(t) >= floor_) find(t, a[t], cnt, tch); }); o.assign(s.V + 1, 0); r.clear(); for (size_t t = 0; t < s.V; t++) { o[t] = r.size(); r.insert(r.end(), a[t].begin(), a[t].end()); } o[s.V] = r.size();
    }
    void load(const Store& s, const int64_t* a, const Relative* b) { index(s); o.assign(a, a + s.V + 1); r.assign(b, b + o[s.V]); }
    // Precomputed for common stems, looked up on the spot for rare ones.
    void get(uint32_t t, vector<Relative>& out) const { if (S->df(t) >= floor_) { out.assign(r.begin() + o[t], r.begin() + o[t + 1]); return; } static thread_local vector<uint8_t> cnt; static thread_local vector<uint32_t> tch; find(t, out, cnt, tch); }
};
