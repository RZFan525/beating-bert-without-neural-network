#include "rank.hpp"

// ---------------------------------------------------------------- lexical columns
void Ranker::base_row(const Ctx& c, uint32_t d, float* F, Scratch& z) const {
    memset(F, 0, N_BASE * 4); const int n = c.n, L = max<int>(1, S.DL[d]); if ((int)z.pos.size() < CAP) z.pos.resize(CAP); for (int k = 0; k < n; k++) z.pos[k].clear(); auto& hit = z.pos1; hit.clear();
    int p = 0, nques = 0, ncur = 0, ncap = 0, ncolon = 0, nquote = 0, ehit = 0, nsent = 1, colpat = 0, parpat = 0, last = -1, lastpos = -9; float esum = 0, emax = 0, eall = 0, best = 0, cur = 0; uint64_t sm = 0, seen = 0; bool in = false;
    for (uint64_t x = S.O[d]; x < S.O[d + 1]; x++) {
        uint32_t raw = S.T[x], id = raw & ID;
        if (id < P_COUNT) {
            if (stop_mark(id)) { best = max(best, cur); cur = 0; sm = 0; nsent += in; in = false; }
            nques += id == P_QUES; ncur += id == P_CUR; ncolon += id == P_COLON; nquote += id == P_QUOTE;
            if (last >= 0 && lastpos == p - 1) { if (id == P_COLON || id == P_DASH) colpat = max(colpat, last == c.key ? 2 : 1); if (id == P_LPAR) parpat = 1; }
            continue;
        }
        in = true; uint32_t s = S.s2[id]; ncap += casebits(raw) != 0; int k = c.um.get(s);
        if (k >= 0) { z.pos[k].push_back(p); hit.push_back(p); hit.push_back(k); if (!(sm >> k & 1)) { cur += c.uw[k]; sm |= 1ull << k; } last = k; lastpos = p; }
        else if (int e = c.em.get(s); e >= 0) { float w = c.ew[e]; if (!(seen >> e & 1)) { seen |= 1ull << e; esum += w; emax = max(emax, w); ehit++; } eall += w; }
        p++;
    }
    best = max(best, cur); float s1 = 0, s2 = 0, s3 = 0, cov = 0, covf = 0, miss = 0, ln = .3f + .7f * L / (float)S.avg, ln2 = .6f + .4f * L / (float)S.avg; int nm = 0, ttf = 0;
    for (int k = 0; k < n; k++) { int t = z.pos[k].size(); if (!t) { miss = max(miss, c.uw[k]); continue; } s1 += c.uw[k] * (t / (t + .6f * ln)); s2 += c.uf[k] * t / (t + .9f * ln2); s3 += c.uw[k] * t / (t + 2.5f * ln); cov += c.uw[k]; covf += c.uf[k]; nm++; ttf += t; }
    float bi = 0, biw = 0, win = 0;                                    // adjacent query words: adjacent in order, or within eight words
    for (size_t q = 0; q + 1 < c.seq.size(); q++) {
        int x = c.seq[q], y = c.seq[q + 1]; if (x < 0 || y < 0) continue; float w = min(c.uw[x], c.uw[y]); biw += w; auto &X = z.pos[x], &Y = z.pos[y]; bool adj = false, near = false; size_t g = 0;
        for (int e : X) { while (g < Y.size() && Y[g] < e - 8) g++; for (size_t h = g; h < Y.size() && Y[h] <= e + 8; h++) { near = true; if (Y[h] == e + 1) { adj = true; break; } } if (adj) break; }
        bi += adj * w; win += near * w;
    }
    int span = 0; if (nm > 1) { int lp[CAP]; for (int k = 0; k < n; k++) lp[k] = -1; int have = 0; span = 1 << 20; for (size_t e = 0; e < hit.size(); e += 2) { int q = hit[e], k = hit[e + 1]; if (lp[k] < 0) have++; lp[k] = q; if (have == nm) { int lo = q; for (int j = 0; j < n; j++) if (lp[j] >= 0) lo = min(lo, lp[j]); span = min(span, q - lo + 1); } } }
    const vector<int>* K = n ? &z.pos[c.key] : nullptr; const vector<int>* K2_ = c.key2 >= 0 ? &z.pos[c.key2] : nullptr; int tk = K ? K->size() : 0, j = 0; float sl = sqrtf(L);
    F[j++] = s1; F[j++] = s2; F[j++] = s3; F[j++] = cov / c.tw; F[j++] = covf / c.tfw; F[j++] = miss / c.tw; F[j++] = float(nm) / max(1, n); F[j++] = bi; F[j++] = biw > 0 ? bi / biw : 0; F[j++] = biw > 0 ? win / biw : 0;
    F[j++] = nm > 1 ? float(nm) / span : 0; F[j++] = best / c.tw; F[j++] = K ? (tk ? logf(1.f + (*K)[0]) : 6.f) : 0; F[j++] = log1pf(tk); F[j++] = logf(L); F[j++] = log1pf(ttf); F[j++] = float(ttf) / L;
    F[j++] = esum; F[j++] = esum / sl; F[j++] = emax; F[j++] = ehit; F[j++] = eall / L; F[j++] = min(nques, 4); F[j++] = min(ncur, 4); F[j++] = min(ncolon, 4); F[j++] = nquote > 0; F[j++] = float(ncap) / L; F[j++] = nsent; F[j++] = colpat; F[j++] = parpat;
    F[j++] = K2_ ? (K2_->size() ? logf(1.f + (*K2_)[0]) : 6.f) : 0; F[j++] = K2_ ? log1pf(K2_->size()) : 0; F[j++] = nm > 1 ? logf(span) : 5; F[j++] = c.tw; F[j++] = n; F[j++] = tk > 0; F[j++] = best; F[j++] = tk ? tk / (tk + .6f * ln) * c.uw[c.key] : 0; F[j++] = cov;
}
// Behaviour of each query stem in the passage, spread over fixed hat functions and summed over the query. All columns enter the ranker linearly.
void Ranker::pool_row(const Ctx& c, uint32_t d, float* o, Scratch& z) const {
    memset(o, 0, N_POOL * 4); const int n = c.n; if (!n) return; if ((int)z.pos.size() < CAP) z.pos.resize(CAP); int fs[CAP], nse[CAP], ex[CAP], cap[CAP], ls[CAP]; z.form.assign(n, -1); for (int k = 0; k < n; k++) { z.pos[k].clear(); nse[k] = ex[k] = cap[k] = 0; fs[k] = ls[k] = -1; }
    auto& sm = z.sm; sm.assign(1, 0); int p = 0, sid = 0, bs = 0; float cur = 0, best = -1, L = max<int>(1, S.DL[d]);
    for (uint64_t x = S.O[d]; x < S.O[d + 1]; x++) {
        uint32_t raw = S.T[x], id = raw & ID; if (id < P_COUNT) { if (stop_mark(id)) { if (cur > best) { best = cur; bs = sid; } cur = 0; sid++; sm.push_back(0); } continue; }
        int k = c.um.get(S.s2[id]); if (k >= 0) { z.pos[k].push_back(p); if (fs[k] < 0) fs[k] = sid; if (ls[k] != sid) { nse[k]++; ls[k] = sid; cur += c.uw[k]; sm[sid] |= 1ull << k; } ex[k] |= id == c.us[k]; if (!ex[k]) z.form[k] = max(z.form[k], form_sim(c.us[k], id)); cap[k] |= casebits(raw) != 0; } p++;
    }
    if (cur > best) bs = sid; int ns = max(1, sid + (cur > 0)); float nn = n;
    for (int k = 0; k < n; k++) {
        float w = c.uw[k], share = w / c.tw; int tf = z.pos[k].size(); if (!tf) { tensor(o + B_D, KW, w, KRr, c.ur[k], 1); tensor(o + B_E + 36, KN, nn, KS, share, 1); continue; }
        tensor(o + B_A, KT, tf, KL, L, w * .25f); tensor(o + B_B, KP, z.pos[k][0], KW, w, 1); if (ex[k]) z.form[k] = 1; float* q = o + B_C; if (ex[k]) hat1(q, KW, w, 1); if (sm[bs] >> k & 1) hat1(q + 6, KW, w, 1); if (2 * nse[k] >= ns) hat1(q + 12, KW, w, 1); if (fs[k] == 0) hat1(q + 18, KW, w, 1); if (cap[k]) hat1(q + 24, KW, w, 1); if (tf > 1) hat1(q + 30, KW, w, 1);
        tensor(o + B_E, KN, nn, KS, share, 1); if (w > 2) { int rk = 0; float me = bidf[c.u[k]]; for (uint64_t e = S.BO[d]; e < S.BO[d + 1]; e++) rk += bidf[S.BT[e]] > me; tensor(o + B_H, KI, rk, K3, w, 1); }
    }
    auto dist = [&](int x, int y, int& b, bool& fwd) { int f = 1 << 20, r = 1 << 20; auto &X = z.pos[x], &Y = z.pos[y]; size_t g = 0; for (int e : X) { while (g < Y.size() && Y[g] < e) g++; if (g) r = min(r, e - Y[g - 1]); size_t h = g; if (h < Y.size() && Y[h] == e) h++; if (h < Y.size()) f = min(f, Y[h] - e); } b = min(f, r); fwd = f <= r; };
    for (size_t q = 0; q + 1 < c.seq.size(); q++) { int x = c.seq[q], y = c.seq[q + 1], b; bool f; if (x < 0 || y < 0 || x == y || z.pos[x].empty() || z.pos[y].empty()) continue; dist(x, y, b, f); tensor(o + B_F + (f ? 0 : 28), KD, b, KM, min(c.uw[x], c.uw[y]), 1); }
    for (size_t q = 0; q + 2 < c.seq.size(); q++) { int x = c.seq[q], y = c.seq[q + 2], b; bool f; if (x < 0 || y < 0 || x == y || z.pos[x].empty() || z.pos[y].empty()) continue; dist(x, y, b, f); hat1(o + B_I + (f ? 0 : 7), KD, max(1, b - 1), .2f * min(c.uw[x], c.uw[y])); }
}
void Ranker::topic_row(const Ctx& c, uint32_t d, float* f) const {
    float sh = 0, sp = 0, sn = 0, sc = 0, mx = 0, m2 = 0, strong = 0, sq = 0, hb = 0, r = 0; int k = 0;
    for (uint64_t a = S.BO[d]; a < S.BO[d + 1]; a++) { int j = ycol[S.BT[a]]; if (j < 0) continue; float y = S.sat(a, d), l = c.lh[j], v = y * l; if (c.isq[j]) { sq += v; continue; } sh += v; hb += l; if (v > 0) sp += v; else sn += v; sc += y * c.lc[j]; r += y * max(c.tp[j], 0.f); if (l > mx) { m2 = mx; mx = l; } else if (l > m2) m2 = l; if (c.tp[j] > .05f) strong += v; k++; }
    float kk = max(1, k); f[0] = sh; f[1] = sh / sqrtf(kk); f[2] = sp; f[3] = sn; f[4] = sc; f[5] = sc / kk; f[6] = mx; f[7] = m2; f[8] = strong; f[9] = sq; f[10] = hb / kk; f[11] = r / kk;
}

// ---------------------------------------------------------------- reverse regression: which words would a searcher type to find this passage?
constexpr int HEAD = 12;
void Ranker::rev_inputs(uint32_t d, vector<int>& c, vector<float>& v, vector<int>& pr) const {
    c.clear(); v.clear(); pr.clear(); int L = S.DL[d]; for (uint64_t e = S.BO[d]; e < S.BO[d + 1]; e++) { int j = xm[S.BT[e]]; if (j >= 0) { c.push_back(j); v.push_back(S.sat(e, d)); } }
    int p = 0, pc[P_COUNT] = {0}, nc[6] = {0}, cap = 0, ns = 0; uint32_t prev = ~0u; size_t h0 = c.size(); bool in = false;
    for (uint64_t x = S.O[d]; x < S.O[d + 1]; x++) {
        uint32_t raw = S.T[x], id = raw & ID; if (id < P_COUNT) { pc[id]++; prev = ~0u; if (stop_mark(id)) { ns += in; in = false; } continue; } in = true; uint32_t s = S.s2[id]; nc[S.ncl[id]]++; cap += casebits(raw) != 0;
        if (p < HEAD && hm[s] >= 0) { int j = oh + hm[s]; if (find(c.begin() + h0, c.end(), j) == c.end()) { c.push_back(j); v.push_back(1.f); } } if (prev != ~0u) { int j = pm.get(K2(prev, s)); if (j >= 0) pr.push_back(op + j); } prev = s; p++;
    }
    ns += in; sort(pr.begin(), pr.end()); pr.erase(unique(pr.begin(), pr.end()), pr.end()); for (int j : pr) { c.push_back(j); v.push_back(1.f); }
    auto put = [&](int j) { c.push_back(oc + j); v.push_back(1.f); }; for (int i = 1; i < 14; i++) { if (pc[i]) put(i - 1); if (pc[i] > 2) put(12 + i); } for (int i = 1; i < 6; i++) { if (nc[i]) put(25 + i); if (nc[i] > 2) put(30 + i); } put(36 + min(ns, 7)); put(44 + min(L / 20, 9)); put(54 + min(9, int(20.f * cap / max(1, p)))); c.push_back(nx - 1); v.push_back(1.f);
}
static inline double dot(const float* w, const vector<int>& c, const vector<float>& v) { double s = 0; for (size_t a = 0; a < c.size(); a++) s += v[a] * w[c[a]]; return s; }
// Leave-one-out for ridge regression: prediction minus (row . u) (I - H)^-1 residual, with H the block of the hat matrix owned by the query.
void Ranker::rev_prepare(Ctx& c, Scratch& z) const {
    auto& q = c.q; c.yy.clear(); c.yw.clear(); c.y1.clear(); c.y2.clear(); int n = q.t.size(); for (int j = 0; j < n; j++) if (q.t[j] != ~0u && c.keep[j] && ym[q.t[j]] >= 0 && find(c.yy.begin(), c.yy.end(), ym[q.t[j]]) == c.yy.end()) { c.yy.push_back(ym[q.t[j]]); c.yw.push_back(c.w[j]); c.y1.push_back(q.t[j]); c.y2.push_back(~0u); }
    c.n1 = c.yy.size(); c.ykey = 0; for (int k = 1; k < c.n1; k++) if (c.yw[k] > c.yw[c.ykey]) c.ykey = k; for (int j = 0; j + 1 < n; j++) if (q.t[j] != ~0u && q.t[j + 1] != ~0u && c.keep[j] && c.keep[j + 1]) { int k = t2.get(K2(q.t[j], q.t[j + 1])); if (k < 0 || find(c.yy.begin() + c.n1, c.yy.end(), ny1 + k) != c.yy.end()) continue; c.yy.push_back(ny1 + k); c.yw.push_back(min(c.w[j], c.w[j + 1])); c.y1.push_back(q.t[j]); c.y2.push_back(q.t[j + 1]); }
    int m = q.self >= 0 ? q.np : 0; c.lc_.resize(m); c.lv_.resize(m); c.lt.clear(); c.ltr.clear(); if (!m) return; const float* P = arr("rev.inv").as<float>(); c.lu.assign(size_t(m) * nx, 0); vector<double> M(m * m); c.li.assign(m * m, 0);
    for (int p = 0; p < m; p++) { rev_inputs(q.pos[p], c.lc_[p], c.lv_[p], z.pr); float* g = c.lu.data() + size_t(p) * nx; for (size_t a = 0; a < c.lc_[p].size(); a++) { const float* r = P + size_t(c.lc_[p][a]) * nx; float x = c.lv_[p][a]; for (int e = 0; e < nx; e++) g[e] += x * r[e]; } }
    for (int p = 0; p < m; p++) for (int k = 0; k < m; k++) { M[p * m + k] = (p == k) - dot(c.lu.data() + size_t(p) * nx, c.lc_[k], c.lv_[k]); c.li[p * m + k] = p == k; }
    for (int a = 0; a < m; a++) { int b = a; for (int e = a + 1; e < m; e++) if (fabs(M[e * m + a]) > fabs(M[b * m + a])) b = e; if (b != a) for (int e = 0; e < m; e++) { swap(M[a * m + e], M[b * m + e]); swap(c.li[a * m + e], c.li[b * m + e]); } double g = 1 / M[a * m + a]; for (int e = 0; e < m; e++) { M[a * m + e] *= g; c.li[a * m + e] *= g; } for (int f = 0; f < m; f++) if (f != a) { double x = M[f * m + a]; for (int e = 0; e < m; e++) { M[f * m + e] -= x * M[a * m + e]; c.li[f * m + e] -= x * c.li[a * m + e]; } } }
    c.lr.assign(c.yy.size() * m, 0); for (size_t k = 0; k < c.yy.size(); k++) rev_loo_target(c, c.yy[k], true, &c.lr[k * m]);
}
void Ranker::rev_loo_target(Ctx& c, int y, bool typed, double* o) const { int m = c.q.np; const float* W = arr("rev.w").as<float>() + size_t(y) * nx; vector<double> r(m); for (int p = 0; p < m; p++) r[p] = typed - dot(W, c.lc_[p], c.lv_[p]); for (int p = 0; p < m; p++) { o[p] = 0; for (int k = 0; k < m; k++) o[p] += c.li[p * m + k] * r[k]; } }
void Ranker::rev_row(const Ctx& c, uint32_t d, float* o, Scratch& z) const {
    memset(o, 0, 156 * 4); int n = c.yy.size(), n1 = c.n1, m = c.lc_.size(); z.lrev.assign(n1, 0); if (!n) return; rev_inputs(d, z.rc, z.rv, z.pr); z.cr.assign(m, 0); for (int p = 0; p < m; p++) z.cr[p] = dot(c.lu.data() + size_t(p) * nx, z.rc, z.rv); const float *W = arr("rev.w").as<float>(), *prior = arr("rev.prior").as<float>(); float mn = 9;
    for (int k = 0; k < n; k++) {
        double s = dot(W + size_t(c.yy[k]) * nx, z.rc, z.rv); for (int p = 0; p < m; p++) s -= z.cr[p] * c.lr[k * m + p]; float e = k < n1 ? 1e-3f : 3e-4f, l = logf((max((float)s, 0.f) + e) / (prior[c.yy[k]] + e)); bool in = has(d, c.y1[k]) && (k < n1 || has(d, c.y2[k]));
        if (k < n1) { z.lrev[k] = l; o[in ? 0 : 1] += l; o[2] += l; if (!in) mn = min(mn, l); if (k == c.ykey) { o[4] = l; o[5] = max(0., s); } o[6] += max(0., s) * c.yw[k]; tensor(o + 12 + (in ? 0 : 48), KLg, l, KW, c.yw[k], 1); } else { o[in ? 8 : 9] += l; o[10] = k == n1 ? l : min(o[10], l); tensor(o + 12 + 96, KLg, l, KW, c.yw[k], 1); }
    }
    o[3] = mn; o[7] = o[2] / max(1, n1); o[11] = (o[8] + o[9]) / max(1, n - n1);
}

// ---------------------------------------------------------------- per-stem evidence combined before summation
// "Expected": how much the rest of the passage makes a stem likely, from a regression of every stem on all others over the unlabelled corpus.
// 16 + 96 columns for that, 10 + 36 for the agreement of word forms, and four joint surfaces for query stems the passage lacks.
static const Knots<7> KJr{{-1, 0, 1, 2, 3.5f, 5, 6.5f}}, KJa{{-.3f, .1f, .7f, 1.5f, 2.6f, 4, 5.5f}}, KJs{{.5f, 8, 30, 100, 400, 1600, 6000}}, KJw{{.7f, 1.5f, 2.5f, 3.5f, 4.5f, 6, 8}}, KJd{{0, .5f, .6f, .75f, 1.5f, 1.7f, 1.9f}}; static const Knots<5> KFo{{0, .15f, .3f, .45f, .7f}};
void Ranker::term_prepare(Ctx& c) const { auto cn = arr("need.n"); c.ya.assign(c.n, -1); c.seen.assign(c.n, 0); for (int k = 0; k < c.n; k++) { int y = ym.empty() ? -1 : ym[c.u[k]]; if (y >= 0) { int j = find(c.yy.begin(), c.yy.begin() + c.n1, y) - c.yy.begin(); if (j < c.n1) c.ya[k] = j; } c.seen[k] = int64_t(c.u[k]) < cn.r ? cn.as<float>()[c.u[k]] - (c.q.self >= 0) : 0; } }
void Ranker::term_row(const Ctx& c, uint32_t d, float* o, Scratch& z) const {
    memset(o, 0, N_TERM * 4); const int n = c.n; if (!n) return; auto AW = arr("auto.w").as<uint16_t>(); auto ac = arr("auto.c").as<float>(), mu = arr("auto.mu").as<float>(); auto &J = z.bj; auto& X = z.bx; J.clear(); X.clear(); if (AW) for (uint64_t i = S.BO[d]; i < S.BO[d + 1]; i++) { int j = ycol[S.BT[i]]; if (j >= 0) { J.push_back(j); X.push_back(S.sat(i, d)); } }
    float mn = 9, mp = 9, worst = 1; int np = 0, nm = 0; float *f = o + 112, *t = o + 158;
    for (int k = 0; k < n; k++) {
        float g = c.uw[k], la = 0, b = 0, y = 0; int j = AW ? ycol[c.u[k]] : -1; bool in = has(d, c.u[k]);
        if (j >= 0) {
            const uint16_t* w = AW + size_t(j) * ny; float s = ac[j]; for (size_t i = 0; i < J.size(); i++) { float v = _cvtsh_ss(w[J[i]]) * X[i]; s += v; b = max(b, v); } y = max(s, 0.f); la = logf((y + 1e-3f) / (mu[j] + 1e-3f));
            o[in ? 0 : 1] += la; o[in ? 2 : 3] += g * la; o[in ? 4 : 5] += g * y; if (in) { mp = min(mp, la); np++; } else { mn = min(mn, la); nm++; o[8] += g * b; o[9] = max(o[9], g * b); } if (k == c.key) { o[6] = la; o[7] = y; o[10] = b; } tensor(o + 16 + (in ? 0 : 48), KLg, la, KW, g, 1);
        }
        if (!z.pos[k].empty()) { float v = z.form[k]; if (v < 0) { f[5] += g; f[9]++; hat1(f + 40, KW, g, 1); if (k == c.key) f[8] = 1; v = .35f; } else if (v < 1) tensor(f + 10, KFo, v, KW, g, 1); f[0] += g * (1 - v); f[1] += g * v; if (g > 1) worst = min(worst, v); if (k == c.key) f[2] = 1 - v; if (k == c.key2) f[3] = 1 - v; f[6] = max(f[6], g * (1 - v)); }
        if (in) continue; float r = c.ya[k] >= 0 ? z.lrev[c.ya[k]] : -9, a = j >= 0 ? la : -9, rel = 0; for (auto& x : c.rl[k]) if (has(d, x.s)) rel = max(rel, x.dice + (x.lift >= 2 ? 1.f : 0.f));
        tensor(t, KJr, r, KJa, a, 1); tensor(t + 49, KJr, r, KJs, c.seen[k], 1); tensor(t + 98, KJw, g, KJr, r, 1); tensor(t + 147, KJr, r, KJd, rel, 1);
    }
    o[11] = np ? mp : 5; o[12] = nm ? mn : 5; o[13] = (o[2] + o[3]) / c.tw; o[14] = np ? o[0] / np : 0; o[15] = nm ? o[1] / nm : 0; f[4] = 1 - worst; f[7] = f[1] / c.tw;
}

// ---------------------------------------------------------------- context tables: log-odds of events in relevant passages against hard negatives, and ranker residuals
// Residual tables for this query: the row sums of its inputs. Training uses the tables that exclude the query's fold, or three given tables.
// events: every word event, by question frame; typed: word-class events, by frame and query classes; numeric: quantile bins of ranking columns, by the same inputs.
void Ranker::residuals(Ctx& c, const Par& par, const float* const* fixed) const {
    int f = c.q.self >= 0 ? int(uint64_t(c.q.self) * 2654435761ull % (1ull << 32) / 7919 % KR) : KR; if (cl.K) class_inputs(c, c.xy); static const char* const name[3] = {"frame.res", "typed.res", "num.res"}; vector<float>* out[3] = {&c.fr, &c.ft, &c.fm};
    for (int t = 0; t < 3; t++) { out[t]->clear(); auto A = arr(name[t]); size_t nx = t ? nxy : nxf, D = t == 0 ? DALL : t == 1 ? cl.D : nnum * 8; if (!D || (t && !cl.K)) continue; const float* W = fixed ? fixed[t] : A ? A.as<float>() + (size_t(A.r) == nx ? 0 : f * nx * D) : nullptr; if (W) sum_rows(t ? c.xy : c.xf, W, D, *out[t], par); }
}
// Question-dependent curves of single columns. Values pass through half precision because the cut points were taken from stored rows.
void Ranker::numeric_bins(const float* x, uint8_t* o) const { auto col = arr("num.col").as<int32_t>(); auto cut = arr("num.cut").as<float>(); for (int j = 0; j < nnum; j++) { float v = _cvtsh_ss(_cvtss_sh(x[col[j]], 0)); int b = 0; while (b < 7 && v >= cut[j * 7 + b]) b++; o[j] = b; } }
void Ranker::numeric_columns(const Ctx& c, const uint8_t* b, float* o) const { const float* W = c.fm.data(); for (int j = 0; j < nnum; j++) o[j] = W[j * 8 + b[j]]; }
void Ranker::frames(Ctx& c, const Par& par, Scratch& z) const {
    frame_inputs(c.q, c.xf); auto P = arr("frame.pos"), N = arr("frame.neg"); if (P) { sum_rows(c.xf, P.as<float>(), O_END, c.fa, par); sum_rows(c.xf, N.as<float>(), O_END, c.fn, par); }
    residuals(c, par); if (!P) return;
    c.hf = c.q.self >= 0 ? leverage(c.xf, arr("frame.inv")) : 0;
    if (c.hf > 0) { z.mark.resize(DALL, 0); auto sub = [&](vector<float>& v, const uint32_t* D, int n) { int m = 0; for (int i = 0; i < n; i++) m += D[i] != ~0u; for (int i = 0; i < n; i++) if (D[i] != ~0u) { z.stamp++; z.v.set(S, c.qw, D[i]); anchored_events(S, c.qw, z.v, [&](int, int id) { if (z.mark[id] == z.stamp) return; z.mark[id] = z.stamp; v[id] -= c.hf / m; }); } for (auto& x : v) x /= 1 - c.hf; }; sub(c.fa, c.q.pos, c.q.np); sub(c.fn, c.q.neg, c.q.nn); }
    par.each(O_END, 8192, [&](int, int64_t a, int64_t b) { for (int64_t j = a; j < b; j++) c.fa[j] = logf((max(c.fa[j], 0.f) + 2e-3f) / (max(c.fn[j], 0.f) + 2e-3f)); });
}
// Frame inputs plus the word classes of the two heaviest query words and of all query words.
void Ranker::class_inputs(const Ctx& c, vector<int>& x) const { frame_inputs(c.q, x); int b = nxf, M = cl.K + 1; if (c.n) { x.push_back(b + cl.of(c.us[c.key])); if (c.key2 >= 0) x.push_back(b + M + cl.of(c.us[c.key2])); } vector<int> y; for (int j = 0; j < min<int>(c.q.s.size(), 24); j++) y.push_back(b + 2 * M + cl.of(c.q.s[j])); sort(y.begin(), y.end()); y.erase(unique(y.begin(), y.end()), y.end()); x.insert(x.end(), y.begin(), y.end()); }
void Ranker::event_row(const Ctx& c, uint32_t d, float* a, float* r, Scratch& z) const {
    z.mark.resize(DALL, 0); z.v.set(S, c.qw, d); if (a) memset(a, 0, 2 * NA_ * 4); if (r) { memset(r, 0, NRES * 4); z.stamp++; const float* R = c.fr.data(); local_events(S, c.qw, z.v, [&](int f, int id) { if (z.mark[id] == z.stamp) return; z.mark[id] = z.stamp; r[f] += R[id]; }); }
    z.stamp++; const float *A = c.fa.data(), *R = r ? c.fr.data() + F_END : nullptr; anchored_events(S, c.qw, z.v, [&](int f, int id) { if (z.mark[id] == z.stamp) return; z.mark[id] = z.stamp; if (a) { a[f] += A[id]; a[NA_ + f] = max(a[NA_ + f], A[id]); } if (R) r[NL_ + f] += R[id]; });
    if (r && !c.ft.empty()) { z.ymark.resize(cl.D, 0); z.stamp++; const float* T = c.ft.data(); typed_events(S, cl, c.qw, z.v, [&](int f, int id) { if (z.ymark[id] == z.stamp) return; z.ymark[id] = z.stamp; r[NALL + f] += T[id]; }); }
}

// ---------------------------------------------------------------- askedness: which content stem of a passage do searchers type?
static inline uint32_t bigram(uint32_t a, uint32_t b) { uint64_t h = a * 0x9E3779B97F4A7C15ull ^ (b + 0x7F4A7C15ull) * 0xBF58476D1CE4E5B9ull; h ^= h >> 31; h *= 0x94D049BB133111EBull; return uint32_t(h >> 42); }
int Ranker::ask_rows(uint32_t d, int fold, vector<AskRow>& o) const {
    o.clear(); if (arr("ask.stem").r == 1) fold = 0; const float *ST = askst.data() + fold * S.V, *NL = arr("ask.next").as<float>() + fold * ACLS, *PL = arr("ask.prev").as<float>() + fold * ACLS, *BL = arr("ask.pair").as<float>() + size_t(fold) * HB, b0 = *arr("ask.base").as<float>(); static thread_local Slots at; uint64_t a = S.O[d], z = S.O[d + 1]; at.reset(int(z - a)); int p = 0, sid = 0, ns = 0; bool in = false;
    for (uint64_t x = a; x < z; x++) {
        uint32_t id = S.T[x] & ID; if (id < P_COUNT) { if (stop_mark(id)) { sid++; ns += in; in = false; } continue; } in = true; uint32_t s = S.s2[id];
        if (S.content[s]) {
            uint32_t n = x + 1 < z ? S.T[x + 1] & ID : 0, q = x > a ? S.T[x - 1] & ID : 0, nx_ = n >= P_COUNT ? S.s2[n] : ~0u, pv = q >= P_COUNT ? S.s2[q] : ~0u; int k = at.get(s);
            if (k < 0) { if (o.size() >= 32000) { p++; continue; } k = o.size(); at.add(s, k); AskRow r; memset(r.x, 0, sizeof r.x); r.x[1] = p; r.x[8] = r.x[9] = -20; r.x[10] = r.x[11] = b0; r.s = s; r.ls = -1; o.push_back(r); }
            float* r = o[k].x; r[0]++; if (o[k].ls != sid) { r[2]++; o[k].ls = sid; } r[7] += casebits(S.T[x]) != 0; r[8] = max(r[8], NL[S.cls[n]]); r[9] = max(r[9], PL[S.cls[q]]); if (nx_ != ~0u) r[10] = max(r[10], BL[bigram(s, nx_)]); if (pv != ~0u) r[11] = max(r[11], BL[bigram(pv, s)]); if (sid == 0) r[12] = 1;
        }
        p++;
    }
    ns = max(ns + in, 1); int L = max(p, 1), n = o.size(); static thread_local vector<float> id; id.clear(); for (auto& r : o) id.push_back(S.idf[r.s]); sort(id.begin(), id.end());
    for (auto& e : o) { float* r = e.x; r[7] /= r[0]; r[13] = r[1] / L; r[2] /= ns; r[0] = logf(r[0]); r[1] = log1pf(r[1]); r[3] = ST[e.s]; r[4] = S.idf[e.s]; r[5] = log1pf(id.end() - upper_bound(id.begin(), id.end(), r[4])); r[6] = logf(L); r[14] = logf(ns); r[15] = logf(n); }
    return n;
}
static inline void context_columns(float* x, double p, float prior) { float q = max(0., p); x[16] = logf((q + 1e-3f) / (prior + 1e-3f)); x[17] = logf(q + 1e-4f); }
void Ranker::ask_context(Ctx& c, uint32_t d, vector<AskRow>& o, Scratch& z) const {
    rev_inputs(d, z.rc, z.rv, z.pr); int m = c.lc_.size(); z.cr.assign(m, 0); for (int p = 0; p < m; p++) z.cr[p] = dot(c.lu.data() + size_t(p) * nx, z.rc, z.rv); const float *W = arr("rev.w").as<float>(), *prior = arr("rev.prior").as<float>();
    for (auto& r : o) { int y = ym[r.s]; if (y < 0) { r.x[16] = -9; r.x[17] = -12; continue; } double s = dot(W + size_t(y) * nx, z.rc, z.rv); if (m) { auto it = c.lt.emplace(y, (int)c.ltr.size()); if (it.second) { c.ltr.resize(c.ltr.size() + m); rev_loo_target(c, y, find(c.yy.begin(), c.yy.begin() + c.n1, y) != c.yy.begin() + c.n1, &c.ltr[it.first->second]); } for (int p = 0; p < m; p++) s -= z.cr[p] * c.ltr[it.first->second + p]; } context_columns(r.x, s, prior[y]); }
}
void Ranker::ask_doc(uint32_t d, Scratch& z) const {
    int n = ask_rows(d, KF, z.ask); z.es.resize(n); z.eta.resize(n); if (!n) return; rev_inputs(d, z.rc, z.rv, z.pr); const float *W = arr("rev.w").as<float>(), *prior = arr("rev.prior").as<float>();
    for (int i = 0; i < n; i++) { auto& r = z.ask[i]; int y = ym[r.s]; if (y < 0) { r.x[16] = -9; r.x[17] = -12; } else context_columns(r.x, dot(W + size_t(y) * nx, z.rc, z.rv), prior[y]); z.es[i] = r.s; z.eta[i] = float(ask(r.x)); }
}
void Ranker::ask_prepare(Ctx& c) const { c.au.clear(); c.aw.clear(); c.akey = -1; for (int k = 0; k < c.n; k++) if (S.content[c.u[k]]) { c.au.push_back(c.u[k]); c.aw.push_back(c.uw[k]); if (c.akey < 0 || c.uw[k] > c.aw[c.akey]) c.akey = c.au.size() - 1; } }
void Ranker::ask_row(const Ctx& c, const uint32_t* st, const float* eta, int n, float* o) const {
    memset(o, 0, 50 * 4); int nc = c.au.size(); if (!n) { o[3] = 5; o[4] = nc ? logf(.002f) : 0; o[7] = 3; return; } float mx = -1e9; for (int e = 0; e < n; e++) mx = max(mx, eta[e]); double t = 0; for (int e = 0; e < n; e++) t += exp(eta[e] - mx); float lz = mx + (float)log(t), sum = 0, kp = 0, unc = 0, best = -1e9, ll = 0, ent = 0; int cov = 0, above = 0;
    for (int e = 0; e < n; e++) { float l = eta[e] - lz, p = expf(l); ent -= p * l; int k = find(c.au.begin(), c.au.end(), st[e]) - c.au.begin(); if (k == nc) { unc = max(unc, p); continue; } cov++; sum += p; if (k == c.akey) kp = p; best = max(best, eta[e]); ll += logf(p + .002f); tensor(o + 8, KA, l, KW, c.aw[k], 1); }
    ll += (nc - cov) * logf(.002f); for (int e = 0; e < n; e++) above += eta[e] > best; o[0] = sum; o[1] = kp; o[2] = unc; o[3] = log1pf(above); o[4] = nc ? ll / nc : 0; o[5] = ll; o[6] = ent; o[7] = logf(n + 1.f);
}

// ---------------------------------------------------------------- case memory: passages that resemble the answers of similar labelled queries
void Ranker::memory_prepare(Ctx& c) const {
    auto ro = arr("mem.ro").as<int64_t>(), bo = arr("mem.bo").as<int64_t>(); auto bt = arr("mem.bt").as<uint32_t>(); size_t nq = mqn.size(); c.ma.resize(nq, 0); c.slot.resize(S.V, -1); for (uint32_t s : c.mt) c.slot[s] = -1; c.mt.clear(); vector<uint32_t> u(c.q.t); sort(u.begin(), u.end()); u.erase(unique(u.begin(), u.end()), u.end()); double s = 0; for (auto t : u) if (t != ~0u) s += midf[t] * midf[t]; float qn = float(1 / sqrt(max(s, 1e-9)));
    vector<uint32_t> tch; for (auto t : u) if (t != ~0u) for (auto& p : inv[t]) { if (c.ma[p.first] == 0) tch.push_back(p.first); c.ma[p.first] += p.second; } vector<pair<float, uint32_t>> top; top.reserve(tch.size()); for (auto q : tch) { if (int64_t(q) != c.q.self) top.push_back({c.ma[q] * qn, q}); c.ma[q] = 0; }
    int m = min<int>(48, top.size()); partial_sort(top.begin(), top.begin() + m, top.end(), [](auto& x, auto& y) { return x.first != y.first ? x.first > y.first : x.second < y.second; }); c.ans.clear(); for (int k = 0; k < m; k++) for (int64_t r = ro[top[k].second]; r < ro[top[k].second + 1]; r++) c.ans.push_back({top[k].first, (uint32_t)r}); c.mtop = m ? top[0].first : 0; c.np = 0; c.mtw = 0;
    for (size_t k = 0; k < c.ans.size(); k++) { uint32_t d = c.ans[k].second; double n2 = 0; for (int64_t e = bo[d]; e < bo[d + 1]; e++) n2 += midf[bt[e]] * midf[bt[e]]; float g = float(1 / sqrt(max(n2, 1e-9))); for (int64_t e = bo[d]; e < bo[d + 1]; e++) { int& x = c.slot[bt[e]]; if (x < 0) { x = c.np++; c.mt.push_back(bt[e]); if ((int)c.pl.size() < c.np) c.pl.emplace_back(); c.pl[x].clear(); } c.pl[x].push_back({(int)k, midf[bt[e]] * midf[bt[e]] * g}); } float h = max(0.f, c.ans[k].first - .2f); c.mtw += h * h; }
}
void Ranker::memory_row(const Ctx& c, uint32_t d, float* o, Scratch& z) const {
    memset(o, 0, 40); int A = c.ans.size(); if (!A) return; z.acc.assign(A, 0); double n2 = 0; for (uint64_t e = S.BO[d]; e < S.BO[d + 1]; e++) { float w = midf[S.BT[e]]; n2 += w * w; int x = c.slot[S.BT[e]]; if (x >= 0) for (auto& p : c.pl[x]) z.acc[p.first] += p.second; } float dn = float(1 / sqrt(max(n2, 1e-9))), mx = 0, sum = 0, ex = 0, best = 0, s4 = 0, nb = 0; int cnt = 0;
    for (int k = 0; k < A; k++) { float q = c.ans[k].first, x = z.acc[k] * dn, g = max(0.f, q - .2f); if (x > .9995f) { ex = max(ex, q); x = 1; cnt++; } mx = max(mx, q * x); if (x > best) { best = x; nb = q; } sum += g * g * x; s4 += g * g * x * x * x; }
    o[0] = ex; o[1] = mx; o[2] = sum; o[3] = c.mtw > 0 ? float(sum / c.mtw) : 0; o[4] = s4; o[5] = best; o[6] = nb; o[7] = c.mtop; o[8] = cnt; o[9] = c.mtw;
}

// ---------------------------------------------------------------- mutual evidence inside the candidate list, always excluding the passage being judged
void Ranker::mutual(Ctx& c, const vector<uint32_t>& dd, const vector<float>& sc, vector<float>& out, const Par& par, vector<Scratch>& zz) const {
    constexpr int M = 200, SU = 100, FB = 14; int n = dd.size(); out.assign(size_t(n) * FB, 0); if (!n) return; vector<double> p(n); double Z = 0; for (int j = 0; j < n; j++) { p[j] = exp(double(sc[j]) - sc[0]); Z += p[j]; } for (auto& x : p) x /= Z; int MM = min(n, M), SS = min(n, SU);
    static thread_local vector<int32_t> loc; loc.resize(S.V, -1); vector<uint32_t> ids; vector<float> m, bg, w; vector<uint8_t> isq; struct E { int j; float y; }; vector<E> D; vector<int64_t> o{0}; vector<float> nrm(n); D.reserve(size_t(n) * 40);
    for (int j = 0; j < n; j++) { uint32_t x = dd[j]; float nn = 0; for (uint64_t e = S.BO[x]; e < S.BO[x + 1]; e++) { int& k = loc[S.BT[e]]; if (k < 0) { k = ids.size(); ids.push_back(S.BT[e]); m.push_back(0); bg.push_back(0); w.push_back(lidf[S.BT[e]]); isq.push_back(c.um.get(S.BT[e]) >= 0); } float y = S.sat(e, x); D.push_back({k, y}); if (j < MM) { m[k] += p[j] * y; bg[k] += y / MM; } float v = y * w[k]; nn += v * v; } nrm[j] = sqrtf(max(nn, 1e-9f)); o.push_back(D.size()); }
    for (uint32_t s : ids) loc[s] = -1; vector<vector<pair<int, float>>> iv(ids.size()); for (int j = 0; j < SS; j++) for (int64_t e = o[j]; e < o[j + 1]; e++) iv[D[e].j].push_back({j, D[e].y * w[D[e].j] / nrm[j]}); float cn = 0; for (size_t k = 0; k < m.size(); k++) cn += m[k] * m[k] * w[k] * w[k]; cn = sqrtf(max(cn, 1e-9f)); double ps = 0; for (int j = 0; j < SS; j++) ps += p[j];
    par.each(n, 16, [&](int t, int64_t a, int64_t b) { auto& acc = zz[t].acc; for (int j = a; j < b; j++) {
        float *f = out.data() + size_t(j) * FB, pj = j < MM ? p[j] : 0, g1 = 0, g2 = 0, pos = 0, dt = 0, mx = 0, m2 = 0, den = max(1e-6f, 1 - pj); int k = 0; acc.assign(SS, 0);
        for (int64_t e = o[j]; e < o[j + 1]; e++) { int q = D[e].j; float y = D[e].y, v = y * w[q] / nrm[j]; for (auto& r : iv[q]) acc[r.first] += v * r.second; float mm = max((m[q] - pj * y) / den, 0.f), bb = max(j < MM ? (bg[q] * MM - y) / max(1, MM - 1) : bg[q], 0.f); dt += y * w[q] * mm * w[q]; float l = logf((mm + .02f) / (bb + .02f)); if (isq[q]) { g2 += y * l; continue; } k++; g1 += y * l; if (l > 0) pos += y * l; float x = y * mm * w[q]; if (x > mx) { m2 = mx; mx = x; } else if (x > m2) m2 = x; }
        double su = 0, sq = 0, be = 0; float ms = 0, dp = 0; int dup = 0, up = 0, cl = 0; for (int z = 0; z < SS; z++) if (z != j) { float x = acc[z]; su += p[z] * x; sq += p[z] * x * x; be = max(be, p[z] * x); ms = max(ms, x); cl += x > .5f; if (x > .85f) { dup++; up += z < j; dp += p[z]; } }
        float d2 = max(1e-6, ps - pj); f[0] = g1; f[1] = g1 / sqrtf(max(1, k)); f[2] = pos; f[3] = g2; f[4] = dt / (nrm[j] * cn); f[5] = su / d2; f[6] = sq / d2; f[7] = be; f[8] = ms; f[9] = min(dup, 6); f[10] = min(up, 4); f[11] = dp; f[12] = mx + m2; f[13] = log1pf(cl);
    } });
    double en = 0, co = 0; for (int j = 0; j < n; j++) { if (p[j] > 0) en -= p[j] * log(p[j]); if (j < SS) co += p[j] * out[size_t(j) * FB + 5]; } c.density[0] = float(en); c.density[1] = float(co);   // is the list crowded with passages on one subject?
}

// ---------------------------------------------------------------- spelling relatives of query words the passage lacks
void Ranker::variant_row(const Ctx& c, uint32_t d, float* o) const {
    memset(o, 0, N_VAR * 4); float cov = 0, miss = 0, any = 0, tied = 0, share = 0, top = 0, lf = 0, key = 0; for (int k = 0; k < c.n; k++) { float w = c.uw[k]; if (has(d, c.u[k])) { cov += w; if (k == c.key) key = 1; continue; } float a = 0, b = 0; for (auto& r : c.rl[k]) if (has(d, r.s)) { a = max(a, r.dice); if (r.lift >= 2) { b = max(b, r.dice); lf = max(lf, log1pf(r.lift)); } } any += w * a; tied += w * b; share += b > 0 ? w : 0; top = max(top, w * b); if (k == c.key) key = b; if (b == 0) miss = max(miss, w); }
    o[0] = tied; o[1] = any; o[2] = key; o[3] = share / c.tw; o[4] = top; o[5] = lf; o[6] = (cov + tied) / c.tw; o[7] = miss / c.tw;
}
// ---------------------------------------------------------------- pipeline
void Ranker::one_row(const Ctx& c, int i, float* x, Scratch& z) const {
    uint32_t d = c.pool[i].d; const float* b = &c.base[size_t(i) * N_BASE]; memcpy(x, b, N_BASE * 4); static const int rel[4] = {0, 1, 17, 37}; for (int j = 0; j < 4; j++) x[40 + j] = b[rel[j]] / max(c.mx[j], 1e-3f); x[44] = c.pool[i].s; x[45] = c.pool[i].s / max(c.mx[4], 1e-3f); x[46] = logf(1.f + (c.rk.empty() ? i : c.rk[i]));
    topic_row(c, d, x + C_TOPIC); pool_row(c, d, x + C_POOL, z); rev_row(c, d, x + C_REV, z); term_row(c, d, x + C_TERM, z); memcpy(x + C_FMT, c.format, sizeof c.format);
}
void Ranker::stage_one(Ctx& c, const Par& par, vector<Scratch>& sc) const {
    int n = c.pool.size(); c.base.resize(size_t(n) * N_BASE); c.z.resize(n); par.each(n, 64, [&](int t, int64_t a, int64_t b) { for (int64_t i = a; i < b; i++) base_row(c, c.pool[i].d, &c.base[i * N_BASE], sc[t]); });
    static const int rel[4] = {0, 1, 17, 37}; for (float& x : c.mx) x = -1e30f; for (int i = 0; i < n; i++) { for (int j = 0; j < 4; j++) c.mx[j] = max(c.mx[j], c.base[size_t(i) * N_BASE + rel[j]]); c.mx[4] = max(c.mx[4], c.pool[i].s); }
    par.each(n, 32, [&](int t, int64_t a, int64_t b) { auto& x = sc[t].x; x.resize(N_ALL); for (int64_t i = a; i < b; i++) { one_row(c, i, x.data(), sc[t]); c.z[i] = float(one(x.data(), c.w1.data())); } });
    c.ord.resize(n); for (int i = 0; i < n; i++) c.ord[i] = i; sort(c.ord.begin(), c.ord.end(), [&](int a, int b) { return c.z[a] != c.z[b] ? c.z[a] > c.z[b] : a < b; });
}
// Stage-two row: stage-one columns, context tables, askedness, case memory, mutual evidence, stage-one standing, residual tables.
void Ranker::full_row(Ctx& c, int j, float* x, Scratch& z) const {
    int i = c.ord[j]; uint32_t d = c.pool[i].d; one_row(c, i, x, z); event_row(c, d, x + C_CTX, c.fr.empty() ? nullptr : x + C_RES, z); if (c.fr.empty()) memset(x + C_RES, 0, NRES * 4);
    if (auto e16 = arr("ask.eta"); e16 && c.q.self < 0) { auto E = e16.as<uint16_t>(); z.es.clear(); z.eta.clear(); for (uint64_t e = S.BO[d]; e < S.BO[d + 1]; e++) { float v = _cvtsh_ss(E[e]); if (v > -90) { z.es.push_back(S.BT[e]); z.eta.push_back(v); } } }
    else if (c.q.self < 0) ask_doc(d, z);
    else { int n = ask_rows(d, int(uint64_t(c.q.self) * 2654435761ull % (1ull << 32) / 104729 % KF), z.ask); if (n) ask_context(c, d, z.ask, z); z.es.resize(n); z.eta.resize(n); for (int k = 0; k < n; k++) { z.es[k] = z.ask[k].s; z.eta[k] = float(ask(z.ask[k].x)); } }
    ask_row(c, z.es.data(), z.eta.data(), z.es.size(), x + C_ASK); memory_row(c, d, x + C_MEM, z); variant_row(c, d, x + C_VAR); memcpy(x + C_MUT, &c.mut[size_t(j) * 14], 14 * 4); x[C_ONE] = c.tz[j]; x[C_ONE + 1] = c.tz[j] - c.tz[0]; x[C_ONE + 2] = logf(1.f + j); memcpy(x + C_DEN, c.density, sizeof c.density); memset(x + C_NUM, 0, N_NUM * 4); if (!c.fm.empty()) { uint8_t b[N_NUM]; numeric_bins(x, b); numeric_columns(c, b, x + C_NUM); } totals(x);
}
void Ranker::until_one(Ctx& c, int depth, const Par& par, vector<Scratch>& sc) const { weights(c); format(c); topics(c, par, true); c.rk.clear(); first(c, depth, par); rev_prepare(c, sc[0]); term_prepare(c); stage_one(c, par, sc); }
void Ranker::until_two(Ctx& c, int keep, const Par& par, vector<Scratch>& sc) const { int k = min<int>(keep, c.pool.size()); c.td.resize(k); c.tz.resize(k); for (int j = 0; j < k; j++) { c.td[j] = c.pool[c.ord[j]].d; c.tz[j] = c.z[c.ord[j]]; } mutual(c, c.td, c.tz, c.mut, par, sc); frames(c, par, sc[0]); ask_prepare(c); memory_prepare(c); }
Query Ranker::fit_query(int64_t i) const { Query q; q.id = i; if (auto t = arr("q.thin")) q.thin = t.as<float>()[i]; auto qo = arr("q.o").as<int64_t>(), ro = arr("q.ro").as<int64_t>(); auto qt = arr("q.t").as<uint32_t>(), qs = arr("q.s").as<uint32_t>(); q.t.assign(qt + qo[i], qt + qo[i + 1]); q.s.assign(qs + qo[i], qs + qo[i + 1]); q.pos = arr("q.rel").as<uint32_t>() + ro[i]; q.np = ro[i + 1] - ro[i];
    if (int64_t m = *arr("q.main").as<int64_t>(); i >= m) { q.skip = arr("q.skip").as<uint32_t>()[i - m]; return q; }   // held out of all tables: treated like a query from outside
    q.self = i; if (auto n = arr("q.neg")) { q.neg = n.as<uint32_t>() + i * n.c; q.nn = n.c; } return q; }
