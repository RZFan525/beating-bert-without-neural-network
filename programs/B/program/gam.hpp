// Additive scoring function: linear columns, piecewise-linear curves of one column, bilinear surfaces of two columns.
#pragma once
#include "io.hpp"
#include <immintrin.h>
struct Term { int f, g, c0, nf, ng; const float *kf, *kg; };        // columns f and g (g < 0: one column), first coefficient, knots
static inline void hat(const float* k, int n, float x, int& j, float& t) { if (!(x > k[0])) { j = 0; t = 0; return; } if (x >= k[n - 1]) { j = n - 2; t = 1; return; } j = int(std::upper_bound(k, k + n, x) - k) - 1; t = (x - k[j]) / (k[j + 1] - k[j]); }
// Sparse design row of x: at most four entries per term.
static inline int design(const Term* T, int nt, const float* x, int32_t* c, float* v) {
    int n = 0;
    for (int i = 0; i < nt; i++) {
        const Term& t = T[i]; if (t.nf == 1) { float y = x[t.f]; if (y != 0) { c[n] = t.c0; v[n++] = y; } continue; }
        int a, b; float u, s; hat(t.kf, t.nf, x[t.f], a, u);
        if (t.g < 0) { if (u < 1) { c[n] = t.c0 + a; v[n++] = 1 - u; } if (u > 0) { c[n] = t.c0 + a + 1; v[n++] = u; } }
        else { hat(t.kg, t.ng, x[t.g], b, s); int r = t.c0 + a * t.ng + b; c[n] = r; v[n++] = (1 - u) * (1 - s); c[n] = r + 1; v[n++] = (1 - u) * s; c[n] = r + t.ng; v[n++] = u * (1 - s); c[n] = r + t.ng + 1; v[n++] = u * s; }
    }
    return n;
}
// Terms are stored as rows (f, g, nf, ng) with their knots concatenated in the same order.
static inline std::vector<Term> make_terms(int n, const int32_t* t, const float* k) { std::vector<Term> o; int c = 0; for (int i = 0; i < n; i++) { const int32_t* r = t + 4 * i; Term x{r[0], r[1], c, r[2], r[3], k, nullptr}; k += r[2]; if (r[1] >= 0) { x.kg = k; k += r[3]; } c += r[2] * (r[1] >= 0 ? r[3] : 1); o.push_back(x); } return o; }
struct Gam {
    std::vector<float> k; std::vector<double> w; std::vector<Term> T;
    void set(int n, const int32_t* t, const float* kn, int64_t nk, const double* w_, int64_t p) { k.assign(kn, kn + nk); w.assign(w_, w_ + p); T = make_terms(n, t, k.data()); }
    double operator()(const float* x) const { return (*this)(x, w.data()); }
    double operator()(const float* x, const double* W) const {
        double s = 0;
        for (const Term& t : T) {
            const double* c = W + t.c0; if (t.nf == 1) { s += c[0] * x[t.f]; continue; } int a, b; float u, v; hat(t.kf, t.nf, x[t.f], a, u);
            if (t.g < 0) s += (1 - u) * c[a] + u * c[a + 1]; else { hat(t.kg, t.ng, x[t.g], b, v); const double *p = c + a * t.ng + b, *q = p + t.ng; s += (1 - u) * ((1 - v) * p[0] + v * p[1]) + u * ((1 - v) * q[0] + v * q[1]); }
        }
        return s;
    }
};
// Design matrices are kept in half precision.
static inline void to_half(const float* a, uint16_t* o, int64_t n) { int64_t i = 0; for (; i + 8 <= n; i += 8) _mm_storeu_si128((__m128i*)(o + i), _mm256_cvtps_ph(_mm256_loadu_ps(a + i), 0)); for (; i < n; i++) o[i] = _cvtss_sh(a[i], 0); }
static inline void from_half(const uint16_t* a, float* o, int64_t n) { int64_t i = 0; for (; i + 8 <= n; i += 8) _mm256_storeu_ps(o + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a + i)))); for (; i < n; i++) o[i] = _cvtsh_ss(a[i]); }
