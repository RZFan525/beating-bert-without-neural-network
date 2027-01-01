// The searchable corpus: tokens in order, stem bags, postings, and per-surface classes used by the context tables.
#pragma once
#include "io.hpp"
#include "text.hpp"
#include <immintrin.h>
#include <mutex>
using namespace std;
constexpr int A_ = 3008, J_ = 176;                                    // surface classes; coarse classes for joint patterns
struct Store {
    Map tok, doff, s2t, poff, pdoc, ptf, dl, boff, bagt, bagf, pm; Strings surf, stem, ids; size_t N, V, S; double avg = 0;
    const uint32_t *T, *s2, *PD, *BT, *part; const uint64_t *O, *PO, *BO; const uint8_t *PF, *BF; const uint16_t* DL;
    vector<uint16_t> cls; vector<uint8_t> jc, ncl, content; vector<float> idf; Vocab sv, su;
    explicit Store(const string& d) : tok(d + "/tok.u32"), doff(d + "/doff.u64"), s2t(d + "/s2t.u32"), poff(d + "/poff.u64"), pdoc(d + "/pdoc.u32"), ptf(d + "/ptf.u8"), dl(d + "/dl.u16"), boff(d + "/boff.u64"), bagt(d + "/bagt.u32"), bagf(d + "/bagf.u8"), pm(d + "/part.u32"), surf(d + "/surf"), stem(d + "/stem"), ids(d + "/ids") {
        T = tok.as<uint32_t>(); s2 = s2t.as<uint32_t>(); PD = pdoc.as<uint32_t>(); BT = bagt.as<uint32_t>(); part = pm.as<uint32_t>(); O = doff.as<uint64_t>(); PO = poff.as<uint64_t>(); BO = boff.as<uint64_t>(); PF = ptf.as<uint8_t>(); BF = bagf.as<uint8_t>(); DL = dl.as<uint16_t>();
        N = dl.count<uint16_t>(); V = stem.n; S = surf.n; double s = 0; for (size_t i = 0; i < N; i++) s += DL[i]; avg = max(1., s / max<size_t>(1, N));
        sv.reserve(V); for (size_t i = 0; i < V; i++) if (stem[i].size()) sv.emplace(string(stem[i]), (uint32_t)i); su.reserve(S); for (size_t i = P_COUNT; i < S; i++) if (surf[i].size()) su.emplace(string(surf[i]), (uint32_t)i);
        idf.resize(V); content.resize(V); for (size_t i = 0; i < V; i++) { double df = double(PO[i + 1] - PO[i]); idf[i] = float(log((N + 1.) / (df + .5))); content[i] = df > 0 && df * 30 < N; }
        cls.resize(S); jc.resize(S); ncl.assign(S, 0); for (size_t i = 0; i < S; i++) { int c = i >= P_COUNT ? number_class(surf[i]) : 0; ncl[i] = c; cls[i] = c ? 3000 + c : i < 3000 ? i : 3000; jc[i] = c ? 168 + c : i < 168 ? i : 168; } }
    // 1 year, 2 decimal, 3 one or two digits, 4 longer number, 5 mixed with letters, 0 not a number
    static int number_class(string_view s) { bool dg = true, any = false; for (char x : s) { if (isdigit((unsigned char)x)) any = true; else if (x != '.') dg = false; } if (!any) return 0; if (!dg) return 5; return s.size() == 4 && (s[0] == '1' || (s[0] == '2' && s[1] == '0')) ? 1 : s.find('.') != string_view::npos ? 2 : s.size() <= 2 ? 3 : 4; }
    float sat(uint64_t e, uint32_t d) const { return BF[e] / (BF[e] + .6f * (.3f + .7f * DL[d] / float(avg))); }
    uint32_t df(uint32_t s) const { return uint32_t(PO[s + 1] - PO[s]); }
};
static inline bool stop_mark(uint32_t t) { return t == P_STOP || t == P_QUES || t == P_EXCL || t == P_TITLE; }
