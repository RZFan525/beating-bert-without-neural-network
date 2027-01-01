// corpus.jsonl -> token store, stem bags and a stem-level inverted index. New ids are ordered by frequency, then spelling, so the thread count never matters.
// `core` (may be empty) is a saved vocabulary whose ids stay fixed, so tables learned on one corpus index directly into another.
// Its map says which stem every saved surface belongs to: surfaces that share a Porter stem but not a meaning are kept apart.
// `split` > 0: a text of more words is indexed as overlapping pieces, two halves of about forty words each, cut at sentence ends; every piece repeats the title.
// The rankers know passages, so long documents are shown to them passage by passage. part.u32 gives the document of every row.
#include "index.hpp"
#include <chrono>
static vector<size_t> halves(const vector<uint32_t>& t, size_t a, int words) {
    int k = max(3, (words + 20) / 40), c = 0, last = 0; double size = double(words) / k; vector<size_t> cut{a};
    for (size_t x = a; x + 1 < t.size() && (int)cut.size() < k; x++) { uint32_t id = t[x] & ID; c += id >= P_COUNT; if ((stop_mark(id) && c >= size * cut.size() - size / 4) || c - last >= 2 * size) { cut.push_back(x + 1); last = c; } }
    cut.push_back(t.size()); return cut;
}
extern "C" int store_build(const char* corpus, const char* core, const char* out_, int split, int nt) {
    auto T0 = chrono::steady_clock::now(); auto lap = [&](const char* s) { fprintf(stderr, "[store] %-10s %.1fs\n", s, chrono::duration<double>(chrono::steady_clock::now() - T0).count()); };
    string out(out_); out += "/"; Map m(corpus, false); int np = nt * 8;
    vector<size_t> cut(np + 1, m.n); cut[0] = 0;
    for (int i = 1; i < np; i++) { size_t x = max(cut[i - 1], m.n / np * i); while (x < m.n && m.p[x] != '\n') x++; cut[i] = min(m.n, x + 1); }
    struct Part { vector<uint32_t> tok, len; string ids; vector<uint32_t> idlen, pieces; }; vector<Part> part(np);
    struct Loc { Vocab v; vector<const string*> names; vector<uint64_t> cf; vector<uint32_t> map; }; vector<Loc> loc(nt); vector<int> owner(np); atomic<int> next{0};
    parallel(nt, [&](int t) {
        Loc& L = loc[t]; Row r;
        for (int j; (j = next++) < np;) {
            owner[j] = t; Part& q = part[j]; q.tok.reserve((cut[j + 1] - cut[j]) / 5);
            for (size_t a = cut[j]; a < cut[j + 1];) {
                const char* e = (const char*)memchr(m.p + a, '\n', cut[j + 1] - a); size_t z = e ? e - m.p : cut[j + 1];
                if (z > a + 1) {
                    parse_row(m.p + a, m.p + z, r); q.ids += r.id; q.idlen.push_back(r.id.size()); size_t before = q.tok.size();
                    auto add = [&](const Tok& w) {
                        uint32_t f = w.glue ? GLUE : 0; if (w.punct) { q.tok.push_back(w.punct | f); return; }
                        auto it = L.v.find(w.s); if (it == L.v.end()) { it = L.v.emplace(w.s, (uint32_t)L.v.size()).first; L.names.push_back(&it->first); L.cf.push_back(0); }
                        L.cf[it->second]++; q.tok.push_back((it->second + P_COUNT) | w.cas << 28 | f);
                    };
                    if (!r.title.empty()) { scan(r.title, add); q.tok.push_back(P_TITLE); }
                    size_t body = q.tok.size(); scan(r.text, add); int words = 0; for (size_t x = body; x < q.tok.size(); x++) words += (q.tok[x] & ID) >= P_COUNT;
                    if (!split || words <= split) { q.len.push_back(q.tok.size() - before); q.pieces.push_back(1); }
                    else {
                        vector<uint32_t> t(q.tok.begin() + before, q.tok.end()); q.tok.resize(before); auto c = halves(t, body - before, words); size_t n = max<size_t>(c.size() - 2, 1); q.pieces.push_back(n);
                        for (size_t i = 0; i < n; i++) { size_t e = min(i + 2, c.size() - 1), z = q.tok.size(); q.tok.insert(q.tok.end(), t.begin(), t.begin() + (body - before)); q.tok.insert(q.tok.end(), t.begin() + c[i], t.begin() + c[e]); q.len.push_back(q.tok.size() - z); }
                    }
                }
                a = z + 1;
            }
        }
    }); lap("parse");
    // Merge vocabularies in parallel shards by hash.
    vector<vector<pair<string, uint64_t>>> sh(nt);
    parallel(nt, [&](int t) { unordered_map<string_view, uint64_t> c; hash<string_view> H; for (auto& L : loc) for (size_t i = 0; i < L.names.size(); i++) if (H(*L.names[i]) % nt == (size_t)t) c[*L.names[i]] += L.cf[i]; for (auto& x : c) sh[t].push_back({string(x.first), x.second}); });
    vector<pair<string, uint64_t>> all; for (auto& s : sh) { all.insert(all.end(), make_move_iterator(s.begin()), make_move_iterator(s.end())); }
    Strings cs, ct; Map cmap; string cp(core); if (!cp.empty()) { cs = Strings(cp + "/core_surf"); ct = Strings(cp + "/core_stem"); cmap = Map(cp + "/core_map.u32"); } const uint32_t* core_map = cmap.as<uint32_t>();
    size_t C0 = max<size_t>(P_COUNT, cs.n), V0 = ct.n; unordered_map<string_view, uint32_t> cm, tm; for (size_t i = P_COUNT; i < cs.n; i++) if (cs[i].size()) cm.emplace(cs[i], i); for (size_t i = 0; i < ct.n; i++) if (ct[i].size()) tm.emplace(ct[i], i);
    vector<uint64_t> cf(C0, 0); { vector<pair<string, uint64_t>> rest; for (auto& x : all) { auto it = cm.find(x.first); if (it != cm.end()) cf[it->second] = x.second; else rest.push_back(move(x)); } all.swap(rest); }
    sort(all.begin(), all.end(), [](auto& a, auto& b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
    size_t S = C0 + all.size(); Vocab gv; gv.reserve(S); vector<string> names(S); cf.resize(S); for (size_t i = P_COUNT; i < cs.n; i++) if (cs[i].size()) { names[i] = string(cs[i]); gv.emplace(names[i], i); } for (size_t i = 0; i < all.size(); i++) { names[i + C0] = all[i].first; cf[i + C0] = all[i].second; gv.emplace(all[i].first, i + C0); }
    parallel(nt, [&](int t) { Loc& L = loc[t]; L.map.resize(L.names.size() + P_COUNT); for (uint32_t i = 0; i < P_COUNT; i++) L.map[i] = i; for (size_t i = 0; i < L.names.size(); i++) L.map[i + P_COUNT] = gv.find(*L.names[i])->second; });
    vector<string> st(S); parallel(nt, [&](int t) { for (size_t i = P_COUNT + t; i < S; i += nt) if (names[i].size()) st[i] = stem_of(names[i]); });
    vector<uint64_t> base(np + 1, 0), dbase(np + 1, 0); for (int j = 0; j < np; j++) { base[j + 1] = base[j] + part[j].tok.size(); dbase[j + 1] = dbase[j] + part[j].len.size(); }
    size_t T = base[np], N = dbase[np]; vector<uint32_t> tok(T); vector<uint64_t> doff(N + 1); doff[N] = T; next = 0;
    parallel(nt, [&](int) { for (int j; (j = next++) < np;) { auto& mp = loc[owner[j]].map; auto& q = part[j]; for (size_t i = 0; i < q.tok.size(); i++) tok[base[j] + i] = (q.tok[i] & ~ID) | mp[q.tok[i] & ID]; uint64_t c = base[j]; for (size_t i = 0; i < q.len.size(); i++) { doff[dbase[j] + i] = c; c += q.len[i]; } vector<uint32_t>().swap(q.tok); } }); lap("surface");
    // Stem ids: saved ones first, then by collection frequency.
    unordered_map<string, uint64_t> sc; sc.reserve(S); for (size_t i = C0; i < S; i++) if (st[i].size() && !tm.count(st[i])) sc[st[i]] += cf[i];
    vector<pair<string, uint64_t>> sv(sc.begin(), sc.end()); sort(sv.begin(), sv.end(), [](auto& a, auto& b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
    size_t V = V0 + sv.size(); unordered_map<string, uint32_t> sid; sid.reserve(V); vector<string> snames(V); for (size_t i = 0; i < V0; i++) if (ct[i].size()) { snames[i] = string(ct[i]); sid[snames[i]] = i; } for (size_t i = 0; i < sv.size(); i++) { sid[sv[i].first] = V0 + i; snames[V0 + i] = sv[i].first; }
    vector<uint32_t> s2t(S, ~0u); for (size_t i = P_COUNT; i < S; i++) if (st[i].size()) s2t[i] = i < cs.n ? core_map[i] : sid[st[i]];
    // Per-document (stem, tf) bags, then a parallel counting inversion that keeps document order.
    vector<vector<uint32_t>> bt(np); vector<vector<uint8_t>> bf(np); vector<vector<uint32_t>> dfp(nt, vector<uint32_t>(V, 0)); vector<uint16_t> dl(N); vector<int> gstart(nt + 1); for (int t = 0; t <= nt; t++) gstart[t] = np * t / nt;
    parallel(nt, [&](int t) { vector<uint32_t> d; for (int j = gstart[t]; j < gstart[t + 1]; j++) for (size_t i = dbase[j]; i < dbase[j + 1]; i++) {
        d.clear(); for (uint64_t a = doff[i]; a < doff[i + 1]; a++) { uint32_t s = s2t[tok[a] & ID]; if (s != ~0u) d.push_back(s); }
        dl[i] = min<size_t>(65535, d.size()); sort(d.begin(), d.end());
        for (size_t a = 0; a < d.size();) { size_t b = a; while (b < d.size() && d[b] == d[a]) b++; bt[j].push_back(d[a] | (a == 0 ? 1u << 31 : 0)); bf[j].push_back(min<size_t>(255, b - a)); dfp[t][d[a]]++; a = b; }
        if (d.empty()) { bt[j].push_back(~0u); bf[j].push_back(0); } } });
    vector<uint32_t> bagt; vector<uint8_t> bagf; vector<uint64_t> off(V + 1, 0); vector<vector<uint64_t>> at(nt, vector<uint64_t>(V)); for (size_t w = 0; w < V; w++) { uint64_t c = off[w]; for (int t = 0; t < nt; t++) { at[t][w] = c; c += dfp[t][w]; } off[w + 1] = c; }
    vector<uint32_t> pd(off[V]); vector<uint8_t> pf(off[V]);
    parallel(nt, [&](int t) { for (int j = gstart[t]; j < gstart[t + 1]; j++) { int64_t d = int64_t(dbase[j]) - 1; for (size_t i = 0; i < bt[j].size(); i++) { uint32_t w = bt[j][i]; if (w >> 31) d++; if (w == ~0u) continue; w &= ~(1u << 31); uint64_t& a = at[t][w]; pd[a] = d; pf[a] = bf[j][i]; a++; } } }); lap("invert");
    // Forward bags: stems ascending within a document.
    vector<uint64_t> boff(N + 1, 0); { vector<uint64_t> bb(np + 1, 0); for (int j = 0; j < np; j++) { uint64_t c = 0; for (uint32_t w : bt[j]) c += w != ~0u; bb[j + 1] = bb[j] + c; } bagt.resize(bb[np]); bagf.resize(bb[np]);
        parallel(nt, [&](int t) { for (int j = gstart[t]; j < gstart[t + 1]; j++) { int64_t d = int64_t(dbase[j]) - 1; uint64_t a = bb[j]; for (size_t i = 0; i < bt[j].size(); i++) { uint32_t w = bt[j][i]; if (w >> 31) boff[++d] = a; if (w == ~0u) continue; bagt[a] = w & ~(1u << 31); bagf[a++] = bf[j][i]; } } }); boff[N] = bb[np]; }
    vector<uint64_t> idoff{0}; string ids; vector<uint32_t> of; of.reserve(N); for (auto& q : part) { ids += q.ids; for (size_t i = 0; i < q.idlen.size(); i++) { of.insert(of.end(), q.pieces[i], uint32_t(idoff.size() - 1)); idoff.push_back(idoff.back() + q.idlen[i]); } }
    vector<function<void()>> w = {[&] { dump(out + "tok.u32", tok.data(), T); }, [&] { dump(out + "doff.u64", doff.data(), N + 1); }, [&] { dump_strings(out + "surf", names); }, [&] { dump_strings(out + "stem", snames); }, [&] { dump(out + "s2t.u32", s2t.data(), S); },
        [&] { dump(out + "poff.u64", off.data(), V + 1); }, [&] { dump(out + "pdoc.u32", pd.data(), pd.size()); }, [&] { dump(out + "ptf.u8", pf.data(), pf.size()); }, [&] { dump(out + "boff.u64", boff.data(), N + 1); }, [&] { dump(out + "bagt.u32", bagt.data(), bagt.size()); }, [&] { dump(out + "bagf.u8", bagf.data(), bagf.size()); }, [&] { dump(out + "dl.u16", dl.data(), N); }, [&] { dump(out + "part.u32", of.data(), N); }, [&] { dump(out + "ids.txt", ids.data(), ids.size()); dump(out + "ids.u64", idoff.data(), idoff.size()); }};
    parallel(w.size(), [&](int i) { w[i](); }); lap("write");
    fprintf(stderr, "[store] documents %zu", idoff.size() - 1); fprintf(stderr, " rows %zu surface %zu stems %zu tokens %zu postings %zu\n", N, S, V, T, pd.size()); return 0;
}
