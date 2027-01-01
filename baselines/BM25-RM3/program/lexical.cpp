// BM25, and BM25 with RM3 feedback, over an inverted index held in memory. CPU only; no labels and no word lists except
// the 33 English stop words of Lucene. The three ways to split text into terms:
//   0 plain    runs of ASCII letters and digits, lower-cased (what the kit's BM25 does)
//   1 stem     the same, then Porter's stemmer
//   2 english  what Lucene's English analysis does: Unicode word breaks, no possessive 's, lower case, no stop words, Porter
// The index is shared and read-only; every thread needs a Searcher of its own.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <unordered_map>
#include <vector>
#include "words.h"
using namespace std;
typedef const unsigned char* Bytes;
namespace {

// ---------------------------------------------------------------- characters
uint32_t decode(Bytes& p, Bytes end) {
    uint32_t c = *p++;
    if (c < 0x80) return c;
    int more = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
    c &= 0x3F >> more;
    while (more-- && p < end) c = c << 6 | (*p++ & 0x3F);
    return c;
}
void encode(uint32_t c, string& out) {
    if (c < 0x80) out += char(c);
    else if (c < 0x800) { out += char(0xC0 | c >> 6); out += char(0x80 | (c & 0x3F)); }
    else if (c < 0x10000) { out += char(0xE0 | c >> 12); out += char(0x80 | (c >> 6 & 0x3F)); out += char(0x80 | (c & 0x3F)); }
    else { out += char(0xF0 | c >> 18); out += char(0x80 | (c >> 12 & 0x3F)); out += char(0x80 | (c >> 6 & 0x3F)); out += char(0x80 | (c & 0x3F)); }
}
int kind(uint32_t c) {
    if (c < 128) return ascii_class[c];
    auto r = upper_bound(begin(class_ranges), end(class_ranges), c, [](uint32_t v, const ClassRange& x) { return v < x.first; });
    return r != begin(class_ranges) && c <= (--r)->last ? int(r->kind) : int(OTHER);
}
uint32_t lower(uint32_t c) {
    if (c < 128) return c >= 'A' && c <= 'Z' ? c + 32 : c;
    auto r = lower_bound(begin(lower_pairs), end(lower_pairs), c, [](const LowerPair& x, uint32_t v) { return x.from < v; });
    return r != end(lower_pairs) && r->from == c ? r->to : c;
}

// ---------------------------------------------------------------- Porter's stemmer (1980), with the later rules "bli" and "logi"
struct Stemmer {
    u32string w;
    bool consonant(int i) const {
        switch (w[i]) { case 'a': case 'e': case 'i': case 'o': case 'u': return false; case 'y': return !i || !consonant(i - 1); }
        return true;
    }
    int measure(int n) const {                      // vowel-consonant groups in the first n letters
        int m = 0;
        for (int i = 1; i < n; ++i) m += consonant(i) && !consonant(i - 1);
        return m;
    }
    bool vowel(int n) const { for (int i = 0; i < n; ++i) if (!consonant(i)) return true; return false; }
    bool twin(int n) const { return n > 1 && w[n - 1] == w[n - 2] && consonant(n - 1); }
    bool shortend(int n) const {                    // consonant, vowel, consonant other than w, x, y
        return n > 2 && consonant(n - 1) && !consonant(n - 2) && consonant(n - 3) && w[n - 1] != 'w' && w[n - 1] != 'x' && w[n - 1] != 'y';
    }
    int before(const char* s) const {               // letters left when s is taken off the end, or -1
        int l = strlen(s), n = int(w.size()) - l;
        if (n < 0) return -1;
        for (int i = 0; i < l; ++i) if (w[n + i] != char32_t(s[i])) return -1;
        return n;
    }
    void put(int n, const char* s) { w.resize(n); while (*s) w += char32_t(*s++); }
    struct Rule { const char *from, *to; };
    template<size_t N> void apply(const Rule (&rules)[N]) {
        for (auto& r : rules) { int n = before(r.from); if (n >= 0) { if (measure(n) > 0) put(n, r.to); return; } }
    }
    void run() {
        if (w.size() < 3) return;
        int n;
        if (w.back() == 's') {
            if (before("sses") >= 0 || before("ies") >= 0) w.resize(w.size() - 2);
            else if (w[w.size() - 2] != 's') w.pop_back();
        }
        if ((n = before("eed")) >= 0) { if (measure(n) > 0) w.pop_back(); }
        else if (((n = before("ed")) >= 0 || (n = before("ing")) >= 0) && vowel(n)) {
            w.resize(n);
            if (before("at") >= 0 || before("bl") >= 0 || before("iz") >= 0) w += U'e';
            else if (twin(n)) { char32_t c = w.back(); if (c != 'l' && c != 's' && c != 'z') w.pop_back(); }
            else if (measure(n) == 1 && shortend(n)) w += U'e';
        }
        if ((n = before("y")) >= 0 && vowel(n)) w.back() = 'i';
        static const Rule double_suffix[] = {{"ational","ate"},{"tional","tion"},{"enci","ence"},{"anci","ance"},{"izer","ize"},{"bli","ble"},
            {"alli","al"},{"entli","ent"},{"eli","e"},{"ousli","ous"},{"ization","ize"},{"ation","ate"},{"ator","ate"},{"alism","al"},
            {"iveness","ive"},{"fulness","ful"},{"ousness","ous"},{"aliti","al"},{"iviti","ive"},{"biliti","ble"},{"logi","log"}};
        static const Rule ending[] = {{"icate","ic"},{"ative",""},{"alize","al"},{"iciti","ic"},{"ical","ic"},{"ful",""},{"ness",""}};
        static const char* const last[] = {"al","ance","ence","er","ic","able","ible","ant","ement","ment","ent","ion","ou","ism","ate","iti","ous","ive","ize"};
        if (w.size() > 1) apply(double_suffix);
        apply(ending);
        if (w.size() > 1) for (auto s : last) if ((n = before(s)) >= 0) {
            bool ok = strcmp(s, "ion") || (n > 0 && (w[n - 1] == 's' || w[n - 1] == 't'));
            if (ok && measure(n) > 1) w.resize(n);
            break;
        }
        n = w.size();
        int m = measure(n);
        if (w.back() == 'e' && (m > 1 || (m == 1 && !shortend(n - 1)))) w.pop_back();
        if (w.back() == 'l' && twin(w.size()) && m > 1) w.pop_back();
    }
};

// ---------------------------------------------------------------- text to terms
enum { PLAIN, STEM, ENGLISH };
const char* const stop_words[] = {"a","an","and","are","as","at","be","but","by","for","if","in","into","is","it","no","not","of","on","or","such",
    "that","the","their","then","there","these","they","this","to","was","will","with"};

template<class F> void split_ascii(Bytes p, Bytes end, F f) {
    auto part = [](unsigned char c) { return ascii_class[c & 127] && c < 128 && isalnum(c); };
    while (p < end) {
        while (p < end && !part(*p)) ++p;
        Bytes s = p;
        while (p < end && part(*p)) ++p;
        if (p > s) f(string_view((const char*)s, min<size_t>(p - s, 96)));
    }
}
// Unicode's rules for word breaks (UAX 29) in the form Lucene uses them. Emoji are not indexed.
template<class F> void split_words(Bytes p, Bytes end, F f) {
    auto text = [](Bytes a, Bytes b) { return string_view((const char*)a, b - a); };
    auto extenders = [&](Bytes& q) { while (q < end) { Bytes r = q; if (kind(decode(r, end)) != EXTEND) break; q = r; } };
    auto joins = [](int a, int b) {
        bool x = a == LETTER || a == NUMBER, y = b == LETTER || b == NUMBER;
        return (x && y) || (a == KATAKANA && b == KATAKANA) || (a == UNDER && (y || b == KATAKANA || b == UNDER)) || (b == UNDER && (x || a == KATAKANA));
    };
    while (p < end) {
        Bytes s = p;
        int last = kind(decode(p, end));
        if (last == OTHER || last == MIDLETTER || last == MIDNUM || last == MIDBOTH || last == EXTEND) continue;
        extenders(p);
        if (last == IDEOGRAPH || last == HIRAGANA) { f(text(s, p)); continue; }
        bool word = last != UNDER;
        int letters = 1;
        while (p < end && letters < 255) {
            Bytes q = p;
            int c = kind(decode(q, end));
            if (last == SEASIAN ? c == SEASIAN : joins(last, c)) { last = c; word |= c != UNDER; }
            else if ((last == LETTER && (c == MIDLETTER || c == MIDBOTH)) || (last == NUMBER && (c == MIDNUM || c == MIDBOTH))) {
                extenders(q);
                if (q >= end || kind(decode(q, end)) != last) break;
                ++letters;
            } else break;
            extenders(q);
            p = q; ++letters;
        }
        if (word) f(text(s, p));
    }
}
// One token to its term; empty when it is a stop word.
struct Normalizer {
    int analysis;
    Stemmer stem;
    unordered_map<string, int> stop;
    explicit Normalizer(int a) : analysis(a) { for (auto s : stop_words) stop[s] = 1; }
    string operator()(string_view token) {
        string out;
        if (analysis == ENGLISH) {
            size_t n = token.size();
            if (n > 1 && (token[n - 1] == 's' || token[n - 1] == 'S'))
                for (string_view mark : {"'", "\xE2\x80\x99", "\xEF\xBC\x87"})
                    if (n > mark.size() && token.substr(n - 1 - mark.size(), mark.size()) == mark) { token.remove_suffix(1 + mark.size()); break; }
        }
        Bytes p = (Bytes)token.data(), end = p + token.size();
        stem.w.clear();
        while (p < end) stem.w += char32_t(lower(decode(p, end)));
        if (analysis == ENGLISH) {
            for (auto c : stem.w) encode(c, out);
            if (stop.count(out)) return "";
            out.clear();
        }
        if (analysis != PLAIN) stem.run();
        for (auto c : stem.w) encode(c, out);
        return out;
    }
};
template<class F> void tokens(int analysis, const char* text, F f) {
    Bytes p = (Bytes)text, end = p + strlen(text);
    if (analysis == ENGLISH) split_words(p, end, f); else split_ascii(p, end, f);
}

// ---------------------------------------------------------------- building
struct File {
    FILE* f;
    File(const char* path, const char* mode) : f(fopen(path, mode)) { if (!f) throw runtime_error("cannot open index file"); }
    ~File() { if (f) fclose(f); }
    void write(const void* p, size_t n) { if (n && fwrite(p, 1, n, f) != n) throw runtime_error("write failed"); }
    void read(void* p, size_t n) { if (n && fread(p, 1, n, f) != n) throw runtime_error("index file too short"); }
    template<class T> void put(const vector<T>& v) { write(v.data(), v.size() * sizeof(T)); }
};
struct Header { uint64_t magic, analysis, docs, terms, postings, words, id_bytes, term_bytes, forward; };
const uint64_t MAGIC = 0x3130786C61636978ull;

struct Builder {
    Normalizer norm;
    unordered_map<string, int64_t> known;            // token as written -> number of its term, -1 for stop words
    unordered_map<string, uint32_t> number;
    vector<const string*> names;
    vector<uint32_t> length, term, bag;
    vector<uint16_t> tf;
    vector<uint64_t> start{0}, id_end;
    string ids, key;
    uint64_t words = 0;
    explicit Builder(int a) : norm(a) {}
    void add(const char* id, const char* text) {
        ids += id; id_end.push_back(ids.size());
        bag.clear();
        tokens(norm.analysis, text, [&](string_view t) {
            key.assign(t);
            auto it = known.find(key);
            if (it == known.end()) {
                string s = norm(t);
                int64_t n = -1;
                if (!s.empty()) {
                    auto [at, fresh] = number.emplace(s, number.size());
                    if (fresh) names.push_back(&at->first);
                    n = at->second;
                }
                it = known.emplace(key, n).first;
            }
            if (it->second >= 0) bag.push_back(uint32_t(it->second));
        });
        length.push_back(bag.size()); words += bag.size();
        sort(bag.begin(), bag.end());
        for (size_t i = 0, j; i < bag.size(); i = j) {
            for (j = i; j < bag.size() && bag[j] == bag[i]; ++j);
            term.push_back(bag[i]); tf.push_back(uint16_t(min<size_t>(j - i, 65535)));
        }
        start.push_back(term.size());
    }
    void save(const char* path, bool forward) {
        size_t V = names.size(), P = term.size(), D = length.size();
        vector<uint32_t> order(V), rank(V);           // terms are numbered in alphabetical order, so that ties can be broken by number
        for (size_t i = 0; i < V; ++i) order[i] = i;
        sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return *names[a] < *names[b]; });
        for (size_t i = 0; i < V; ++i) rank[order[i]] = i;
        string blob; vector<uint64_t> term_end;
        for (auto t : order) { blob += *names[t]; term_end.push_back(blob.size()); }
        for (auto& t : term) t = rank[t];
        File f(path, "wb");
        Header h{MAGIC, uint64_t(norm.analysis), D, V, P, words, ids.size(), blob.size(), forward};
        f.write(&h, sizeof h); f.put(length); f.put(id_end); f.write(ids.data(), ids.size()); f.put(term_end); f.write(blob.data(), blob.size());
        if (forward) { f.put(start); f.put(term); f.put(tf); }
        vector<uint64_t> at(V + 1);
        for (auto t : term) ++at[t + 1];
        for (size_t t = 0; t < V; ++t) at[t + 1] += at[t];
        f.put(at);
        { vector<uint32_t> doc(P); auto next = at;
          for (size_t d = 0; d < D; ++d) for (size_t i = start[d]; i < start[d + 1]; ++i) doc[next[term[i]]++] = d;
          f.put(doc); }
        { vector<uint16_t> freq(P); auto next = at;
          for (size_t i = 0; i < P; ++i) freq[next[term[i]]++] = tf[i];
          f.put(freq); }
        if (fclose(f.f)) { f.f = nullptr; throw runtime_error("write failed"); }
        f.f = nullptr;
    }
};

// ---------------------------------------------------------------- searching
template<class T> struct Array {                      // read once, in huge pages where the system offers them
    T* p = nullptr; size_t n = 0;
    void load(File& f, size_t count) {
        n = count;
        size_t bytes = (max<size_t>(n * sizeof(T), 1) + (1 << 21) - 1) >> 21 << 21;
        p = (T*)aligned_alloc(1 << 21, bytes);
        if (!p) throw bad_alloc();
        madvise(p, bytes, MADV_HUGEPAGE);
        f.read(p, n * sizeof(T));
    }
    ~Array() { free(p); }
    T& operator[](size_t i) const { return p[i]; }
};
struct Index {
    Header h;
    Array<uint32_t> length, doc, fterm;
    Array<uint16_t> freq, ftf;
    Array<uint64_t> id_end, term_end, at, fstart;
    Array<char> ids, names;
    unordered_map<string_view, uint32_t> number;
    vector<char> usable;                              // may this term be added by feedback?
    vector<string> id;
    explicit Index(const char* path) {
        File f(path, "rb");
        f.read(&h, sizeof h);
        if (h.magic != MAGIC) throw runtime_error("not an index");
        length.load(f, h.docs); id_end.load(f, h.docs); ids.load(f, h.id_bytes); term_end.load(f, h.terms); names.load(f, h.term_bytes);
        if (h.forward) { fstart.load(f, h.docs + 1); fterm.load(f, h.postings); ftf.load(f, h.postings); }
        at.load(f, h.terms + 1); doc.load(f, h.postings); freq.load(f, h.postings);
        number.reserve(h.terms * 2);
        for (size_t t = 0; t < h.terms; ++t) number.emplace(name(t), t);
        for (size_t d = 0; d < h.docs; ++d) { size_t a = d ? id_end[d - 1] : 0; id.emplace_back(ids.p + a, id_end[d] - a); }
        if (h.forward) for (size_t t = 0; t < h.terms; ++t) {
            auto s = name(t);
            bool ok = s.size() > 1 && s.size() < 21 && float(at[t + 1] - at[t]) / float(h.docs) <= 0.1f;
            for (char c : s) ok &= (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
            usable.push_back(ok);
        }
    }
    string_view name(size_t t) const { size_t a = t ? term_end[t - 1] : 0; return {names.p + a, term_end[t] - a}; }
    double idf(uint32_t t) const { return log((h.docs + 1.) / (at[t + 1] - at[t] + .5)); }
};
// k1 * (1 - b + b * length / average) for every document. lucene=1 rounds lengths the way Lucene stores them (for the comparison with it).
struct Norms {
    vector<double> v;
    static uint32_t stored(uint32_t n) {
        if (n < 24) return n;
        uint32_t x = n - 24;
        if (x < 16) return n;
        int shift = 28 - __builtin_clz(x);
        return 24 + (x >> shift << shift);
    }
    Norms(const Index& x, double k1, double b, bool lucene) : v(x.h.docs) {
        size_t filled = 0;
        for (size_t d = 0; d < v.size(); ++d) filled += x.length[d] > 0;
        double mean = double(x.h.words) / max<size_t>(1, lucene ? filled : v.size());
        for (size_t d = 0; d < v.size(); ++d) v[d] = k1 * (1 - b + b * (lucene ? stored(x.length[d]) : x.length[d]) / max(mean, 1e-9));
    }
};
struct Hit { double score; uint32_t doc; bool operator<(const Hit& o) const { return score != o.score ? score > o.score : doc < o.doc; } };
struct Weighted { uint32_t term; double weight; };
const uint32_t BLOCK = 1 << 14;                       // documents scored together, so that sums and norms stay in the core's cache

struct Searcher {
    const Index& x;
    Normalizer norm;
    alignas(32) double sum[BLOCK] = {};
    vector<Hit> best;
    uint64_t postings = 0;
    explicit Searcher(const Index& i) : x(i), norm(int(i.h.analysis)) {}
    void rank(const vector<Weighted>& query, const Norms& len, size_t k) {
        struct Cursor { const uint32_t *d, *end; const uint16_t* f; double w; };
        vector<Cursor> cursors;
        best.clear();
        for (auto& q : query) if (q.weight > 0) {
            size_t a = x.at[q.term], b = x.at[q.term + 1];
            cursors.push_back({x.doc.p + a, x.doc.p + b, x.freq.p + a, q.weight * x.idf(q.term)});
            postings += b - a;
        }
        double floor = 0;
        for (uint32_t base = 0; base < x.h.docs; base += BLOCK) {
            uint32_t stop = min<uint64_t>(uint64_t(base) + BLOCK, x.h.docs);
            bool any = false;
            for (auto& c : cursors) {
                if (c.d == c.end || *c.d >= stop) continue;
                any = true;
                const double w = c.w, *n = len.v.data();
                do { double f = *c.f++; sum[*c.d - base] += w * f / (f + n[*c.d]); } while (++c.d != c.end && *c.d < stop);
            }
            if (!any) continue;
            __m256d low = _mm256_set1_pd(floor);
            for (uint32_t i = 0; i < BLOCK; i += 4) {
                int hit = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_load_pd(sum + i), low, _CMP_GT_OQ));
                for (; hit; hit &= hit - 1) { uint32_t j = i + __builtin_ctz(hit); best.push_back({sum[j], base + j}); }
            }
            memset(sum, 0, sizeof sum);
            if (best.size() > 2 * k) { nth_element(best.begin(), best.begin() + (k - 1), best.end()); best.resize(k); floor = best[k - 1].score; }
        }
        size_t n = min(k, best.size());
        partial_sort(best.begin(), best.begin() + n, best.end());
        best.resize(n);
    }
    // fb_docs = 0: BM25 alone. Otherwise RM3 as in Anserini: the terms of the first fb_docs passages, weighted by the passages' scores,
    // cut to fb_terms, make up 1 - keep of the second query; the words as typed make up keep.
    void search(const char* text, const Norms& len, size_t k, int fb_docs, int fb_terms, double keep) {
        postings = 0;
        vector<Weighted> query;
        double typed = 0;
        tokens(norm.analysis, text, [&](string_view t) {
            string s = norm(t);
            if (s.empty()) return;
            ++typed;
            auto it = x.number.find(s);
            if (it == x.number.end()) return;
            for (auto& q : query) if (q.term == it->second) { ++q.weight; return; }
            query.push_back({it->second, 1});
        });
        rank(query, len, fb_docs ? size_t(fb_docs) : k);
        if (!fb_docs || best.empty()) return;
        typedef pair<float, uint32_t> Entry;           // value, term
        auto first = [](const Entry& a, const Entry& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; };
        vector<Entry> model, words;
        for (auto& hit : best) {
            words.clear();
            for (size_t i = x.fstart[hit.doc]; i < x.fstart[hit.doc + 1]; ++i) if (x.usable[x.fterm[i]]) words.push_back({float(x.ftf[i]), x.fterm[i]});
            sort(words.begin(), words.end(), first);
            if (words.size() > size_t(fb_terms)) words.resize(fb_terms);
            float total = 0;
            for (auto& w : words) total += w.first;
            for (auto& w : words) {
                float v = w.first / total * float(hit.score);
                auto it = find_if(model.begin(), model.end(), [&](const Entry& e) { return e.second == w.second; });
                if (it == model.end()) model.push_back({v, w.second}); else it->first += v;
            }
        }
        sort(model.begin(), model.end(), first);
        if (model.size() > size_t(fb_terms)) model.resize(fb_terms);
        double total = 0;
        for (auto& m : model) total += m.first;
        if (total > 0) {
            for (auto& q : query) q.weight *= keep / typed;
            for (auto& m : model) {
                double w = (1 - keep) * m.first / total;
                auto it = find_if(query.begin(), query.end(), [&](const Weighted& q) { return q.term == m.second; });
                if (it == query.end()) query.push_back({m.second, w}); else it->weight += w;
            }
        }
        rank(query, len, k);
    }
};
template<class F> auto guarded(F f, decltype(f()) bad) -> decltype(f()) {
    try { return f(); } catch (const exception& e) { fprintf(stderr, "lexical: %s\n", e.what()); return bad; }
}
}

extern "C" {
void* builder_new(int analysis) { return guarded([&] { return (void*)new Builder(analysis); }, nullptr); }
int builder_add(void* b, const char* id, const char* text) { return guarded([&] { ((Builder*)b)->add(id, text); return 0; }, -1); }
int builder_save(void* b, const char* path, int forward) { return guarded([&] { ((Builder*)b)->save(path, forward); delete (Builder*)b; return 0; }, -1); }
void* index_open(const char* path) { return guarded([&] { return (void*)new Index(path); }, nullptr); }
void index_close(void* x) { delete (Index*)x; }
void index_facts(void* x, uint64_t* out) { auto& h = ((Index*)x)->h; out[0] = h.docs; out[1] = h.terms; out[2] = h.postings; out[3] = h.words; }
const char* index_id(void* x, uint32_t d) { return ((Index*)x)->id[d].c_str(); }
void* norms_new(void* x, double k1, double b, int lucene) { return guarded([&] { return (void*)new Norms(*(Index*)x, k1, b, lucene); }, nullptr); }
void norms_free(void* n) { delete (Norms*)n; }
void* searcher_new(void* x) { return guarded([&] { return (void*)new Searcher(*(Index*)x); }, nullptr); }
void searcher_free(void* s) { delete (Searcher*)s; }
int search(void* s, void* norms, const char* text, size_t k, int fb_docs, int fb_terms, double keep, uint32_t* docs, double* scores, uint64_t* postings) {
    return guarded([&] {
        auto& q = *(Searcher*)s;
        q.search(text, *(Norms*)norms, k, fb_docs, fb_terms, keep);
        for (size_t i = 0; i < q.best.size(); ++i) { docs[i] = q.best[i].doc; if (scores) scores[i] = q.best[i].score; }
        if (postings) *postings = q.postings;
        return int(q.best.size());
    }, -1);
}
// The terms of a text, one per line, for tests. Returns the bytes needed.
size_t analyze(int analysis, const char* text, char* out, size_t room) {
    Normalizer norm(analysis);
    string all;
    tokens(analysis, text, [&](string_view t) { string s = norm(t); if (!s.empty()) { all += s; all += '\n'; } });
    if (all.size() < room) memcpy(out, all.c_str(), all.size() + 1);
    return all.size() + 1;
}
}
