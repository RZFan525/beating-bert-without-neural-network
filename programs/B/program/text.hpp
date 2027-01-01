// Text handling: JSONL fields, folding, Porter stems, and a token stream that keeps punctuation, letter case and "glued to previous token" flags.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

// ---------- minimal JSON string-object reader (one object per line, string values only) ----------
inline void put_utf8(std::string& o, uint32_t c) {
    if (c < 0x80) o += char(c);
    else if (c < 0x800) { o += char(0xC0 | c >> 6); o += char(0x80 | (c & 63)); }
    else if (c < 0x10000) { o += char(0xE0 | c >> 12); o += char(0x80 | (c >> 6 & 63)); o += char(0x80 | (c & 63)); }
    else { o += char(0xF0 | c >> 18); o += char(0x80 | (c >> 12 & 63)); o += char(0x80 | (c >> 6 & 63)); o += char(0x80 | (c & 63)); }
}
inline uint32_t hex4(const char* p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) { char c = p[i]; v = v * 16 + (c <= '9' ? c - '0' : (c | 32) - 'a' + 10); }
    return v;
}
// Parses a JSON string starting at the opening quote; returns pointer past the closing quote.
inline const char* json_string(const char* p, const char* end, std::string& out) {
    out.clear();
    ++p;
    while (p < end && *p != '"') {
        if (*p != '\\') { out += *p++; continue; }
        ++p;
        switch (*p) {
            case 'n': out += '\n'; ++p; break;
            case 't': out += '\t'; ++p; break;
            case 'r': out += '\r'; ++p; break;
            case 'b': case 'f': out += ' '; ++p; break;
            case 'u': {
                uint32_t c = hex4(p + 1); p += 5;
                if (c >= 0xD800 && c < 0xDC00 && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                    uint32_t d = hex4(p + 2);
                    if (d >= 0xDC00 && d < 0xE000) { c = 0x10000 + ((c - 0xD800) << 10) + (d - 0xDC00); p += 6; }
                }
                put_utf8(out, c); break;
            }
            default: out += *p++;
        }
    }
    return p + 1;
}
struct Row { std::string id, title, text; };
inline void parse_row(const char* p, const char* end, Row& r) {
    std::string key, val;
    r.id.clear(); r.title.clear(); r.text.clear();
    while (p < end && *p != '{') ++p;
    ++p;
    while (p < end) {
        while (p < end && *p != '"' && *p != '}') ++p;
        if (p >= end || *p == '}') break;
        p = json_string(p, end, key);
        while (p < end && *p != ':') ++p;
        ++p;
        while (p < end && (*p == ' ' || *p == '\t')) ++p;
        if (p < end && *p == '"') p = json_string(p, end, val);
        else { val.clear(); while (p < end && *p != ',' && *p != '}') val += *p++; }
        if (key == "id") r.id = val; else if (key == "title") r.title = val; else if (key == "text") r.text = val;
    }
}

// ---------- folding ----------
inline uint32_t next_cp(const char*& p, const char* end) {
    unsigned char c = *p++;
    if (c < 0x80) return c;
    int n = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
    if (!n) return ' ';
    uint32_t v = c & (0x3F >> n);
    while (n-- && p < end && (*p & 0xC0) == 0x80) v = v << 6 | (*p++ & 0x3F);
    return v;
}
// Latin-1 letters to ASCII; everything else is unchanged.
inline const char* fold_latin1(uint32_t c) {
    static const char* t[64] = {"a","a","a","a","a","a","ae","c","e","e","e","e","i","i","i","i","d","n","o","o","o","o","o"," ","o","u","u","u","u","y","th","ss",
                                "a","a","a","a","a","a","ae","c","e","e","e","e","i","i","i","i","d","n","o","o","o","o","o"," ","o","u","u","u","u","y","th","y"};
    return t[c - 0xC0];
}

// ---------- Porter (1980) stemmer ----------
struct Porter {
    std::string b; int k = 0, j = 0;
    bool cons(int i) const {
        switch (b[i]) { case 'a': case 'e': case 'i': case 'o': case 'u': return false;
            case 'y': return i == 0 ? true : !cons(i - 1); default: return true; }
    }
    int m() const {
        int n = 0, i = 0;
        for (;; i++) { if (i > j) return n; if (!cons(i)) break; }
        i++;
        for (;;) {
            for (;; i++) { if (i > j) return n; if (cons(i)) break; }
            i++; n++;
            for (;; i++) { if (i > j) return n; if (!cons(i)) break; }
            i++;
        }
    }
    bool vowel() const { for (int i = 0; i <= j; i++) if (!cons(i)) return true; return false; }
    bool dbl(int i) const { return i >= 1 && b[i] == b[i - 1] && cons(i); }
    bool cvc(int i) const {
        if (i < 2 || !cons(i) || cons(i - 1) || !cons(i - 2)) return false;
        char c = b[i]; return c != 'w' && c != 'x' && c != 'y';
    }
    bool ends(const char* s) {
        int n = (int)strlen(s);
        if (n > k + 1 || b.compare(k + 1 - n, n, s) != 0) return false;
        j = k - n; return true;
    }
    void set(const char* s) { b.resize(j + 1); b += s; k = (int)b.size() - 1; }
    void r(const char* s) { if (m() > 0) set(s); }
    std::string operator()(std::string_view w) {
        b.assign(w); k = (int)b.size() - 1;
        if (k <= 1) return b;
        // 1a, 1b
        if (b[k] == 's') {
            if (ends("sses")) { k -= 2; b.resize(k + 1); }
            else if (ends("ies")) set("i");
            else if (b[k - 1] != 's') { k--; b.resize(k + 1); }
        }
        if (ends("eed")) { if (m() > 0) { k--; b.resize(k + 1); } }
        else if ((ends("ed") || ends("ing")) && vowel()) {
            k = j; b.resize(k + 1);
            if (ends("at")) set("ate"); else if (ends("bl")) set("ble"); else if (ends("iz")) set("ize");
            else if (dbl(k)) { char c = b[k]; if (c != 'l' && c != 's' && c != 'z') { k--; b.resize(k + 1); } }
            else { j = k; if (m() == 1 && cvc(k)) { b += 'e'; k++; } }
        }
        // 1c
        if (ends("y") && vowel()) b[k] = 'i';
        // 2
        static const char* s2[][2] = {{"ational","ate"},{"tional","tion"},{"enci","ence"},{"anci","ance"},{"izer","ize"},{"bli","ble"},{"alli","al"},
            {"entli","ent"},{"eli","e"},{"ousli","ous"},{"ization","ize"},{"ation","ate"},{"ator","ate"},{"alism","al"},{"iveness","ive"},
            {"fulness","ful"},{"ousness","ous"},{"aliti","al"},{"iviti","ive"},{"biliti","ble"},{"logi","log"}};
        for (auto& x : s2) if (ends(x[0])) { r(x[1]); break; }
        // 3
        static const char* s3[][2] = {{"icate","ic"},{"ative",""},{"alize","al"},{"iciti","ic"},{"ical","ic"},{"ful",""},{"ness",""}};
        for (auto& x : s3) if (ends(x[0])) { r(x[1]); break; }
        // 4
        static const char* s4[] = {"al","ance","ence","er","ic","able","ible","ant","ement","ment","ent","ion","ou","ism","ate","iti","ous","ive","ize"};
        for (auto x : s4) if (ends(x)) {
            if (!strcmp(x, "ion") && !(j >= 0 && (b[j] == 's' || b[j] == 't'))) break;
            if (m() > 1) { k = j; b.resize(k + 1); }
            break;
        }
        // 5
        j = k;
        if (b[k] == 'e') { j = k; int a = m(); if (a > 1 || (a == 1 && !cvc(k - 1))) { k--; b.resize(k + 1); } }
        j = k;
        if (b[k] == 'l' && dbl(k) && m() > 1) { k--; b.resize(k + 1); }
        return b;
    }
};

// ---------- token stream ----------
enum Punct : uint32_t { P_NONE = 0, P_STOP = 1, P_QUES, P_EXCL, P_COMMA, P_SEMI, P_COLON, P_LPAR, P_RPAR, P_QUOTE, P_DASH, P_SLASH, P_CUR, P_TITLE, P_OTHER, P_COUNT = 16 };
constexpr uint32_t ID = (1u << 28) - 1, GLUE = 1u << 31;             // bits 28-29: case class
inline uint32_t casebits(uint32_t t) { return t >> 28 & 3; }          // 0 lower, 1 Capitalised, 2 UPPER, 3 mixed
struct Tok { std::string s; uint32_t punct = 0, cas = 0; bool glue = false; };

inline const char* greek(uint32_t c) {
    static const char* n[25] = {"alpha","beta","gamma","delta","epsilon","zeta","eta","theta","iota","kappa","lambda","mu","nu","xi","omicron","pi","rho","sigma","sigma","tau","upsilon","phi","chi","psi","omega"};
    if (c >= 0x391 && c <= 0x3A9) return n[c - 0x391]; if (c >= 0x3B1 && c <= 0x3C9) return n[c - 0x3B1]; if (c == 0xB5) return "mu"; return nullptr;
}
inline char latin_ext(uint32_t c) { // U+0100..U+017F base letters
    static const char* t = "aaaaaaccccccccddddeeeeeeeeeegggggggghhhhiiiiiiiiiiiijjkkklllllllllln" "nnnnnnnnoooooooorrrrrrssssssssttttttuuuuuuuuuuuuwwyyyzzzzzzs";
    return c >= 0x100 && c < 0x100 + strlen(t) ? t[c - 0x100] : 0;
}
// UTF-8 that was decoded as cp1252 and encoded again: â€™ â€œ â€“ Â  Ã©
inline uint32_t demojibake(const char*& p, const char* end, uint32_t c) {
    const char* q = p;
    if (c == 0xE2 && q < end) {
        uint32_t a = next_cp(q, end); if (a != 0x20AC || q >= end) return c;
        uint32_t b = next_cp(q, end); uint32_t r = b == 0x2122 ? '\'' : b == 0x2DC ? '\'' : b == 0x153 || b == 0x9D ? '"' : b == 0x201C || b == 0x201D ? '-' : b == 0xA6 ? '.' : b == 0xA2 ? ' ' : 0;
        if (r) { p = q; return r; } return c;
    }
    if (c == 0xC2 && q < end) { uint32_t a = next_cp(q, end); if (a >= 0xA0 && a <= 0xBF) { p = q; return a; } return c; }
    if (c == 0xC3 && q < end) { uint32_t a = next_cp(q, end); if (a >= 0xA0 && a <= 0xBF) { p = q; return a + 0x40; } return c; }
    return c;
}
template <class F> inline void scan(std::string_view s, F&& emit) {
    Tok t; bool space = true; int up = 0, lo = 0; bool first_up = false;
    const char *p = s.data(), *end = p + s.size();
    auto isal = [](int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
    auto isdg = [](int c) { return c >= '0' && c <= '9'; };
    auto peek = [&](int i) -> int { return p + i < end ? (unsigned char)p[i] : 0; };
    auto flush = [&] {
        if (t.s.empty()) return;
        if (t.s.size() > 48) t.s.resize(48);
        t.cas = up == 0 ? 0 : (lo == 0 && up > 1) ? 2 : (first_up && up == 1) ? 1 : 3; t.punct = 0;
        emit(t); t.s.clear(); up = lo = 0; first_up = false; space = false; t.glue = true;
    };
    auto put = [&](char c, bool upper) { if (t.s.empty()) { t.glue = !space; first_up = upper; } upper ? up++ : lo++; t.s += c; };
    auto word = [&](const char* w) { flush(); t.glue = !space; for (; *w; ++w) { t.s += *w; lo++; } flush(); };
    auto mark = [&](uint32_t k) { flush(); Tok m; m.punct = k; m.glue = !space; emit(m); space = false; };
    while (p < end) {
        uint32_t c = next_cp(p, end);
        if (c == 0xE2 || c == 0xC2 || c == 0xC3) c = demojibake(p, end, c);
        if (c >= 'a' && c <= 'z') { put(char(c), false); continue; }
        if (c >= 'A' && c <= 'Z') { put(char(c + 32), true); continue; }
        if (isdg(c)) { put(char(c), false); continue; }
        if (c == 0x2018 || c == 0x2019 || c == 0x60 || c == 0xB4) c = '\'';
        if (c == ' ' || c == '\n' || c == '\t' || c == '\r' || c == 0xA0 || (c >= 0x2000 && c <= 0x200B) || c == 0x3000 || c == 0xFEFF) { flush(); space = true; continue; }
        bool in = !t.s.empty(); int n1 = peek(0), n2 = peek(1);
        if (c == '\'') {
            if (in && (n1 == 's' || n1 == 'S') && !isal(n2) && !isdg(n2)) { ++p; flush(); }
            else if (in && isal(n1)) {}                       // don't -> dont
            else mark(P_QUOTE);
            continue;
        }
        if (c == ',' && in && isdg(t.s.back()) && isdg(n1) && isdg(n2) && isdg(peek(2)) && !isdg(peek(3))) continue; // 1,000
        if (c == '.') {
            if (in && isdg(t.s.back()) && isdg(n1)) { t.s += '.'; continue; }                        // 3.5
            if (in && t.s.size() <= 4 && isal(n1) && (n2 == '.' || (!isal(n2) && !isdg(n2) && t.s.size() > 1 && up == (int)t.s.size())) && isal(t.s.back()) && (t.s.size() == 1 || up == (int)t.s.size())) continue; // u.s. -> us
            if (!in && isdg(n1) && space) { t.glue = false; t.s = "0."; lo = 1; continue; }
            if (in && isal(n1)) { flush(); continue; }        // sentence runs together or a domain name: split without a stop
            mark(P_STOP); continue;
        }
        if ((c == '+' || c == '#') && in && t.s.size() <= 2 && isal(t.s[0])) {
            int k = 0; while (peek(k) == '+') k++; if (!isal(peek(k)) && !isdg(peek(k))) { t.s += char(c); while (k--) { t.s += '+'; ++p; } flush(); continue; }
        }
        switch (c) {
            case '%': word("percent"); continue; case 0xB0: case 0xBA: word("degree"); continue; case '&': word("and"); continue;
            case 0xB2: put('2', false); continue; case 0xB3: put('3', false); continue;
            case 0xBD: word("1/2"); continue; case 0xBC: word("1/4"); continue; case 0xBE: word("3/4"); continue;
            case '$': case 0xA3: case 0x20AC: case 0xA5: mark(P_CUR); continue;
            case '?': mark(P_QUES); continue; case '!': mark(P_EXCL); continue; case ',': mark(P_COMMA); continue; case ';': mark(P_SEMI); continue;
            case ':': mark(P_COLON); continue; case '(': case '[': mark(P_LPAR); continue; case ')': case ']': mark(P_RPAR); continue;
            case '"': case 0x201C: case 0x201D: case 0xAB: case 0xBB: mark(P_QUOTE); continue;
            case '-': case 0x2010: case 0x2011: if (in || (!space && (isal(n1) || isdg(n1)))) { flush(); continue; } mark(P_DASH); continue; // x-ray stays adjacent
            case 0x2013: case 0x2014: if (in && isdg(t.s.back()) && isdg(n1)) { flush(); continue; } mark(P_DASH); continue;
            case '/': if (in) { flush(); continue; } mark(P_SLASH); continue;
            case 0x2026: mark(P_STOP); continue;
        }
        if (c < 0xC0) { flush(); if (c > ' ' && c != '\\' && c != '_' && c != '*' && c != '|') mark(P_OTHER); else if (c == '|' || c == '*') mark(P_OTHER); continue; }
        if (c <= 0xFF) { const char* f = fold_latin1(c); if (*f == ' ') flush(); else for (; *f; ++f) put(*f, c < 0xDF); continue; }
        if (char l = latin_ext(c)) { put(l, !(c & 1)); continue; }
        if (const char* g = greek(c)) { word(g); continue; }
        if (c >= 0x300 && c < 0x370) continue;                                                       // combining marks
        if ((c >= 0x2000 && c < 0x2E80) || (c >= 0x3001 && c < 0x3040) || c >= 0xE000) { flush(); continue; }
        if (c >= 0x2E80) { flush(); t.glue = !space; put_utf8(t.s, c); lo = 1; flush(); } else { if (t.s.empty()) t.glue = !space; put_utf8(t.s, c); lo++; }
    }
    flush();
}
inline std::string stem_of(const std::string& w) {
    static thread_local Porter st; bool a = true, d = false;
    for (char c : w) { if (!(c >= 'a' && c <= 'z')) a = false; if (c >= '0' && c <= '9') d = true; }
    if (a) return st(w);
    if (d && w.size() > 2 && w.back() == 's' && isdigit((unsigned char)w[w.size() - 2])) return w.substr(0, w.size() - 1); // 1990s
    return w;
}
