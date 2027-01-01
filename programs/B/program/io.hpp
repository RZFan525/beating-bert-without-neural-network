// Files, small utilities and a persistent thread pool.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

template <class F> inline void parallel(int n, F f) { std::vector<std::thread> t; for (int i = 1; i < n; i++) t.emplace_back([&f, i] { f(i); }); f(0); for (auto& x : t) x.join(); }

// Read-only view of a file: either mapped lazily, or copied into huge-page memory so that queries never wait for a disk.
struct Map {
    const char* p = nullptr; size_t n = 0, len_ = 0;
    Map() {} ~Map() { if (p) munmap((void*)p, len_); } Map(const Map&) = delete; Map(Map&& o) : p(o.p), n(o.n), len_(o.len_) { o.p = nullptr; } Map& operator=(Map&& o) { std::swap(p, o.p); std::swap(n, o.n); std::swap(len_, o.len_); return *this; }
    explicit Map(const std::string& f, bool ram = true) {
        int fd = open(f.c_str(), O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) { perror(f.c_str()); abort(); }
        n = st.st_size; if (!n) { close(fd); return; }
        if (!ram) { p = (const char*)mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0); if (p == MAP_FAILED) { perror("mmap"); abort(); } len_ = n; close(fd); return; }
        size_t two = 2u << 20, len = (n + two - 1) / two * two; char* b = (char*)mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (b == MAP_FAILED) { perror("mmap"); abort(); } madvise(b, len, MADV_HUGEPAGE);
        size_t step = 64u << 20; std::atomic<size_t> k{0}; parallel(int(std::min<size_t>(8, (n + step - 1) / step)), [&](int) { for (size_t a; (a = k.fetch_add(step)) < n;) for (size_t x = a, z = std::min(n, a + step); x < z;) { ssize_t r = pread(fd, b + x, z - x, x); if (r <= 0) { perror(f.c_str()); abort(); } x += r; } });
        p = b; len_ = len; close(fd);
    }
    template <class T> const T* as() const { return (const T*)p; }
    template <class T> size_t count() const { return n / sizeof(T); }
};
template <class T> inline void dump(const std::string& f, const T* p, size_t n) { FILE* o = fopen(f.c_str(), "wb"); if (!o || fwrite(p, sizeof(T), n, o) != n || fclose(o)) { perror(f.c_str()); abort(); } }
struct SvHash { using is_transparent = void; size_t operator()(std::string_view s) const { return std::hash<std::string_view>()(s); } };
using Vocab = std::unordered_map<std::string, uint32_t, SvHash, std::equal_to<>>;
struct Strings { Map blob, off; size_t n = 0; Strings() {} explicit Strings(const std::string& f) : blob(f + ".txt"), off(f + ".u64"), n(off.count<uint64_t>() - 1) {}
    std::string_view operator[](size_t i) const { auto o = off.as<uint64_t>(); return {blob.p + o[i], size_t(o[i + 1] - o[i])}; } };
inline void dump_strings(const std::string& f, const std::vector<std::string>& v) { std::string b; std::vector<uint64_t> o{0}; for (auto& s : v) { b += s; o.push_back(b.size()); } dump(f + ".txt", b.data(), b.size()); dump(f + ".u64", o.data(), o.size()); }

// Worker threads that stay alive between queries; the calling thread takes part.
struct Pool {
    int n; std::vector<std::thread> th; std::mutex m; std::condition_variable go, done; const std::function<void(int)>* job = nullptr; uint64_t gen = 0; int left = 0; bool quit = false;
    explicit Pool(int n_) : n(n_) { for (int t = 1; t < n; t++) th.emplace_back([this, t] { uint64_t seen = 0; for (;;) { const std::function<void(int)>* f; { std::unique_lock<std::mutex> l(m); go.wait(l, [&] { return quit || gen != seen; }); if (quit) return; seen = gen; f = job; } (*f)(t); std::lock_guard<std::mutex> l(m); if (--left == 0) done.notify_one(); } }); }
    ~Pool() { { std::lock_guard<std::mutex> l(m); quit = true; } go.notify_all(); for (auto& x : th) x.join(); }
    void run(const std::function<void(int)>& f) { if (n == 1) { f(0); return; } { std::lock_guard<std::mutex> l(m); job = &f; left = n - 1; gen++; } go.notify_all(); f(0); std::unique_lock<std::mutex> l(m); done.wait(l, [&] { return left == 0; }); }
};
// Parallelism inside one query. Without a pool everything runs inline, which is how training spreads whole queries over threads.
struct Par {
    Pool* p = nullptr; int size() const { return p ? p->n : 1; }
    template <class F> void each(int64_t m, int64_t grain, F&& f) const { if (m <= 0) return; if (!p || m <= grain) { f(0, int64_t(0), m); return; } std::atomic<int64_t> k{0}; p->run([&](int t) { for (int64_t a; (a = k.fetch_add(grain)) < m;) f(t, a, std::min(m, a + grain)); }); }
};
