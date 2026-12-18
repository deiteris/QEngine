#pragma once
// [file-cache] The load-time direct-I/O reads of both engines: parts of the model files read once into host memory for
// every card that loads them, without the page cache (O_DIRECT; on Windows FILE_FLAG_NO_BUFFERING, compat/win).
//
// A FileRead entry is a set of file regions (4 KB-aligned spans) laid out in one host buffer, and one reader thread.
// Consumers ask for items (a set of byte ranges in the regions: one expert of a layer, a whole 27B layer) and wait for
// them; an item's pages that are not read yet are read once (a page map per region: a page is never read twice, so a
// page another item's consumer gathers from is never rewritten). A FileCache keeps entries by key (the address of the
// part's first tensor in the model's mapping, the same for every card of one load): an entry goes once every card of the
// plan released it (or skipped it: nothing to load from it), and the least recently used ones nobody holds go when host
// memory runs short or `cap` entries are cached; a consumer that comes later reads again. No consumer ever waits for
// another one. Freed buffers serve the next entry (a fresh buffer per entry has its pages faulted in and zeroed during
// the direct reads; a pinned one costs a registration).
// Users: the Flash engine's routed experts (flash/expert_read.h), the 27B's layer weights (layer_stage.h), and the read
// loop of the Flash n-gram table's pin (qe_read_file_range).
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include "common.h"
#include "env.h"
#include "host_mem.h"

// path opened for qe_read_file_range: *fd direct where the volume allows it, else the buffered *fdb (then *fd == *fdb).
// Returns whether *fd is direct
inline bool qe_open_direct(const std::string& path, int* fd, int* fdb) {
    *fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#ifdef _WIN32
    const bool direct = *fd >= 0 && qe_win_fd_is_direct(*fd);
#else
    const bool direct = *fd >= 0;
#endif
    *fdb = ::open(path.c_str(), O_RDONLY);
    CHECK(*fdb >= 0, "load: cannot open %s", path.c_str());
    if (*fd < 0) *fd = *fdb;
    return direct;
}
inline void qe_close_direct(int fd, int fdb) {
    if (fd >= 0 && fd != fdb) ::close(fd);
    if (fdb >= 0) ::close(fdb);
}

// file [b, e) into dst with fd (direct I/O: b, e and dst 4 KB-aligned), in 64 MiB reads; a read the volume refuses on fd
// is retried on fdb (buffered; fd == fdb: none). Bytes past data_end may be missing (the file ends inside the last aligned
// unit): zeroed. A failed read stops the process (a table or weights silently wrong would be worse). Returns the bytes
// read; *secs += the time in reads, *retried set on a buffered retry. FLASH_TEST_PREAD_FAIL=n (test): the n-th read fails
// once (EIO)
inline size_t qe_read_file_range(int fd, int fdb, const std::string& path, char* dst, unsigned long long b, unsigned long long e,
                                 unsigned long long data_end, bool* retried, double* secs) {
    constexpr size_t kChunk = (size_t)64 << 20;  // (llama.cpp: "works well for NVMe")
    static const long fail_at = env_ll("FLASH_TEST_PREAD_FAIL", 0);
    static std::atomic<long> nread{0};
    const size_t len = (size_t)(e - b);
    size_t got_all = 0;
    for (size_t o = 0; o < len;) {
        const size_t n = std::min(len - o, kChunk);
        const auto t0 = std::chrono::steady_clock::now();
        ssize_t got = ::pread(fd, dst + o, n, (off_t)(b + o));
        *secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const bool injected = fail_at > 0 && ++nread == fail_at;  // (counts every read of the process)
        if (injected) got = -1, errno = EIO;
        if (got < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        if (got < 0 && !injected && fd != fdb) {  // (a direct read the volume refused: the buffered descriptor)
            *retried = true;
            got = ::pread(fdb, dst + o, n, (off_t)(b + o));
        }
        CHECK(got >= 0, "load: read of %s at %llu failed: %s", path.c_str(), (unsigned long long)(b + o), strerror(errno));
        if (got == 0) {  // end of the file: only inside the padding after the last tensor
            CHECK(b + o >= data_end, "load: %s ended at %llu, expected %llu bytes", path.c_str(), (unsigned long long)(b + o), data_end);
            memset(dst + o, 0, len - o);
            break;
        }
        o += (size_t)got;
        got_all += (size_t)got;
        // the needed bytes are in: the rest of the 4 KB unit is padding (a short read ends at the end of the file, and an
        // unbuffered Windows handle refuses the misaligned read that would follow with EINVAL)
        if (b + o >= data_end) {
            memset(dst + o, 0, len - o);
            break;
        }
    }
    return got_all;
}

// buffers of freed entries, by kind (pinned: cudaHostAlloc portable, the cards copy out of it by DMA; else plain
// page-aligned memory) and size: an entry takes the smallest free one that fits
struct FcBuffers {
    struct B { char* p; size_t n; bool pinned; };
    std::mutex mu;
    std::vector<B> free;
    char* take(size_t n, bool pinned, size_t* got) {
        {
            std::lock_guard<std::mutex> l(mu);
            int best = -1;
            for (int i = 0; i < (int)free.size(); i++)
                if (free[i].pinned == pinned && free[i].n >= n && (best < 0 || free[i].n < free[best].n)) best = i;
            if (best >= 0) {
                const B b = free[best];
                free.erase(free.begin() + best);
                *got = b.n;
                return b.p;
            }
        }
        char* p = nullptr;
        if (pinned) {
            if (cudaHostAlloc((void**)&p, n, cudaHostAllocPortable) != cudaSuccess) {
                (void)cudaGetLastError();
                p = nullptr;
            }
        } else if (posix_memalign((void**)&p, 4096, n) != 0) {
            p = nullptr;
        }
        *got = n;
        return p;
    }
    void give(char* p, size_t n, bool pinned) {
        std::lock_guard<std::mutex> l(mu);
        free.push_back({p, n, pinned});
    }
    void drain() {  // (host memory short; the end of a load)
        std::vector<B> v;
        {
            std::lock_guard<std::mutex> l(mu);
            v.swap(free);
        }
        for (auto& b : v)
            if (b.pinned) (void)cudaFreeHost(b.p);
            else ::free(b.p);
    }
};
inline FcBuffers g_fc_bufs;

// one cache's reads (its start-up line)
struct FcStats {
    std::atomic<unsigned long long> bytes{0};
    std::atomic<long long> us{0};
    std::atomic<int> buffered{0}, retried{0}, entries{0}, shared{0};
    std::atomic<size_t> buf_max{0};
};

// the layout of one entry: files, regions (4 KB-aligned file spans) and items (byte ranges in the regions)
struct FcPlan {
    struct Region { int file; unsigned long long a0, a1, end; };  // file span [a0, a1), its useful bytes end at `end`
    struct Range { int region; unsigned long long b, e; };         // file bytes [b, e) inside region `region`
    std::vector<std::string> files;
    std::vector<Region> regions;
    std::vector<std::vector<Range>> items;
    size_t min_buffer = 0;  // (a buffer of at least this size: entries of one load share their buffers)
    int file_of(const std::string& path) {
        for (size_t i = 0; i < files.size(); i++)
            if (files[i] == path) return (int)i;
        files.push_back(path);
        return (int)files.size() - 1;
    }
};

class FileRead {
public:
    FileRead(FcPlan plan, bool pinned, FcStats* stats) : plan_(std::move(plan)), pinned_(pinned), stats_(stats) {
        size_t at = 0;
        for (auto& r : plan_.regions) {
            base_.push_back(at);
            page_.emplace_back((size_t)((r.a1 - r.a0) / kAlign), 0);
            at += (size_t)(r.a1 - r.a0);
        }
        buf_ = g_fc_bufs.take(std::max(at, plan_.min_buffer), pinned_, &size_);
        if (!buf_) {
            fprintf(stderr, "qengine: not enough host RAM: %.2f GB%s for the load's reads.%s\n", std::max(at, plan_.min_buffer) / 1e9,
                    pinned_ ? " of pinned memory" : "", qe_hostmem::shortage_hint().c_str());
            qe_load_oom_exit("not enough host RAM for the load's reads");
        }
        size_t m = stats_->buf_max.load();
        while (size_ > m && !stats_->buf_max.compare_exchange_weak(m, size_)) {}
        for (auto& f : plan_.files) {
            File x;
            x.path = f;
            x.direct = qe_open_direct(f, &x.fd, &x.fdb);
            files_.push_back(x);
        }
        ready_.assign(plan_.items.size(), 0);
        asked_.assign(plan_.items.size(), 0);
        th_ = std::thread([this] { run(); });
    }
    ~FileRead() {  // (nobody holds it: the reader stops after its current read)
        {
            std::lock_guard<std::mutex> l(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
        for (auto& f : files_) {
            qe_close_direct(f.fd, f.fdb);
            if (!f.direct) stats_->buffered = 1;
        }
        if (retried_) stats_->retried = 1;
        stats_->bytes += bytes_;
        stats_->us += (long long)(secs_ * 1e6);
        g_fc_bufs.give(buf_, size_, pinned_);
    }
    FileRead(const FileRead&) = delete;
    FileRead& operator=(const FileRead&) = delete;
    // queues the items of `it` (in that order) nobody asked for yet
    void ask(const std::vector<int>& it) {
        {
            std::lock_guard<std::mutex> l(mu_);
            for (int i : it)
                if (!asked_[i]) {
                    asked_[i] = 1;
                    q_.push_back(i);
                }
        }
        cv_.notify_all();
    }
    // item i (asked for) is read
    void wait(int i) {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [&] { return ready_[i] != 0; });
    }
    // the buffer address of file offset `off` in region r
    char* at(int r, unsigned long long off) const { return buf_ + base_[r] + (size_t)(off - plan_.regions[r].a0); }
    size_t bytes() const { return size_; }

private:
    static constexpr size_t kAlign = 4096;
    static constexpr int kBatch = 16;  // queued items read together (their pages merged per region: few large reads)
    struct File { std::string path; int fd = -1, fdb = -1; bool direct = false; };

    // up to kBatch queued items at a time: per region the pages of their ranges not read yet, merged into runs and read
    // (a page shared with a range read before is never read again: it holds the bytes of both and may be gathered from)
    void run() {
        std::vector<std::vector<std::pair<size_t, size_t>>> runs(plan_.regions.size());
        for (;;) {
            std::vector<int> its;
            {
                std::unique_lock<std::mutex> l(mu_);
                cv_.wait(l, [&] { return stop_ || !q_.empty(); });
                if (stop_) return;
                while (!q_.empty() && (int)its.size() < kBatch) its.push_back(q_.front()), q_.pop_front();
            }
            for (auto& v : runs) v.clear();
            for (int it : its)
                for (const FcPlan::Range& g : plan_.items[it]) {
                    const FcPlan::Region& r = plan_.regions[g.region];
                    runs[g.region].push_back({(size_t)((g.b - r.a0) / kAlign), (size_t)((g.e - r.a0 + kAlign - 1) / kAlign)});
                }
            for (size_t ri = 0; ri < runs.size(); ri++) {
                auto& v = runs[ri];
                if (v.empty()) continue;
                std::sort(v.begin(), v.end());
                const FcPlan::Region& r = plan_.regions[ri];
                std::vector<char>& pg = page_[ri];
                const File& f = files_[r.file];
                size_t p = v[0].first, end = 0;
                for (size_t k = 0; k <= v.size(); k++) {
                    if (k < v.size() && v[k].first <= std::max(end, p)) {  // (adjacent or overlapping: one span)
                        end = std::max(end, v[k].second);
                        continue;
                    }
                    for (size_t a = p; a < end;) {  // the span's pages not read yet
                        if (pg[a]) {
                            a++;
                            continue;
                        }
                        size_t b = a;
                        while (b < end && !pg[b]) b++;
                        {
                            std::lock_guard<std::mutex> l(mu_);
                            if (stop_) return;
                        }
                        const unsigned long long fb = r.a0 + a * kAlign, fe = r.a0 + b * kAlign;
                        bytes_ += qe_read_file_range(f.fd, f.fdb, f.path, at((int)ri, fb), fb, fe, std::min(fe, r.end), &retried_, &secs_);
                        std::fill(pg.begin() + a, pg.begin() + b, 1);
                        a = b;
                    }
                    if (k < v.size()) p = v[k].first, end = v[k].second;
                }
            }
            {
                std::lock_guard<std::mutex> l(mu_);
                for (int it : its) ready_[it] = 1;
            }
            cv_.notify_all();
        }
    }

    FcPlan plan_;
    bool pinned_;
    FcStats* stats_;
    std::vector<size_t> base_;
    std::vector<std::vector<char>> page_;  // 4 KB pages read, per region (the reader's own: no lock)
    std::vector<File> files_;
    char* buf_ = nullptr;
    size_t size_ = 0;
    std::vector<char> ready_, asked_;  // (mu_)
    std::deque<int> q_;                // (mu_)
    bool stop_ = false;                // (mu_)
    bool retried_ = false;
    size_t bytes_ = 0;
    double secs_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread th_;
};

class FileCache {
public:
    // pinned: entries in pinned memory; cap_env: the setting that bounds the cached entries (nullptr: none), cap its default
    FileCache(bool pinned, const char* cap_env, int cap) : pinned_(pinned), cap_env_(cap_env), cap_def_(cap) {}
    // a consumer's hold on one entry; its release counts towards the plan's cards
    class Hold {
    public:
        Hold() = default;
        Hold(FileCache* c, std::shared_ptr<FileRead> r, int users) : c_(c), r_(std::move(r)), users_(users) {}
        Hold(Hold&& o) noexcept { *this = std::move(o); }
        Hold& operator=(Hold&& o) noexcept {
            if (this != &o) {
                release();
                c_ = o.c_, r_ = std::move(o.r_), users_ = o.users_;
                o.c_ = nullptr;
            }
            return *this;
        }
        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;
        ~Hold() { release(); }
        FileRead* operator->() const { return r_.get(); }
        explicit operator bool() const { return r_ != nullptr; }
        void release() {
            if (c_ && r_) c_->release(r_, users_);
            r_.reset();
            c_ = nullptr;
        }

    private:
        FileCache* c_ = nullptr;
        std::shared_ptr<FileRead> r_;
        int users_ = 1;
    };
    // the entry of `key` (made from plan() when it is not cached), its items `it` queued; users: the consumers of the plan
    // (the entry goes once that many released or skipped it)
    template <class MakePlan>
    Hold get(const void* key, MakePlan plan, const std::vector<int>& it, int users) {
        std::shared_ptr<FileRead> r = find_or_make(key, plan);
        r->ask(it);
        return Hold(this, std::move(r), users);
    }
    // read ahead: the entry of `key` made and its items queued, nobody holding it yet
    template <class MakePlan>
    void prefetch(const void* key, MakePlan plan, const std::vector<int>& it) {
        find_or_make(key, plan, false)->ask(it);
    }
    // a consumer with nothing to load from the entry of `key`: done with it (also when another one makes it later)
    void skip(const void* key, int users) {
        std::lock_guard<std::mutex> l(mu_);
        for (size_t i = 0; i < ents_.size(); i++)
            if (ents_[i].key == key) {
                if (++ents_[i].released >= users) ents_.erase(ents_.begin() + i);
                return;
            }
        for (auto& x : pend_)
            if (x.first == key) return (void)x.second++;
        pend_.push_back({key, 1});
    }
    // the end of a load: the entries left go (a consumer that never came: a retried load), and the spare buffers
    void clear() {
        {
            std::lock_guard<std::mutex> l(mu_);
            ents_.clear();
            pend_.clear();
            last_ = 0;
        }
        g_fc_bufs.drain();
    }
    FcStats stats;

private:
    struct Ent { const void* key; std::shared_ptr<FileRead> r; int released, gets; };
    template <class MakePlan>
    std::shared_ptr<FileRead> find_or_make(const void* key, MakePlan& plan, bool use = true) {
        std::lock_guard<std::mutex> l(mu_);
        for (size_t i = 0; i < ents_.size(); i++)
            if (ents_[i].key == key) {
                Ent e = std::move(ents_[i]);  // (the most recently used last)
                ents_.erase(ents_.begin() + i);
                ents_.push_back(std::move(e));
                if (use && ents_.back().gets++ > 0) stats.shared++;  // (another consumer's read serves this one)
                return ents_.back().r;
            }
        // the oldest entries nobody holds go while `cap` are cached or host memory is short (one more entry of the last
        // one's size would take the host below its margin)
        if (!cap_) cap_ = std::max(1, cap_env_ ? env_int(cap_env_, cap_def_) : cap_def_);
        const int cap = cap_;
        auto short_ = [&] { return last_ && qe_hostmem::headroom(true) < last_; };
        if (short_()) g_fc_bufs.drain();
        for (size_t i = 0; i < ents_.size() && ((int)ents_.size() >= cap || short_());)
            if (ents_[i].r.use_count() == 1) ents_.erase(ents_.begin() + i);
            else i++;
        auto r = std::make_shared<FileRead>(plan(), pinned_, &stats);
        last_ = r->bytes();
        int done = 0;  // (consumers that skipped it before it was made)
        for (size_t i = 0; i < pend_.size(); i++)
            if (pend_[i].first == key) {
                done = pend_[i].second;
                pend_.erase(pend_.begin() + i);
                break;
            }
        ents_.push_back({key, r, done, use ? 1 : 0});
        stats.entries++;
        return r;
    }
    void release(const std::shared_ptr<FileRead>& r, int users) {
        std::lock_guard<std::mutex> l(mu_);
        for (size_t i = 0; i < ents_.size(); i++)
            if (ents_[i].r == r) {
                if (++ents_[i].released >= users) ents_.erase(ents_.begin() + i);  // (every consumer of the plan is done with it)
                break;
            }
    }
    const bool pinned_;
    const char* cap_env_;
    const int cap_def_;
    int cap_ = 0;  // (mu_; read from cap_env_ at the first entry)
    std::mutex mu_;
    std::vector<Ent> ents_;
    std::vector<std::pair<const void*, int>> pend_;  // skips before the entry exists
    size_t last_ = 0;                                // the last entry's buffer (bytes)
};

// a cache's start-up line part: "N GB read with direct I/O ..., E reads, S more loads served from them; T s of reads
// (R GB/s)"; the counters restart for a later load in this process
inline std::string fc_summary(FcStats& s, const char* what) {
    const double gb = s.bytes.load() / 1e9, t = s.us.load() / 1e6;
    char b[400];
    snprintf(b, sizeof b, "%.1f GB read %s, %d %s reads, %d more loads served from them; %.1f s of reads (%.2f GB/s), buffers of up to %.0f MB%s",
             gb, s.buffered.load() ? "buffered (a model file refused direct I/O)" : "with direct I/O (no page cache)", s.entries.load(), what,
             s.shared.load(), t, t > 0 ? gb / t : 0.0, s.buf_max.load() / 1e6, s.retried.load() ? " (some reads retried buffered)" : "");
    s.bytes = 0, s.us = 0, s.buffered = 0, s.retried = 0, s.entries = 0, s.shared = 0, s.buf_max = 0;
    return b;
}
