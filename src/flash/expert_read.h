#pragma once
// [q35-dio-load] A layer's routed-expert tensors for Worker::load_groups, read with direct I/O (layer_stage.h: O_DIRECT, on
// Windows FILE_FLAG_NO_BUFFERING) instead of through the file mapping, once for every card that loads the layer.
//
// The cards' expert groups interleave (make_plan: consecutive groups of an expert on different cards), so each card needs a
// part of nearly every expert, and an expert's down-projection rows hold every group's columns: read per card, a TP2 load
// read the layer twice (measured: 34.1 GB vs 17.0 GB on one card). ExpertCache shares the reads instead: the first card to
// reach a layer creates its entry (ExpertRead: a host buffer laid out as the file, one reader thread); each card asks for
// the experts it gathers, those nobody asked for yet are queued and read once, and a card waits only for the experts of
// its own batch. A card never waits for another card: an entry is dropped once every card of the plan is done with it (a
// card with no routed expert of the layer to gather counts as done), and the least recently used ones nobody holds go when
// host memory runs short or FLASH_LOAD_CACHE_LAYERS (default 16) are cached; a card that comes later (a load retried after
// an out-of-memory stop) reads the layer again. A freed entry's buffer serves the next layer (no fresh pages per layer).
// The bytes never pass through the page cache; the mapping's path read every expert on every card through it
// (MADV_POPULATE_READ; on Windows PrefetchVirtualMemory and a touch of every page) and dropped it per layer afterwards
// (QE_LOAD_DROP), which does nothing on Windows: the files filled the standby list.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../layer_stage.h"

// every read of this load: the start-up line (xr_summary)
struct XrStats {
    std::atomic<unsigned long long> bytes{0};
    std::atomic<long long> us{0};
    std::atomic<int> buffered{0}, retried{0}, layers{0}, shared{0};
};
inline XrStats g_xr;

// buffers of freed entries, for the next layer (a fresh layer-sized allocation per layer has its pages faulted in and zeroed
// during the direct reads)
struct XrBuffers {
    std::mutex mu;
    std::vector<std::pair<char*, size_t>> free;
    char* take(size_t n) {
        {
            std::lock_guard<std::mutex> l(mu);
            for (size_t i = 0; i < free.size(); i++)
                if (free[i].second == n) {
                    char* p = free[i].first;
                    free.erase(free.begin() + i);
                    return p;
                }
        }
        char* p = nullptr;
        return posix_memalign((void**)&p, 4096, n) == 0 ? p : nullptr;
    }
    void give(char* p, size_t n) {
        std::lock_guard<std::mutex> l(mu);
        free.push_back({p, n});
    }
    void drain() {  // (host memory short; the end of the load)
        std::lock_guard<std::mutex> l(mu);
        for (auto& f : free) ::free(f.first);
        free.clear();
    }
};
inline XrBuffers g_xr_bufs;

class ExpertRead {
public:
    // t[j] (nullptr: none): tensors of ne experts, stride[j] bytes each, expert e at e * stride[j]. Allocates the buffer
    // (every expert's bytes at their place; only the experts asked for are read) and starts the reader
    ExpertRead(const SafeTensors& st, const TensorInfo* const* t, const size_t* stride, int nt, int ne) {
        size_t at = 0;
        t_.resize(nt);
        for (int j = 0; j < nt; j++) {
            if (!t[j]) continue;
            Ten& x = t_[j];
            CHECK(t[j]->nbytes >= (size_t)ne * stride[j], "load: an expert tensor of %zu bytes, %d x %zu expected", t[j]->nbytes, ne,
                  stride[j]);
            size_t off = 0;
            const std::string f = st.file_of(t[j]->data, &off);
            CHECK(!f.empty(), "load: an expert tensor outside the model files' mappings");
            x.on = true;
            x.file = fd_of(f);
            x.off = off;
            x.stride = stride[j];
            x.a0 = off / kAlign * kAlign;
            x.end = off + (unsigned long long)ne * stride[j];
            const size_t span = (size_t)((x.end + kAlign - 1) / kAlign * kAlign - x.a0);
            x.base = at;
            x.page.assign(span / kAlign, 0);
            at += span;
        }
        size_ = at;
        buf_ = g_xr_bufs.take(at);
        if (!buf_) {
            fprintf(stderr, "qflash: not enough host RAM: %.2f GB for the expert reads of one layer.%s\n", at / 1e9,
                    qe_hostmem::shortage_hint().c_str());
            qe_load_oom_exit("not enough host RAM for the expert reads");
        }
        ready_.assign(ne, 0);
        asked_.assign(ne, 0);
        th_ = std::thread([this] { run(); });
    }
    ~ExpertRead() {  // (the last holder: the reader stops after its current read)
        {
            std::lock_guard<std::mutex> l(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
        for (auto& f : files_) {
            qe_close_direct(f.fd, f.fdb);
            if (!f.direct) g_xr.buffered = 1;
        }
        if (retried_) g_xr.retried = 1;
        g_xr.bytes += bytes_;
        g_xr.us += (long long)(secs_ * 1e6);
        g_xr_bufs.give(buf_, size_);
    }
    ExpertRead(const ExpertRead&) = delete;
    ExpertRead& operator=(const ExpertRead&) = delete;
    // queues the experts of ex (ascending) nobody asked for yet, in runs of consecutive experts
    void ask(const std::vector<int>& ex) {
        {
            std::lock_guard<std::mutex> l(mu_);
            for (size_t i = 0; i < ex.size();) {
                if (asked_[ex[i]]) {
                    i++;
                    continue;
                }
                const int e0 = ex[i];
                int e1 = e0 + 1;
                asked_[e0] = 1;
                for (i++; i < ex.size() && ex[i] == e1 && e1 - e0 < kRun && !asked_[e1]; i++) asked_[e1++] = 1;
                q_.push_back({e0, e1});
            }
        }
        cv_.notify_all();
    }
    size_t bytes() const { return size_; }
    // expert e (asked for) is read
    void wait(int e) {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [&] { return ready_[e] != 0; });
    }
    // expert e's bytes of tensor j (after wait(e))
    const char* at(int j, int e) const {
        const Ten& x = t_[j];
        return buf_ + x.base + (size_t)(x.off + (unsigned long long)e * x.stride - x.a0);
    }

private:
    static constexpr size_t kAlign = 4096;
    static constexpr int kRun = 16;  // experts per read run (Qwen4: 16 x 1.6 MB of INT4 rows)
    struct File { std::string path; int fd = -1, fdb = -1; bool direct = false; };
    struct Ten {
        bool on = false;
        int file = 0;
        unsigned long long off = 0, a0 = 0, end = 0;  // the tensor's offset, its 4 KB-aligned start, its experts' end
        size_t stride = 0, base = 0;                   // bytes per expert; the region's place in the buffer
        std::vector<char> page;                        // 4 KB pages read (the reader's own: no lock)
    };
    struct Run { int e0, e1; };

    int fd_of(const std::string& path) {
        for (size_t i = 0; i < files_.size(); i++)
            if (files_[i].path == path) return (int)i;
        File f;
        f.path = path;
        f.direct = qe_open_direct(path, &f.fd, &f.fdb);
        files_.push_back(f);
        return (int)files_.size() - 1;
    }
    // each run's pages that are not read yet (a page shared with a run read before is never read again: it holds the
    // bytes of both and may be gathered from), then its experts are ready
    void run() {
        for (;;) {
            Run r;
            {
                std::unique_lock<std::mutex> l(mu_);
                cv_.wait(l, [&] { return stop_ || !q_.empty(); });
                if (stop_) return;
                r = q_.front();
                q_.pop_front();
            }
            for (Ten& x : t_) {
                if (!x.on) continue;
                const File& f = files_[x.file];
                const size_t p0 = (size_t)((x.off + (unsigned long long)r.e0 * x.stride - x.a0) / kAlign),
                             p1 = (size_t)((x.off + (unsigned long long)r.e1 * x.stride - x.a0 + kAlign - 1) / kAlign);
                for (size_t p = p0; p < p1;) {
                    if (x.page[p]) {
                        p++;
                        continue;
                    }
                    size_t q = p;
                    while (q < p1 && !x.page[q]) q++;
                    {
                        std::lock_guard<std::mutex> l(mu_);
                        if (stop_) return;
                    }
                    const unsigned long long fb = x.a0 + p * kAlign, fe = x.a0 + q * kAlign;
                    bytes_ += qe_read_file_range(f.fd, f.fdb, f.path, buf_ + x.base + p * kAlign, fb, fe, std::min(fe, x.end), &retried_,
                                                 &secs_);
                    std::fill(x.page.begin() + p, x.page.begin() + q, 1);
                    p = q;
                }
            }
            {
                std::lock_guard<std::mutex> l(mu_);
                for (int e = r.e0; e < r.e1; e++) ready_[e] = 1;
            }
            cv_.notify_all();
        }
    }

    std::vector<Ten> t_;
    std::vector<File> files_;
    char* buf_ = nullptr;
    size_t size_ = 0;
    std::vector<char> ready_, asked_;  // (mu_)
    std::deque<Run> q_;                // (mu_)
    bool stop_ = false;                // (mu_)
    bool retried_ = false;
    size_t bytes_ = 0;
    double secs_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread th_;
};

class ExpertCache {
public:
    // a card's hold on one layer's entry; its release counts towards the plan's cards
    class Hold {
    public:
        Hold() = default;
        Hold(ExpertCache* c, std::shared_ptr<ExpertRead> r, int users) : c_(c), r_(std::move(r)), users_(users) {}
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
        ExpertRead* operator->() const { return r_.get(); }
        explicit operator bool() const { return r_ != nullptr; }
        void release() {
            if (c_ && r_) c_->release(r_, users_);
            r_.reset();
            c_ = nullptr;
        }

    private:
        ExpertCache* c_ = nullptr;
        std::shared_ptr<ExpertRead> r_;
        int users_ = 1;
    };
    // the layer whose tensor t[0] is mapped there (every card of one load sees the same mapping), its experts ex queued;
    // users: the cards of the plan that load this layer (the entry goes once that many released it)
    Hold get(const SafeTensors& st, const TensorInfo* const* t, const size_t* stride, int nt, int ne, const std::vector<int>& ex,
             int users) {
        std::shared_ptr<ExpertRead> r;
        {
            std::lock_guard<std::mutex> l(mu_);
            for (size_t i = 0; i < ents_.size(); i++)
                if (ents_[i].key == t[0]->data) {
                    Ent e = std::move(ents_[i]);  // (the most recently used last)
                    ents_.erase(ents_.begin() + i);
                    ents_.push_back(std::move(e));
                    r = ents_.back().r;
                    g_xr.shared++;
                    break;
                }
            if (!r) {
                // the oldest entries nobody holds go while FLASH_LOAD_CACHE_LAYERS are cached or host memory is short (one more
                // layer of the last one's size would take the host below its margin)
                static const int cap = std::max(1, env_int("FLASH_LOAD_CACHE_LAYERS", 16));
                auto short_ = [&] { return last_ && qe_hostmem::headroom(true) < last_; };
                if (short_()) g_xr_bufs.drain();
                for (size_t i = 0; i < ents_.size() && ((int)ents_.size() >= cap || short_());)
                    if (ents_[i].r.use_count() == 1) ents_.erase(ents_.begin() + i);
                    else i++;
                r = std::make_shared<ExpertRead>(st, t, stride, nt, ne);
                last_ = r->bytes();
                int done = 0;  // (cards that skipped the layer before it was created)
                for (size_t i = 0; i < pend_.size(); i++)
                    if (pend_[i].first == t[0]->data) {
                        done = pend_[i].second;
                        pend_.erase(pend_.begin() + i);
                        break;
                    }
                ents_.push_back({t[0]->data, r, done});
                g_xr.layers++;
            }
        }
        r->ask(ex);
        return Hold(this, std::move(r), users);
    }
    // a card of the plan with no routed expert of the layer (its tensor t0 mapped there) to gather: done with it (also when
    // another card creates the entry later)
    void skip(const void* t0, int users) {
        std::lock_guard<std::mutex> l(mu_);
        for (size_t i = 0; i < ents_.size(); i++)
            if (ents_[i].key == t0) {
                if (++ents_[i].released >= users) ents_.erase(ents_.begin() + i);
                return;
            }
        for (auto& x : pend_)
            if (x.first == t0) return (void)x.second++;
        pend_.push_back({t0, 1});
    }
    // the end of the load: the entries left go (a card that never came for them: a retried load), and the spare buffers
    void clear() {
        {
            std::lock_guard<std::mutex> l(mu_);
            ents_.clear();
            pend_.clear();
            last_ = 0;
        }
        g_xr_bufs.drain();
    }

private:
    struct Ent { const void* key; std::shared_ptr<ExpertRead> r; int released; };
    void release(const std::shared_ptr<ExpertRead>& r, int users) {
        std::lock_guard<std::mutex> l(mu_);
        for (size_t i = 0; i < ents_.size(); i++)
            if (ents_[i].r == r) {
                if (++ents_[i].released >= users) ents_.erase(ents_.begin() + i);  // (every card of the plan is done with it)
                break;
            }
    }
    std::mutex mu_;
    std::vector<Ent> ents_;
    std::vector<std::pair<const void*, int>> pend_;  // skips before the entry exists
    size_t last_ = 0;                                // the last entry's buffer (bytes)
};
inline ExpertCache g_xr_cache;

// the start-up line of the expert reads (after every load); the counters restart for a later load in this process
inline void xr_summary(const char* tag) {
    g_xr_cache.clear();
    const double gb = g_xr.bytes.load() / 1e9, s = g_xr.us.load() / 1e6;
    if (gb > 0)
        fprintf(stderr, "%s expert weights: %.1f GB read %s, %d layer reads, %d more layer loads served from them; %.1f s of reads "
                        "(%.2f GB/s)%s\n", tag, gb,
                g_xr.buffered.load() ? "buffered (a model file refused direct I/O)" : "with direct I/O (no page cache)",
                g_xr.layers.load(), g_xr.shared.load(), s, s > 0 ? gb / s : 0.0, g_xr.retried.load() ? " (some reads retried buffered)" : "");
    g_xr.bytes = 0, g_xr.us = 0, g_xr.buffered = 0, g_xr.retried = 0, g_xr.layers = 0, g_xr.shared = 0;
}
