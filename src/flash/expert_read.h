#pragma once
// [q35-dio-load] A layer's routed-expert tensors for Worker::load_groups, read with direct I/O (layer_stage.h: O_DIRECT, on
// Windows FILE_FLAG_NO_BUFFERING) instead of through the file mapping. Only the experts of the groups this rank gathers
// are read (a group's gate / up rows and down columns are spread over its expert's whole range in each tensor), in runs
// of consecutive experts, by one reader thread per loading rank, in expert order while the rank gathers: a batch waits
// for its own experts only (wait). The bytes never pass through the page cache; the mapping's path read every expert
// of the layer on every rank through it (MADV_POPULATE_READ; on Windows PrefetchVirtualMemory and a touch of every
// page) and dropped it per layer afterwards (QE_LOAD_DROP), which does nothing on Windows: the files filled the standby
// list. The buffer (the loading thread's, grown to the largest layer's experts; plain host memory, the gather copies
// out of it on the CPU) goes with the load's other scratch (g_xr_buf.release()).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../layer_stage.h"

struct DioScratch {  // page-aligned host buffer for direct reads (freed after the load)
    char* p = nullptr;
    size_t n = 0;
    char* get(size_t b) {
        if (b > n) {
            release();
            if (posix_memalign((void**)&p, 4096, b) != 0 || !p) {
                p = nullptr;
                fprintf(stderr, "qflash: not enough host RAM: %.2f GB for the expert reads of one layer\n", b / 1e9);
                qe_load_oom_exit("not enough host RAM for the expert reads");
            }
            n = b;
        }
        return p;
    }
    void release() {
        if (p) free(p);
        p = nullptr;
        n = 0;
    }
};
inline thread_local DioScratch g_xr_buf;

// every rank's reads of this load: the start-up line (xr_summary)
inline std::atomic<unsigned long long> g_xr_bytes{0};
inline std::atomic<long long> g_xr_us{0};
inline std::atomic<int> g_xr_buffered{0}, g_xr_retried{0};

class ExpertRead {
public:
    ~ExpertRead() {  // (an exception in the gather: the reader stops after its current read)
        stop_ = true;
        finish();
    }
    // t[j] (nullptr: none): tensors of ne experts, stride[j] bytes each, expert e at e * stride[j]; experts: ascending,
    // each < ne. Plans the reads, then starts the reader
    void start(const SafeTensors& st, const TensorInfo* const* t, const size_t* stride, int nt, int ne, const std::vector<int>& experts) {
        if (experts.empty()) return;
        ne_ = ne;
        pos_.assign((size_t)nt * ne, ~(size_t)0);
        size_t at = 0;
        for (size_t i = 0; i < experts.size();) {
            size_t i1 = i + 1;  // a run: consecutive experts, at most kRun
            while (i1 < experts.size() && i1 - i < kRun && experts[i1] == experts[i1 - 1] + 1) i1++;
            const int e0 = experts[i], e1 = experts[i1 - 1] + 1;
            const size_t p0 = pieces_.size();
            for (int j = 0; j < nt; j++) {
                if (!t[j]) continue;
                CHECK(t[j]->nbytes >= (size_t)ne * stride[j], "load: an expert tensor of %zu bytes, %d x %zu expected", t[j]->nbytes, ne,
                      stride[j]);
                size_t off = 0;
                const std::string f = st.file_of(t[j]->data, &off);
                CHECK(!f.empty(), "load: an expert tensor outside the model files' mappings");
                Piece p;
                p.file = fd_of(f);
                const unsigned long long b = off + (unsigned long long)e0 * stride[j], e = off + (unsigned long long)e1 * stride[j];
                p.b = b / kAlign * kAlign;
                p.e = (e + kAlign - 1) / kAlign * kAlign;
                p.data_end = e;
                p.at = at;
                for (int x = e0; x < e1; x++) pos_[(size_t)j * ne + x] = at + (size_t)(off + (unsigned long long)x * stride[j] - p.b);
                at += (size_t)(p.e - p.b);
                pieces_.push_back(p);
            }
            CHECK(pieces_.size() > p0, "load: expert run without tensors");
            pieces_.back().last = e1 - 1;  // (the run is in once its last piece is)
            i = i1;
        }
        buf_ = g_xr_buf.get(at);
        th_ = std::thread([this] { run(); });
    }
    // every listed expert <= e is read
    void wait(int e) {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [&] { return ready_ >= e; });
    }
    // expert e's bytes of tensor j (a listed expert, read: after wait(e))
    const char* at(int j, int e) const { return buf_ + pos_[(size_t)j * ne_ + e]; }
    // joins the reader, closes the files, adds this layer to the totals
    void finish() {
        if (th_.joinable()) th_.join();
        for (auto& f : files_) {
            qe_close_direct(f.fd, f.fdb);
            if (!f.direct) g_xr_buffered = 1;
        }
        files_.clear();
        if (retried_) g_xr_retried = 1;
        g_xr_bytes += bytes_;
        g_xr_us += (long long)(secs_ * 1e6);
        bytes_ = 0;
        secs_ = 0;
    }

private:
    static constexpr size_t kAlign = 4096;
    static constexpr size_t kRun = 16;  // experts per run (Qwen4: 16 x 2.5 MB of INT4 rows)
    struct File { std::string path; int fd = -1, fdb = -1; bool direct = false; };
    struct Piece { int file = 0; unsigned long long b = 0, e = 0, data_end = 0; size_t at = 0; int last = -1; };

    int fd_of(const std::string& path) {
        for (size_t i = 0; i < files_.size(); i++)
            if (files_[i].path == path) return (int)i;
        File f;
        f.path = path;
        f.direct = qe_open_direct(path, &f.fd, &f.fdb);
        files_.push_back(f);
        return (int)files_.size() - 1;
    }
    void run() {
        for (const Piece& p : pieces_) {
            if (stop_) return;
            const File& f = files_[p.file];
            bytes_ += qe_read_file_range(f.fd, f.fdb, f.path, buf_ + p.at, p.b, p.e, p.data_end, &retried_, &secs_);
            if (p.last >= 0) {
                std::lock_guard<std::mutex> l(mu_);
                ready_ = p.last;
                cv_.notify_all();
            }
        }
    }

    int ne_ = 0;
    std::vector<size_t> pos_;  // [tensor][expert]: the expert's bytes in buf_
    std::vector<Piece> pieces_;
    std::vector<File> files_;
    char* buf_ = nullptr;
    std::atomic<bool> stop_{false};
    bool retried_ = false;
    size_t bytes_ = 0;
    double secs_ = 0;
    int ready_ = -1;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread th_;
};

// the start-up line of the expert reads (after every load)
inline void xr_summary(const char* tag) {
    const double gb = g_xr_bytes.load() / 1e9, s = g_xr_us.load() / 1e6;
    if (gb <= 0) return;
    fprintf(stderr, "%s expert weights: %.1f GB read %s, %.1f s of reads over the loading ranks (%.2f GB/s per reader)%s\n", tag, gb,
            g_xr_buffered.load() ? "buffered (a model file refused direct I/O)" : "with direct I/O (no page cache)", s,
            s > 0 ? gb / s : 0.0, g_xr_retried.load() ? " (some reads retried buffered)" : "");
    g_xr_bytes = 0, g_xr_us = 0, g_xr_buffered = 0, g_xr_retried = 0;  // (a later load in this process counts from zero)
}
