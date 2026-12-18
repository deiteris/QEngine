#pragma once
// [q27-dio-load] The 27B's layer weights are read from model.safetensors with direct I/O (O_DIRECT; on Windows
// FILE_FLAG_NO_BUFFERING, compat/win) into a ring of pinned staging buffers, one layer at a time, by one reader thread,
// while the cards copy the previous layer out of its buffer (DMA from pinned memory) and repack it. The approach of
// llama.cpp's direct-I/O load (llama-model-loader.cpp load_all_data: pinned staging buffers reused once their uploads
// are done). The layers never pass through the page cache, so nothing has to be dropped after the load (the former
// QE_LOAD_DROP of the 27B, which was a no-op on Windows), and each layer is read from the disk once for all cards.
// The tensors outside the layers (embeddings, lm_head, the final norm, the MTP head) keep their file mapping until the end
// of the load ([q27-unmap]: Engine::Engine closes the mappings).
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include "common.h"
#include "host_mem.h"
#include "safetensors.h"

// [q27-dio-load] path opened for qe_read_file_range: *fd direct (O_DIRECT; on Windows FILE_FLAG_NO_BUFFERING, compat/win)
// where the volume allows it, else the buffered *fdb (then *fd == *fdb). Returns whether *fd is direct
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

// [q27-dio-load] file [b, e) into dst with fd (direct I/O: b, e and dst 4 KB-aligned), in 64 MiB reads; a read the volume
// refuses on fd is retried on fdb (buffered; fd == fdb: none). Bytes past data_end may be missing (the file ends inside the
// last aligned unit): zeroed. Returns the bytes read; *secs += the time in reads, *retried set on a buffered retry
inline size_t qe_read_file_range(int fd, int fdb, const std::string& path, char* dst, unsigned long long b, unsigned long long e,
                                 unsigned long long data_end, bool* retried, double* secs) {
    constexpr size_t kChunk = (size_t)64 << 20;  // (llama.cpp: "works well for NVMe")
    const size_t len = (size_t)(e - b);
    size_t got_all = 0;
    for (size_t o = 0; o < len;) {
        const size_t n = std::min(len - o, kChunk);
        const auto t0 = std::chrono::steady_clock::now();
        ssize_t got = ::pread(fd, dst + o, n, (off_t)(b + o));
        *secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (got < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        if (got < 0 && fd != fdb) {  // (a direct read the volume refused: the buffered descriptor, as the disk tier's retry)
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
        // the tensors' bytes are in: the rest of the 4 KB unit is padding (a short read ends at the end of the file, and an
        // unbuffered Windows handle refuses the misaligned read that would follow with EINVAL)
        if (b + o >= data_end) {
            memset(dst + o, 0, len - o);
            break;
        }
    }
    return got_all;
}

class LayerStage {
public:
    // st: the index of the file at `path` (the tensors' file offsets come from st.file_of); prefix(i): layer i's tensor
    // name prefix; loaders: the cards, each calls wait(i) then done(i) for every layer in order
    void begin(const SafeTensors& st, const std::string& path, int layers, int loaders,
               const std::function<std::string(int)>& prefix) {
        CHECK(layers > 0 && loaders > 0, "layer stage: %d layers, %d loaders", layers, loaders);
        path_ = path;
        loaders_ = loaders;
        plans_.assign(layers, {});
        size_t cap = 0, tot = 0;
        for (int i = 0; i < layers; i++) {
            Plan& P = plans_[i];
            for (auto& [name, t] : st.with_prefix(prefix(i))) {
                if (!t.nbytes) continue;
                size_t off = 0;
                const std::string f = st.file_of(t.data, &off);
                CHECK(f == path, "layer stage: %s is not in %s", name.c_str(), path.c_str());
                P.tensors.push_back({name, t, off});
                P.ranges.push_back({off / kAlign * kAlign, (off + t.nbytes + kAlign - 1) / kAlign * kAlign, 0});
                P.data_end = std::max(P.data_end, (unsigned long long)(off + t.nbytes));
            }
            std::sort(P.ranges.begin(), P.ranges.end(), [](const Range& a, const Range& b) { return a.b < b.b; });
            std::vector<Range> mg;  // merged (a layer's tensors are mostly adjacent in the file)
            for (auto& r : P.ranges)
                if (!mg.empty() && r.b <= mg.back().e) mg.back().e = std::max(mg.back().e, r.e);
                else mg.push_back(r);
            size_t at = 0;
            for (auto& r : mg) r.at = at, at += (size_t)(r.e - r.b);
            P.ranges = std::move(mg);
            P.bytes = at;
            cap = std::max(cap, at);
            for (auto& t : P.tensors) tot += t.info.nbytes;
        }
        cap_ = cap;
        bytes_ = tot;
        for (int s = 0; s < kSlots; s++) {
            if (cudaHostAlloc((void**)&buf_[s], cap, cudaHostAllocPortable) != cudaSuccess) {
                (void)cudaGetLastError();
                fprintf(stderr, "qengine: not enough host RAM: %d x %.0f MB of pinned staging for the layer weights.%s\n", kSlots,
                        cap / 1e6, qe_hostmem::shortage_hint().c_str());
                qe_load_oom_exit("not enough host RAM for the load's staging buffers");
            }
        }
        direct_ = qe_open_direct(path, &fd_, &fdb_);
        done_.assign(layers, 0);
        staged_ = 0;
        th_ = std::thread([this] { run(); });
    }
    bool on() const { return th_.joinable(); }
    // layer i's tensors, staged (blocks until the reader has read them); valid until this card's done(i)
    const SafeTensors& wait(int i) {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [&] { return staged_ > i; });
        return *views_[i % kSlots];
    }
    // this card's copies out of layer i's buffer are complete (the caller synchronized its device)
    void done(int i) {
        std::lock_guard<std::mutex> l(mu_);
        if (++done_[i] == loaders_) cv_.notify_all();
    }
    // joins the reader, frees the buffers, one log line
    void end() {
        if (!th_.joinable()) return;
        th_.join();
        for (int s = 0; s < kSlots; s++) {
            views_[s].reset();
            if (buf_[s]) cudaFreeHost(buf_[s]);
            buf_[s] = nullptr;
        }
        qe_close_direct(fd_, fdb_);
        fd_ = fdb_ = -1;
        printf("load: layer weights %.1f GB read %s, %.1f s of reads (%.2f GB/s, %d x %.0f MB pinned staging)%s\n", bytes_ / 1e9,
               direct_ ? "with direct I/O (no page cache)" : "buffered (the file refused direct I/O)", read_s_,
               read_s_ > 0 ? read_bytes_ / 1e9 / read_s_ : 0.0, kSlots, cap_ / 1e6,
               retried_ ? " (some reads retried buffered)" : "");
        fflush(stdout);
    }

private:
    static constexpr size_t kAlign = 4096;
    static constexpr int kSlots = 2;
    struct Range { unsigned long long b, e; size_t at; };  // file [b, e) at buffer offset `at`
    struct Tensor { std::string name; TensorInfo info; size_t off; };
    struct Plan {
        std::vector<Tensor> tensors;
        std::vector<Range> ranges;
        size_t bytes = 0;
        unsigned long long data_end = 0;  // the end of the last tensor's bytes (an aligned range may run past the file end)
    };

    void run() {
        for (int i = 0; i < (int)plans_.size(); i++) {
            const int s = i % kSlots;
            if (i >= kSlots) {  // the slot's previous layer: every card done with it
                std::unique_lock<std::mutex> l(mu_);
                cv_.wait(l, [&] { return done_[i - kSlots] >= loaders_; });
            }
            const Plan& P = plans_[i];
            for (auto& r : P.ranges) read_range(r, buf_[s] + r.at, P.data_end);
            auto v = std::make_unique<SafeTensors>();
            for (auto& t : P.tensors) {
                // the merged range that holds the tensor (sorted by file offset)
                auto it = std::upper_bound(P.ranges.begin(), P.ranges.end(), (unsigned long long)t.off,
                                           [](unsigned long long o, const Range& r) { return o < r.b; });
                CHECK(it != P.ranges.begin(), "layer stage: no range for %s", t.name.c_str());
                --it;
                TensorInfo ti = t.info;
                ti.data = buf_[s] + it->at + (size_t)(t.off - it->b);
                v->put(t.name, ti);
            }
            std::lock_guard<std::mutex> l(mu_);
            views_[s] = std::move(v);
            staged_ = i + 1;
            cv_.notify_all();
        }
    }
    void read_range(const Range& r, char* dst, unsigned long long data_end) {
        read_bytes_ += qe_read_file_range(fd_, fdb_, path_, dst, r.b, r.e, data_end, &retried_, &read_s_);
    }

    std::string path_;
    int loaders_ = 0, fd_ = -1, fdb_ = -1;
    bool direct_ = false, retried_ = false;
    std::vector<Plan> plans_;
    char* buf_[kSlots] = {};
    std::unique_ptr<SafeTensors> views_[kSlots];
    size_t cap_ = 0, bytes_ = 0, read_bytes_ = 0;
    double read_s_ = 0;
    std::vector<int> done_;
    int staged_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread th_;
};
