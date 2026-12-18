#pragma once
// [q35-dio-load] A layer's routed-expert tensors for Worker::load_groups, read with direct I/O through the load's file
// cache (../file_cache.h) instead of the file mapping, once for every card that loads the layer.
//
// The cards' expert groups interleave (make_plan: consecutive groups of an expert on different cards), so each card needs a
// part of nearly every expert, and an expert's down-projection rows hold every group's columns: read per card, a TP2 load
// read the layer twice (measured: 34.1 GB vs 17.0 GB on one card). The layer is one cache entry (a region per tensor,
// laid out as the file; the items are the experts): each card asks for the experts it gathers, those nobody asked for yet
// are read once, and a card waits only for the experts of its own batch, never for another card. An entry goes once every
// card of the plan is done with it (a card with no routed expert of the layer to gather counts as done); the least recently
// used ones nobody holds go when host memory runs short or FLASH_LOAD_CACHE_LAYERS (default 16) are cached.
// The bytes never pass through the page cache; the mapping's path read every expert on every card through it
// (MADV_POPULATE_READ; on Windows PrefetchVirtualMemory and a touch of every page) and dropped it per layer afterwards
// (QE_LOAD_DROP), which does nothing on Windows: the files filled the standby list.
#include <string>
#include <utility>
#include <vector>

#include "../file_cache.h"
#include "../safetensors.h"

class ExpertCache {
public:
    // a card's hold on one layer's experts
    class Hold {
    public:
        Hold() = default;
        explicit operator bool() const { return (bool)h_; }
        // queues the experts of ex (ascending) nobody asked for yet
        void ask(const std::vector<int>& ex) { h_->ask(ex); }
        // expert e (asked for) is read
        void wait(int e) { h_->wait(e); }
        // expert e's bytes of tensor j (after wait(e))
        const char* at(int j, int e) const { return h_->at(reg_[j], off_[j] + (unsigned long long)e * stride_[j]); }
        void release() { h_.release(); }

    private:
        friend class ExpertCache;
        FileCache::Hold h_;
        int reg_[8] = {};
        unsigned long long off_[8] = {};
        size_t stride_[8] = {};
    };
    // t[j] (nullptr: none): the layer's tensors of ne experts, stride[j] bytes each (expert e at e * stride[j]); ex: the
    // experts this card gathers; users: the cards of the plan that load this layer
    Hold get(const SafeTensors& st, const TensorInfo* const* t, const size_t* stride, int nt, int ne, const std::vector<int>& ex,
             int users) {
        CHECK(nt <= 8, "load: %d expert tensors", nt);
        Hold h;
        std::vector<std::string> paths;
        for (int j = 0, r = 0; j < nt; j++) {
            if (!t[j]) continue;
            CHECK(t[j]->nbytes >= (size_t)ne * stride[j], "load: an expert tensor of %zu bytes, %d x %zu expected", t[j]->nbytes, ne,
                  stride[j]);
            size_t off = 0;
            paths.push_back(st.file_of(t[j]->data, &off));
            CHECK(!paths.back().empty(), "load: an expert tensor outside the model files' mappings");
            h.reg_[j] = r++;
            h.off_[j] = off;
            h.stride_[j] = stride[j];
        }
        auto plan = [&] {
            FcPlan P;
            for (int j = 0, k = 0; j < nt; j++) {
                if (!t[j]) continue;
                const unsigned long long off = h.off_[j], end = off + (unsigned long long)ne * stride[j];
                P.regions.push_back({P.file_of(paths[k++]), off / kAlign * kAlign, (end + kAlign - 1) / kAlign * kAlign, end});
            }
            P.items.resize(ne);
            for (int e = 0; e < ne; e++)
                for (int j = 0; j < nt; j++)
                    if (t[j]) {
                        const unsigned long long b = h.off_[j] + (unsigned long long)e * stride[j];
                        P.items[e].push_back({h.reg_[j], b, b + stride[j]});
                    }
            return P;
        };
        h.h_ = fc_.get(t[0]->data, plan, ex, users);
        return h;
    }
    // a card of the plan with no routed expert of the layer (its tensor t0 mapped there) to gather: done with it
    void skip(const void* t0, int users) { fc_.skip(t0, users); }
    FileCache fc_{false, "FLASH_LOAD_CACHE_LAYERS", 16};

private:
    static constexpr size_t kAlign = 4096;
};
inline ExpertCache g_xr_cache;

// the start-up line of the expert reads (after every load: the cache emptied, its buffers freed)
inline void xr_summary(const char* tag) {
    g_xr_cache.fc_.clear();
    const bool any = g_xr_cache.fc_.stats.bytes.load() > 0;
    const std::string s = fc_summary(g_xr_cache.fc_.stats, "layer");  // (also restarts the counters)
    if (any) fprintf(stderr, "%s expert weights: %s\n", tag, s.c_str());
}
