#pragma once
// [q27-dio-load] The 27B's layer weights are read from model.safetensors with direct I/O through the load's file cache
// (file_cache.h: no page cache, one read per layer for all the cards) into pinned buffers the cards copy out of by DMA;
// the next layer is read while the cards copy the current one. A card runs at most QE_LOAD_CACHE_LAYERS (default 2)
// layers ahead of the layers every card is done with (it waits for the slowest card there, as the former 2-slot ring
// did): the pinned buffers stay at that many layers of the largest layer's size. The approach of llama.cpp's direct-I/O load
// (llama-model-loader.cpp load_all_data: pinned staging buffers reused once their uploads are done). Nothing has to be
// dropped from the page cache after the load (the former QE_LOAD_DROP of the 27B, a no-op on Windows).
// The tensors outside the layers (embeddings, lm_head, the final norm, the MTP head) keep their file mapping until the end
// of the load ([q27-unmap]: Engine::Engine closes the mappings).
#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "common.h"
#include "file_cache.h"
#include "safetensors.h"

class LayerStage {
public:
    // st: the index of the file at `path` (the tensors' file offsets come from st.file_of); prefix(i): layer i's tensor
    // name prefix; loaders: the cards, each calls wait(i) then done(i) for every layer in order
    void begin(const SafeTensors& st, const std::string& path, int layers, int loaders, const std::function<std::string(int)>& prefix) {
        CHECK(layers > 0 && loaders > 0, "layer stage: %d layers, %d loaders", layers, loaders);
        loaders_ = loaders;
        ls_.clear();
        ls_.resize(layers);
        size_t cap = 0;
        for (int i = 0; i < layers; i++) {
            Layer& L = ls_[i];
            FcPlan& P = L.plan;
            const int file = P.file_of(path);
            std::vector<FcPlan::Range> spans;  // (the tensors' aligned spans, merged into regions below)
            for (auto& [name, t] : st.with_prefix(prefix(i))) {
                if (!t.nbytes) continue;
                size_t off = 0;
                const std::string f = st.file_of(t.data, &off);
                CHECK(f == path, "layer stage: %s is not in %s", name.c_str(), path.c_str());
                L.tensors.push_back({name, t, off});
                spans.push_back({0, off / kAlign * kAlign, (off + t.nbytes + kAlign - 1) / kAlign * kAlign});
            }
            CHECK(!L.tensors.empty(), "layer stage: no tensors of layer %d", i);
            L.key = L.tensors.front().info.data;
            std::sort(spans.begin(), spans.end(), [](const FcPlan::Range& a, const FcPlan::Range& b) { return a.b < b.b; });
            for (auto& s : spans)  // (a layer's tensors are mostly adjacent in the file)
                if (!P.regions.empty() && s.b <= P.regions.back().a1) P.regions.back().a1 = std::max(P.regions.back().a1, s.e);
                else P.regions.push_back({file, s.b, s.e, 0});
            std::vector<FcPlan::Range> item;
            for (auto& t : L.tensors) {
                const int r = region_of(P, t.off);
                FcPlan::Region& R = P.regions[r];
                R.end = std::max(R.end, (unsigned long long)(t.off + t.info.nbytes));
                item.push_back({r, t.off, t.off + t.info.nbytes});
                L.region.push_back(r);
            }
            P.items.push_back(item);
            size_t bytes = 0;
            for (auto& R : P.regions) bytes += (size_t)(R.a1 - R.a0);
            cap = std::max(cap, bytes);
        }
        for (auto& L : ls_) L.plan.min_buffer = cap;  // (every layer's buffer fits any layer: a freed one serves the next)
        ahead_ = std::max(1, env_int("QE_LOAD_CACHE_LAYERS", 2));
        freed_ = 0;
        on_ = true;
        prefetch(0);
    }
    bool on() const { return on_; }
    // layer i's tensors, read (blocks until they are); valid until every card's done(i)
    const SafeTensors& wait(int i) {
        Layer& L = ls_[i];
        {
            std::unique_lock<std::mutex> l(mu_);
            cv_.wait(l, [&] { return i < freed_ + ahead_; });  // (the slowest card is not too far behind)
            if (!L.h) {
                L.h = cache_.get(L.key, [&] { return L.plan; }, {0}, 1);
                L.view = std::make_unique<SafeTensors>();
                for (size_t k = 0; k < L.tensors.size(); k++) {
                    TensorInfo ti = L.tensors[k].info;
                    ti.data = L.h->at(L.region[k], L.tensors[k].off);
                    L.view->put(L.tensors[k].name, ti);
                }
            }
        }
        L.h->wait(0);
        prefetch(i + 1);  // (read while the cards copy this one; after it, so the reads stay in order)
        return *L.view;
    }
    // this card's copies out of layer i are complete (the caller synchronized its device)
    void done(int i) {
        Layer& L = ls_[i];
        FileCache::Hold h;  // (released after the lock: the last card's release lets the layer go, its buffer serves a later one)
        std::unique_ptr<SafeTensors> v;
        std::lock_guard<std::mutex> l(mu_);
        if (++L.done < loaders_) return;
        h = std::move(L.h);
        v = std::move(L.view);
        while (freed_ < (int)ls_.size() && ls_[freed_].done >= loaders_) freed_++;
        cv_.notify_all();
    }
    // the cache emptied (its buffers freed), one log line
    void end() {
        if (!on_) return;
        {
            std::lock_guard<std::mutex> l(mu_);
            for (auto& L : ls_) L.h.release(), L.view.reset();
        }
        cache_.clear();
        printf("load: layer weights %s\n", fc_summary(cache_.stats, "layer").c_str());
        fflush(stdout);
        ls_.clear();
        on_ = false;
    }

private:
    static constexpr size_t kAlign = 4096;
    struct Tensor { std::string name; TensorInfo info; size_t off; };
    struct Layer {
        const void* key = nullptr;
        FcPlan plan;
        std::vector<Tensor> tensors;
        std::vector<int> region;  // each tensor's region
        FileCache::Hold h;
        std::unique_ptr<SafeTensors> view;
        int done = 0;
    };
    static int region_of(const FcPlan& P, unsigned long long off) {
        for (int r = 0; r < (int)P.regions.size(); r++)
            if (off >= P.regions[r].a0 && off < P.regions[r].a1) return r;
        CHECK(false, "layer stage: offset %llu outside the layer's regions", off);
        return -1;
    }
    // (within the lead only: a layer past it waits for its card's wait(), the pinned buffers stay bounded)
    void prefetch(int i) {
        if (i < 0 || i >= (int)ls_.size()) return;
        {
            std::lock_guard<std::mutex> l(mu_);
            if (i >= freed_ + ahead_) return;
        }
        Layer& L = ls_[i];
        cache_.prefetch(L.key, [&] { return L.plan; }, {0});
    }

    FileCache cache_{true, nullptr, 64};  // (the lead bounds the layers: this cap never binds)
    int loaders_ = 0, ahead_ = 2, freed_ = 0;
    std::condition_variable cv_;
    bool on_ = false;
    std::vector<Layer> ls_;
    std::mutex mu_;
};
