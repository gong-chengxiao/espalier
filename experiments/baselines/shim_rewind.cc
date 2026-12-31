// ctypes shim over the authors' Rewind-HNSW (github.com/uofc-dsil/rewind-hnsw, commit 534c588,
// header-only, unmodified). Compile against that repository's hnswlib/ with HNSW_MAX_VERSIONS >= the number of
// replayed versions and HNSW_ENABLE_METRICS=0, as the authors' benchmark driver does for timed runs.
//
// Replay follows the authors' driver (benchmark/shared/bench.cpp, RewindHNSW::build): one version at a time, its
// insertions first (on the build threads), then its deletions one by one, each call carrying the version number.
// A label is one lifetime interval of a chunk (elem); a chunk that disappears and returns gets a new label, matching the
// driver. The native API also supports a stable label across lifetimes.
//
// Memory: rw_alloc_bytes reports the index's own allocations, read from its data structures (level-0 block,
// upper-level lists, reverse-delta histories at their allocated capacities, element levels, locks, label map),
// with the visited-list pool separately as search scratch. The caller also records RSS growth as a cross-check.
#include <omp.h>
#include <atomic>
#include <thread>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <shared_mutex>
#include <vector>
#include "hnswlib/hnswlib.h"

typedef hnswlib::HierarchicalNSW<float> RW;

// Explicit-instantiation member-pointer accessor for the private VisitedListPool::pool ([temp.explicit]/12),
// read only to size the search scratch.
template <typename Tag, typename Tag::type Mp>
struct VlpAccess { friend typename Tag::type get_vlp(Tag) { return Mp; } };
struct VlpPoolTag { using type = std::deque<hnswlib::VisitedList*> hnswlib::VisitedListPool::*; };
typename VlpPoolTag::type get_vlp(VlpPoolTag);
template struct VlpAccess<VlpPoolTag, &hnswlib::VisitedListPool::pool>;

struct RH {
    int dim, nelem, nver;
    bool stable;
    hnswlib::L2Space* space;
    RW* idx;
    std::vector<int32_t> elem_to_gid;
};

template <typename UMap>
static int64_t umap_alloc_bytes(const UMap& m) {
    using NodeT = std::__detail::_Hash_node<
        typename UMap::value_type,
        std::__cache_default<typename UMap::key_type, typename UMap::hasher>::value>;
    int64_t bkt_b = (m.bucket_count() > 1) ? (int64_t)m.bucket_count() * (int64_t)sizeof(void*) : 0;
    return bkt_b + (int64_t)m.size() * (int64_t)sizeof(NodeT);
}

static int64_t history_bytes(const RW* x, const RW::HistoricalList* h) {
    if (!h) return 0;
    return (int64_t)sizeof(RW::HistoricalList) + (int64_t)h->capacity * (int64_t)h->offset_bytes +
           (int64_t)h->arena_capacity;
}

extern "C" {

// ops: >= 0 inserts elem ops[i]; < 0 deletes elem (-ops[i] - 1). ver_end[t] is one past the last op of version t.
// secs[0] = insertion seconds, secs[1] = deletion seconds.
void* rw_build_mode(const float* X, const int32_t* gid_of_elem, int nelem, const int64_t* ops, const int64_t* ver_end,
               int nver, int dim, int M, int efc, int threads, double* secs, int stable) {
    if (nver > HNSW_MAX_VERSIONS) {
        fprintf(stderr, "rw_build: %d versions exceed HNSW_MAX_VERSIONS %d\n", nver, (int)HNSW_MAX_VERSIONS);
        return nullptr;
    }
    RH* h = new RH();
    h->dim = dim; h->nelem = nelem; h->nver = nver;
    h->stable = stable;
    if (!stable) h->elem_to_gid.assign(gid_of_elem, gid_of_elem + nelem);
    h->elem_to_gid.shrink_to_fit();
    h->space = new hnswlib::L2Space(dim);
    h->idx = new RW(h->space, (size_t)nelem, (size_t)M, (size_t)efc, 100);
    double ti = 0, td = 0;
    int64_t first = 0;
    std::vector<int64_t> added, deleted;
    for (int t = 0; t < nver; t++) {
        int64_t end = ver_end[t];
        added.clear(); deleted.clear();
        for (int64_t i = first; i < end; i++) (ops[i] >= 0 ? added : deleted).push_back(ops[i] >= 0 ? ops[i] : -ops[i] - 1);
        auto t0 = std::chrono::steady_clock::now();
        auto label = [&](int64_t e) -> hnswlib::labeltype { return stable ? gid_of_elem[e] : e; };
        auto insert = [&](size_t i) {
            auto e = added[i];
            h->idx->addPoint(X + (size_t)gid_of_elem[e] * dim, label(e), false, (size_t)t);
        };
        // benchmark/shared/bench.cpp parallel_for dispatches one insertion per atomic increment.
        if (threads <= 1) {
            for (size_t i = 0; i < added.size(); ++i) insert(i);
        } else if (end > first) {
            std::atomic<size_t> next{0};
            std::vector<std::thread> workers;
            for (int w = 0; w < threads; ++w)
                workers.emplace_back([&]() {
                    for (size_t i; (i = next++) < added.size();) insert(i);
                });
            for (auto& worker : workers) worker.join();
        }
        auto t1 = std::chrono::steady_clock::now();
        for (int64_t e : deleted) h->idx->markDelete(label(e), (size_t)t);
        auto t2 = std::chrono::steady_clock::now();
        ti += std::chrono::duration<double>(t1 - t0).count();
        td += std::chrono::duration<double>(t2 - t1).count();
        first = end;
    }
    secs[0] = ti; secs[1] = td;
    return h;
}

void* rw_build(const float* X, const int32_t* gid, int n, const int64_t* ops, const int64_t* ends,
               int nv, int dim, int M, int efc, int threads, double* secs) {
    return rw_build_mode(X, gid, n, ops, ends, nv, dim, M, efc, threads, secs, 0);
}

static int64_t fixed_bytes() { return sizeof(RH) + sizeof(RW) + sizeof(hnswlib::L2Space); }

void rw_details(void* p, int64_t* out) {
    auto* x = ((RH*)p)->idx;
    out[0] = fixed_bytes();
    out[1] = umap_alloc_bytes(x->label_lookup_);
    out[2] = x->label_op_locks_.capacity() * sizeof(std::mutex);
    out[3] = x->link_list_locks_.capacity() * sizeof(std::shared_mutex);
    out[4] = ((RH*)p)->elem_to_gid.capacity() * sizeof(int32_t);
    out[5] = x->visited_list_pool_ ? ((*x->visited_list_pool_).*get_vlp(VlpPoolTag{})).size() : 0;
}

// out[0] level-0 block (nodes incl. vectors), out[1] upper-level lists + pointer array, out[2] reverse-delta
// histories (level 0 and upper, allocated capacity), out[3] element levels + locks + label map + elem->gid map,
// out[4] visited-list pool (search scratch), out[5] total of out[0..3], out[6] physical nodes, out[7] retained deltas.
void rw_alloc_bytes(void* p, int64_t* out) {
    RH* h = (RH*)p;
    RW* x = h->idx;
    size_t n = x->cur_element_count;
    int64_t lvl0 = (int64_t)x->max_elements_ * (int64_t)x->size_data_per_element_;
    int64_t upper = (int64_t)x->max_elements_ * (int64_t)sizeof(char*);
    int64_t hist = 0, deltas = 0;
    for (size_t i = 0; i < n; i++) {
        auto* h0 = x->get_historical_list((hnswlib::tableint)i);
        hist += history_bytes(x, h0);
        if (h0) deltas += h0->count;
        int L = x->element_levels_[i];
        if (L > 0) {
            upper += (int64_t)x->size_links_per_element_ * L + 1;
            for (int l = 1; l <= L; l++) {
                auto* hu = x->get_upper_historical_list((hnswlib::tableint)i, l);
                hist += history_bytes(x, hu);
                if (hu) deltas += hu->count;
            }
        }
    }
    int64_t meta = fixed_bytes() + (int64_t)x->element_levels_.capacity() * (int64_t)sizeof(int) +
                   (int64_t)x->link_list_locks_.capacity() * (int64_t)sizeof(std::shared_mutex) +
                   (int64_t)x->label_op_locks_.capacity() * (int64_t)sizeof(std::mutex) +
                   umap_alloc_bytes(x->label_lookup_) +
                   (int64_t)h->elem_to_gid.capacity() * (int64_t)sizeof(int32_t);
    int64_t scratch = 0;
    if (x->visited_list_pool_) {
        auto& pool = (*x->visited_list_pool_).*get_vlp(VlpPoolTag{});
        int64_t per = (int64_t)x->max_elements_ * (int64_t)sizeof(hnswlib::vl_type) + (int64_t)sizeof(hnswlib::VisitedList);
        // Include the libstdc++ deque blocks and map allocated for the retained pool.
        auto begin = pool.begin(), end = pool.end();
        auto blocks = end._M_node - begin._M_node + 1;
        scratch = sizeof(hnswlib::VisitedListPool) + (int64_t)pool.size() * per +
                  blocks * (begin._M_last - begin._M_first) * sizeof(hnswlib::VisitedList*);
        // At <=32 workers the initial deque map never grows (64 pointers per block).
        scratch += 8 * sizeof(void*);
    }
    out[0] = lvl0; out[1] = upper; out[2] = hist; out[3] = meta; out[4] = scratch;
    out[5] = lvl0 + upper + hist + meta; out[6] = (int64_t)n; out[7] = deltas;
}

// Search version t; returns global IDs (-1 when a result maps outside the elem table). qs = per-query seconds.
// status_bad counts queries whose version is no longer kept (must stay 0).
void rw_run_gid(void* p, const float* Q, int nq, int t, int ef, int k, int threads, int32_t* oi_gid, float* od,
                uint64_t* nd, double* qs, int64_t* status_bad) {
    RH* h = (RH*)p;
    const int32_t* e2g = h->elem_to_gid.data();
    int nelem = h->nelem;
    h->idx->setEf((size_t)ef);
    int64_t bad = 0;
    omp_set_num_threads(threads);
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : bad)
    for (int i = 0; i < nq; i++) {
        int32_t* row_i = oi_gid + (size_t)i * k;
        float* row_d = od + (size_t)i * k;
        for (int z = 0; z < k; ++z) { row_i[z] = -1; row_d[z] = 1e30f; }
        hnswlib::QueryStatus status;
        auto t0 = std::chrono::steady_clock::now();
        auto r = h->idx->searchKnnCloserFirst(Q + (size_t)i * h->dim, (size_t)k, &status, nullptr, (size_t)t);
        qs[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (status != hnswlib::QueryStatus::Ok) bad++;
        for (size_t j = 0; j < r.size() && (int)j < k; j++) {
            int64_t eid = (int64_t)r[j].second;
            row_i[j] = h->stable ? (int32_t)eid : ((eid >= 0 && eid < nelem) ? e2g[eid] : -1);
            row_d[j] = r[j].first;
        }
        nd[i] = UINT64_MAX;  // HNSW_ENABLE_METRICS=0 in timed builds, as in the authors' driver
    }
    *status_bad = bad;
}

// saveIndex reports no failed write, so the caller compares the file size with the returned one (0 on an exception).
int64_t rw_save(void* p, const char* path) {
    RH* h = (RH*)p;
    try { h->idx->saveIndex(path); return (int64_t)h->idx->indexFileSize(); }
    catch (const std::exception& e) { fprintf(stderr, "rw_save: %s\n", e.what()); return 0; }
}

void* rw_load(const char* path, const int32_t* gid_of_elem, int nelem, int nver, int dim) {
    RH* h = new RH();
    h->dim = dim; h->nelem = nelem; h->nver = nver;
    h->stable = false;
    h->elem_to_gid.assign(gid_of_elem, gid_of_elem + nelem);
    h->space = new hnswlib::L2Space(dim);
    try { h->idx = new RW(h->space, std::string(path)); return h; }
    catch (const std::exception& e) {
        fprintf(stderr, "rw_load: %s\n", e.what());
        delete h->space; delete h;
        return nullptr;
    }
}

void rw_free(void* p) {
    RH* h = (RH*)p;
    delete h->idx; delete h->space; delete h;
}
}
