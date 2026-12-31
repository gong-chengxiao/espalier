// ctypes shim over authors' Timestamp Graph (BUAA-BDA/TimestampGraph, ICDE 2025 TANNS).
// - Reports exact allocated index bytes (store incl. rebirth duplicates + vtmgr graph + lookup/locks + map)
// - Remaps elem_id -> global_id inside C++ and rejects invalid IDs (-1, never clips)
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <queue>
#include <mutex>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <stack>
#include <atomic>
#include <memory>
#include <algorithm>
#include <type_traits>
#define private public
#define protected public
#include <hnswlib/hnswlib.h>
#include "timestamp_graph.h"
#undef private
#undef protected
#include <omp.h>
#include <chrono>
#include <cstdint>

using namespace timestampgraph;
typedef TimestampGraphBase<float, tableint, NeighborTreeMgrWithPossibleNeighbors> TGC;
typedef TimestampGraphBase<float, size_t, NeighborsMgrWithPossibleNeighbors<size_t>> TGF;

struct TH {
    int variant, dim, nelem;
    hnswlib::L2Space* space;
    TGC* c;
    TGF* f;
    std::vector<int32_t> elem_to_gid;
};

// Exact compiler-sizeof libstdc++ unordered_map bytes using libstdc++'s own __cache_default & _Hash_node
// (libstdc++ stores bucket_count()==1 inline in _M_single_bucket inside sizeof(UMap))
template <typename UMap>
static int64_t exact_umap_alloc_bytes(const UMap& m) {
    using NodeT = std::__detail::_Hash_node<
        typename UMap::value_type,
        std::__cache_default<typename UMap::key_type, typename UMap::hasher>::value>;
    int64_t bkt_b = (m.bucket_count() > 1) ? (int64_t)m.bucket_count() * (int64_t)sizeof(void*) : 0;
    return bkt_b + (int64_t)m.size() * (int64_t)sizeof(NodeT);
}

// Standard ISO C++17 [temp.explicit]/12 member-pointer accessor for hnswlib::VisitedListPool
// (reads actual pool & numelements directly with compiler type-checking, zero mirror struct / UB)
template <typename Tag, typename Tag::type M>
struct VlpMemberAccess {
    friend typename Tag::type get_vlp_member(Tag) { return M; }
};
struct VlpPoolTag { using type = std::deque<hnswlib::VisitedList*> hnswlib::VisitedListPool::*; };
struct VlpNumTag  { using type = int hnswlib::VisitedListPool::*; };
typename VlpPoolTag::type get_vlp_member(VlpPoolTag);
typename VlpNumTag::type get_vlp_member(VlpNumTag);
template struct VlpMemberAccess<VlpPoolTag, &hnswlib::VisitedListPool::pool>;
template struct VlpMemberAccess<VlpNumTag,  &hnswlib::VisitedListPool::numelements>;

// Exact libstdc++ std::deque<T> heap backing storage (map array + allocated chunk buffers), without downcasting
//: the real deque converts to its protected _Deque_base inside a member of a class derived from
// std::deque (valid base conversion), and _M_impl is read through a typed pointer-to-member obtained with the same
// explicit-instantiation accessor as above.
template <typename T>
struct DequeInspector : public std::deque<T> {
    using Base = std::_Deque_base<T, std::allocator<T>>;
    using ImplPtr = typename Base::_Deque_impl Base::*;
    static const Base& as_base(const std::deque<T>& dq) { return static_cast<const Base&>(dq); }
};
struct DequeVlTag { using type = DequeInspector<hnswlib::VisitedList*>::ImplPtr; };
typename DequeVlTag::type get_vlp_member(DequeVlTag);
template struct VlpMemberAccess<DequeVlTag,
    &std::_Deque_base<hnswlib::VisitedList*, std::allocator<hnswlib::VisitedList*>>::_M_impl>;

static int64_t deque_vl_heap_bytes(const std::deque<hnswlib::VisitedList*>& dq) {
    using T = hnswlib::VisitedList*;
    const auto& impl = DequeInspector<T>::as_base(dq).*get_vlp_member(DequeVlTag{});
    if (!impl._M_map) return 0;
    int64_t map_b = (int64_t)impl._M_map_size * (int64_t)sizeof(T*);
    int64_t n_nodes = (int64_t)(impl._M_finish._M_node - impl._M_start._M_node) + 1;
    int64_t buf_b = n_nodes * (int64_t)std::__deque_buf_size(sizeof(T)) * (int64_t)sizeof(T);
    return map_b + buf_b;
}

static int64_t exact_neighbor_tree_heap_bytes(const NeighborTree& nt) {
    using NodeT = typename std::decay<decltype(nt.nodes_)>::type::value_type;
    using DeadPosT = typename std::decay<decltype(nt.dead_elements_pos_)>::type::value_type;
    int64_t b = (int64_t)nt.nodes_.capacity() * (int64_t)sizeof(NodeT);
    for (const auto& nd : nt.nodes_) {
        using DeadElemT = typename std::decay<decltype(nd.nodes_)>::type::value_type;
        b += (int64_t)nd.nodes_.capacity() * (int64_t)sizeof(DeadElemT);
    }
    b += (int64_t)nt.dead_elements_pos_.capacity() * (int64_t)sizeof(DeadPosT);
    b += exact_umap_alloc_bytes(nt.alive_elements_);
    return b;
}

template <typename NodeIdT>
static int64_t exact_possible_nbrs_heap_bytes(const PossibleNeighborsMgr<NodeIdT>& pm) {
    int64_t b = (int64_t)pm.possible_neighbors_size_.capacity() * (int64_t)sizeof(int)
              + (int64_t)pm.possible_neighbors_.capacity() * (int64_t)sizeof(std::vector<NodeIdT>);
    for (const auto& v : pm.possible_neighbors_) {
        b += (int64_t)v.capacity() * (int64_t)sizeof(NodeIdT);
    }
    return b;
}

static int64_t exact_vtmgr_heap_bytes(const NeighborTreeMgrWithPossibleNeighbors& mgr) {
    int64_t b = exact_umap_alloc_bytes(mgr.element_span_);
    b += (int64_t)mgr.element_levels_.capacity() * (int64_t)sizeof(linklistsizeint);
    b += (int64_t)mgr.max_elements_ * (int64_t)sizeof(NeighborTree);   // trees0_ array
    b += (int64_t)mgr.max_elements_ * (int64_t)sizeof(NeighborTree*);  // trees_ pointer array
    for (size_t i = 0; i < mgr.max_elements_; ++i) {
        if (mgr.element_levels_[i] >= 0) {
            b += exact_neighbor_tree_heap_bytes(mgr.trees0_[i]);
        }
        int lvl = (int)mgr.element_levels_[i];
        if (lvl > 0) {
            b += (int64_t)lvl * (int64_t)sizeof(NeighborTree);
            for (int j = 0; j < lvl; ++j) {
                b += exact_neighbor_tree_heap_bytes(mgr.trees_[i][j]);
            }
        }
    }
    b += exact_possible_nbrs_heap_bytes(mgr.backup_);
    return b;
}

static int64_t exact_vtmgr_heap_bytes(const NeighborsMgrWithPossibleNeighbors<size_t>& mgr) {
    using PairT = std::pair<size_t, std::vector<size_t>>;
    using OuterVecT = std::vector<std::vector<PairT>>;
    int64_t b = exact_umap_alloc_bytes(mgr.element_span_);
    b += (int64_t)mgr.element_levels_.capacity() * (int64_t)sizeof(linklistsizeint);
    b += (int64_t)mgr.max_elements_ * (int64_t)sizeof(OuterVecT);  // neighbors_history_ array
    for (size_t i = 0; i < mgr.max_elements_; ++i) {
        const auto& lvls = mgr.neighbors_history_[i];
        b += (int64_t)lvls.capacity() * (int64_t)sizeof(std::vector<PairT>);
        for (const auto& hist : lvls) {
            b += (int64_t)hist.capacity() * (int64_t)sizeof(PairT);
            for (const auto& pr : hist) {
                b += (int64_t)pr.second.capacity() * (int64_t)sizeof(size_t);
            }
        }
    }
    b += exact_possible_nbrs_heap_bytes(mgr.backup_);
    return b;
}

// out_6 = [store_b, graph_b, aux_b, map_b, retained_search_scratch_b, total_b]
template <typename TG>
static void measure_tanns_alloc(const TG* g, const std::vector<int32_t>& elem_to_gid, int64_t* out_6) {
    int64_t store_b = (int64_t)g->max_elements_ * (int64_t)g->size_element_;
    int64_t graph_b = exact_vtmgr_heap_bytes(g->vtmgr_);
    // Read VisitedListPool directly via typed member pointer (incl. std::deque backing map + chunk buffers)
    int64_t vlp_b = 0;
    if (g->visited_list_pool_) {
        const auto* vlp = g->visited_list_pool_.get();
        const auto& pool = vlp->*get_vlp_member(VlpPoolTag{});
        size_t n_pool = pool.size();
        int n_elems = vlp->*get_vlp_member(VlpNumTag{});
        vlp_b = (int64_t)n_pool * ((int64_t)n_elems * (int64_t)sizeof(hnswlib::vl_type)
                                   + (int64_t)sizeof(hnswlib::VisitedList))
              + deque_vl_heap_bytes(pool)
              + (int64_t)sizeof(hnswlib::VisitedListPool);
    }
    int64_t aux_b = exact_umap_alloc_bytes(g->label_lookup_)
                  + (int64_t)g->link_list_locks_.capacity() * (int64_t)sizeof(std::mutex)
                  + (int64_t)g->label_op_locks_.capacity() * (int64_t)sizeof(std::mutex)
                  + (int64_t)sizeof(TG);
    int64_t map_b = (int64_t)elem_to_gid.capacity() * (int64_t)sizeof(int32_t);
    out_6[0] = store_b;
    out_6[1] = graph_b;
    out_6[2] = aux_b;
    out_6[3] = map_b;
    out_6[4] = vlp_b;
    out_6[5] = store_b + graph_b + aux_b + map_b + vlp_b;
}

extern "C" {
void* tg_build(int variant, const float* X, const int32_t* gid_of_elem, int nelem, const int64_t* ops, int64_t nops,
               int dim, int M, int efc, double* secs, int64_t progress_every) {
    TH* h = new TH();
    h->variant = variant; h->dim = dim; h->nelem = nelem;
    h->elem_to_gid.assign(gid_of_elem, gid_of_elem + nelem);
    h->elem_to_gid.shrink_to_fit();
    h->space = new hnswlib::L2Space(dim);
    h->c = nullptr; h->f = nullptr;
    if (variant == 1) h->c = new TGC(h->space, nelem, M, M / 2, efc);
    else h->f = new TGF(h->space, nelem, M, M / 2, efc);
    double ti = 0, td = 0;
    for (int64_t i = 0; i < nops; i++) {
        auto t0 = std::chrono::steady_clock::now();
        if (ops[i] >= 0) {
            const float* x = X + (size_t)gid_of_elem[ops[i]] * dim;
            if (h->c) h->c->addPoint(x, (labeltype)ops[i], (timestamp_t)i);
            else h->f->addPoint(x, (labeltype)ops[i], (timestamp_t)i);
            ti += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } else {
            labeltype l = (labeltype)(-ops[i] - 1);
            if (h->c) h->c->markDelete(l, (timestamp_t)i);
            else h->f->markDelete(l, (timestamp_t)i);
            td += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        if (progress_every > 0 && (i + 1) % progress_every == 0) {
            fprintf(stderr, "tg_build %lld/%lld ins %.1fs del %.1fs\n", (long long)i + 1, (long long)nops, ti, td);
        }
    }
    secs[0] = ti; secs[1] = td;
    return h;
}

void tg_alloc_bytes(void* p, int64_t* out_6) {
    TH* h = (TH*)p;
    if (h->c) measure_tanns_alloc(h->c, h->elem_to_gid, out_6);
    else measure_tanns_alloc(h->f, h->elem_to_gid, out_6);
}

long long tg_graph_bytes(void* p) {
    TH* h = (TH*)p;
    return (long long)(h->c ? h->c->vtmgr_.memory_cost() : h->f->vtmgr_.memory_cost());
}

long long tg_store_bytes(void* p) {
    TH* h = (TH*)p;
    return (long long)(h->c ? h->c->max_elements_ * h->c->size_element_ : h->f->max_elements_ * h->f->size_element_);
}

// Search returning int32_t global IDs directly (zero Python remapping; rejects invalid IDs as -1)
void tg_run_gid(void* p, const float* Q, int nq, int64_t ts, int ef, int k, int threads,
                int32_t* oi_gid, float* od, uint64_t* nd, double* qs) {
    TH* h = (TH*)p;
    const int32_t* e2g = h->elem_to_gid.data();
    int nelem = h->nelem;
    omp_set_num_threads(threads);
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < nq; i++) {
        int32_t* row_i = oi_gid + (size_t)i * k;
        float* row_d = od + (size_t)i * k;
        for (int z = 0; z < k; ++z) { row_i[z] = -1; row_d[z] = 1e30f; }
        auto t0 = std::chrono::steady_clock::now();
        std::priority_queue<std::pair<float, labeltype>> r =
            h->c ? h->c->searchKnn(Q + (size_t)i * h->dim, k, (timestamp_t)ts, ef)
                 : h->f->searchKnn(Q + (size_t)i * h->dim, k, (timestamp_t)ts, ef);
        qs[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        while ((int)r.size() > k) r.pop();
        int j = (int)r.size() - 1;
        while (!r.empty()) {
            int64_t eid = (int64_t)r.top().second;
            row_i[j] = (eid >= 0 && eid < nelem) ? e2g[eid] : -1;
            row_d[j] = r.top().first;
            r.pop();
            --j;
        }
        // Upstream TANNS does not expose a distance-computation counter; signal unavailable via UINT64_MAX
        nd[i] = UINT64_MAX;
    }
}

void tg_free(void* p) {
    TH* h = (TH*)p;
    delete h->c; delete h->f; delete h->space; delete h;
}
}
