// HNSW base of Espalier: construction through hnswlib with deterministic levels, a flat graph over a shared vector store,
// incremental insertion into that graph, memory accounting, and graph files.
// Disable hnswlib's optional speculative reads during construction. This
// does not change Espalier's SIMD distances or bounded search prefetch.
#ifndef HNSWLIB_USE_PREFETCH
#define HNSWLIB_USE_PREFETCH 0
#endif
#include "hnswlib/hnswlib.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <omp.h>
#include <queue>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

// Per-instance padded atomic distance counter
constexpr int MAX_COUNT_SLOTS = 256;

struct alignas(64) PaddedCounter {
    std::atomic<uint64_t> count{0};
};

struct CountingParam {
    size_t dim;  // must stay the first field, hnswlib reads the dimension through this address
    PaddedCounter slots[MAX_COUNT_SLOTS];
};

inline size_t current_thread_slot() {
    thread_local size_t slot = std::hash<std::thread::id>{}(std::this_thread::get_id()) & (MAX_COUNT_SLOTS - 1);
    return slot;
}

static float CountingL2SqrAVX512(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    auto* cp = const_cast<CountingParam*>(static_cast<const CountingParam*>(qty_ptr));
    cp->slots[current_thread_slot()].count.fetch_add(1, std::memory_order_relaxed);
    return hnswlib::L2SqrSIMD16ExtAVX512(pVect1v, pVect2v, &cp->dim);
}

static float CountingL2SqrScalar(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    auto* cp = const_cast<CountingParam*>(static_cast<const CountingParam*>(qty_ptr));
    cp->slots[current_thread_slot()].count.fetch_add(1, std::memory_order_relaxed);
    size_t qty = cp->dim;
    const float* p1 = (const float*)pVect1v;
    const float* p2 = (const float*)pVect2v;
    float res = 0.0f;
    for (size_t i = 0; i < qty; ++i) {
        float t = p1[i] - p2[i];
        res += t * t;
    }
    return res;
}

class CountingL2Space : public hnswlib::SpaceInterface<float> {
    hnswlib::DISTFUNC<float> fstdistfunc_;
    size_t data_size_;
    CountingParam param_;

public:
    explicit CountingL2Space(size_t dim) : data_size_(dim * sizeof(float)) {
        param_.dim = dim;
        reset_count();
        fstdistfunc_ = ((dim & 15) == 0) ? CountingL2SqrAVX512 : CountingL2SqrScalar;
    }
    void reset_count() {
        for (int i = 0; i < MAX_COUNT_SLOTS; ++i) {
            param_.slots[i].count.store(0, std::memory_order_relaxed);
        }
    }
    uint64_t read_count() const {
        uint64_t tot = 0;
        for (int i = 0; i < MAX_COUNT_SLOTS; ++i) {
            tot += param_.slots[i].count.load(std::memory_order_relaxed);
        }
        return tot;
    }
    size_t get_data_size() override { return data_size_; }
    hnswlib::DISTFUNC<float> get_dist_func() override { return fstdistfunc_; }
    void* get_dist_func_param() override { return &param_; }
};

inline float l2_sq(const float* __restrict__ a, const float* __restrict__ b, int dim, uint64_t& cnt) {
    ++cnt;
    if ((dim & 15) == 0) {
        size_t d = (size_t)dim;
        return hnswlib::L2SqrSIMD16ExtAVX512(a, b, &d);
    }
    float res = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float t = a[i] - b[i];
        res += t * t;
    }
    return res;
}

// Thread-safe deterministic exponential level assignment: the level of a vector depends only on its id
inline int deterministic_hnsw_level(uint64_t label, uint64_t seed, double mult) {
    uint64_t z = label + seed + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    double u = (double)((z >> 11) + 1ULL) / (double)((1ULL << 53) + 1ULL);
    return (int)(-std::log(u) * mult);
}

// Subclass of hnswlib::HierarchicalNSW<float> that adds a race-free deterministic-level addPointSafe
// addPointSafe is adapted from HierarchicalNSW::addPoint in hnswlib (https://github.com/nmslib/hnswlib, Apache License 2.0).
// Changes: the level is computed from the id, and the paths for replacing elements and for a given level are gone.
class SafeAlg : public hnswlib::HierarchicalNSW<float> {
public:
    uint64_t level_seed_ = 100ULL;

    SafeAlg(hnswlib::SpaceInterface<float>* s, size_t max_elements, size_t M = 16,
            size_t ef_construction = 200, size_t random_seed = 100, bool allow_replace_deleted = false)
        : hnswlib::HierarchicalNSW<float>(s, max_elements, M, ef_construction, random_seed, allow_replace_deleted),
          level_seed_((uint64_t)random_seed) {}

    SafeAlg(hnswlib::SpaceInterface<float>* s, const std::string& location, bool nmslib = false,
            size_t max_elements = 0, bool allow_replace_deleted = false)
        : hnswlib::HierarchicalNSW<float>(s, location, nmslib, max_elements, allow_replace_deleted),
          level_seed_(100ULL) {}

    void addPointSafe(const void* data_point, hnswlib::labeltype label) {
        hnswlib::tableint cur_c = 0;
        {
            std::unique_lock<std::mutex> lock_table(label_lookup_lock);
            auto search = label_lookup_.find(label);
            if (search != label_lookup_.end()) {
                hnswlib::tableint existingInternalId = search->second;
                lock_table.unlock();
                if (isMarkedDeleted(existingInternalId)) {
                    unmarkDelete(label);
                }
                auto st_up = updatePoint(data_point, existingInternalId, 1.0f);
                (void)st_up;
                return;
            }
            if (cur_element_count >= max_elements_) {
                throw std::runtime_error("The number of elements exceeds the specified limit");
            }
            cur_c = cur_element_count;
            cur_element_count++;
            label_lookup_[label] = cur_c;
        }

        std::unique_lock<std::mutex> lock_el(link_list_locks_[cur_c]);
        int curlevel = deterministic_hnsw_level((uint64_t)label, level_seed_, mult_);
        element_levels_[cur_c] = curlevel;

        std::unique_lock<std::mutex> templock(global);
        int maxlevelcopy = maxlevel_;
        hnswlib::tableint currObj = enterpoint_node_;
        hnswlib::tableint enterpoint_copy = enterpoint_node_;
        if (curlevel <= maxlevelcopy) templock.unlock();

        std::memset(data_level0_memory_ + cur_c * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);
        setExternalLabel(cur_c, label);
        std::memcpy(getDataByInternalId(cur_c), data_point, data_size_);

        if (curlevel) {
            linkLists_[cur_c] = (char*)std::malloc(size_links_per_element_ * curlevel + 1);
            if (linkLists_[cur_c] == nullptr) {
                throw std::runtime_error("Not enough memory: addPointSafe failed to allocate linklist");
            }
            std::memset(linkLists_[cur_c], 0, size_links_per_element_ * curlevel + 1);
        }

        if ((signed)currObj != -1) {
            if (curlevel < maxlevelcopy) {
                float curdist = fstdistfunc_(data_point, getDataByInternalId(currObj), dist_func_param_);
                for (int level = maxlevelcopy; level > curlevel; level--) {
                    bool changed = true;
                    while (changed) {
                        changed = false;
                        std::unique_lock<std::mutex> lock(link_list_locks_[currObj]);
                        unsigned int* data = get_linklist(currObj, level);
                        int size = getListCount(data);
                        hnswlib::tableint* datal = (hnswlib::tableint*)(data + 1);
                        for (int i = 0; i < size; i++) {
                            hnswlib::tableint cand = datal[i];
                            float d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                            if (d < curdist) {
                                curdist = d;
                                currObj = cand;
                                changed = true;
                            }
                        }
                    }
                }
            }
            bool epDeleted = isMarkedDeleted(enterpoint_copy);
            for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
                auto top_candidates = searchBaseLayer(currObj, data_point, level);
                if (epDeleted) {
                    top_candidates.emplace(
                        fstdistfunc_(data_point, getDataByInternalId(enterpoint_copy), dist_func_param_),
                        enterpoint_copy);
                    if (top_candidates.size() > ef_construction_) top_candidates.pop();
                }
                auto st = mutuallyConnectNewElement(data_point, cur_c, top_candidates, level, false);
                currObj = st.value();
            }
        } else {
            enterpoint_node_ = 0;
            maxlevel_ = curlevel;
        }
        if (curlevel > maxlevelcopy) {
            enterpoint_node_ = cur_c;
            maxlevel_ = curlevel;
        }
    }
};

struct Graph {
    int n = 0, dim = 0, M0 = 32, max_level = 0;
    int32_t enterpoint = 0;
    std::vector<int32_t> levels, adj0, deg0, gid;
    std::vector<uint8_t> deleted;
    // Flat CSR upper-level adjacency (levels >= 1):
    //   Node i has levels[i] upper lists at list indices [upper_node_off[i], upper_node_off[i + 1]).
    //   List k (for node i, level lv in 1..levels[i], k = upper_node_off[i] + lv - 1)
    //   has neighbors upper_adj[upper_list_off[k] .. upper_list_off[k + 1]).
    std::vector<int32_t> upper_node_off;  // size = n + 1
    std::vector<int32_t> upper_list_off;  // size = total_upper_lists + 1
    std::vector<int32_t> upper_adj;       // size = total_upper_edges

    void shrink_exact() {
        levels.shrink_to_fit();
        adj0.shrink_to_fit();
        deg0.shrink_to_fit();
        gid.shrink_to_fit();
        deleted.shrink_to_fit();
        upper_node_off.shrink_to_fit();
        upper_list_off.shrink_to_fit();
        upper_adj.shrink_to_fit();
    }

    // Allocated bytes by component:
    //   level0_bytes   = deg0.capacity()*4 + adj0.capacity()*4
    //   upper_bytes    = (upper_node_off.capacity() + upper_list_off.capacity() + upper_adj.capacity())*4
    //   node_meta_bytes= gid.capacity()*4 + levels.capacity()*4 + deleted.capacity()*1
    //   fixed_bytes    = sizeof(Graph) (enterpoint, scalar state, std::vector container headers)
    void memory_parts(int64_t& level0_b, int64_t& upper_b, int64_t& node_meta_b, int64_t& fixed_b) const {
        level0_b = (int64_t)deg0.capacity() * (int64_t)sizeof(int32_t)
                 + (int64_t)adj0.capacity() * (int64_t)sizeof(int32_t);
        upper_b = (int64_t)upper_node_off.capacity() * (int64_t)sizeof(int32_t)
                + (int64_t)upper_list_off.capacity() * (int64_t)sizeof(int32_t)
                + (int64_t)upper_adj.capacity() * (int64_t)sizeof(int32_t);
        node_meta_b = (int64_t)gid.capacity() * (int64_t)sizeof(int32_t)
                    + (int64_t)levels.capacity() * (int64_t)sizeof(int32_t)
                    + (int64_t)deleted.capacity() * (int64_t)sizeof(uint8_t);
        fixed_b = (int64_t)sizeof(Graph);
    }

    size_t bytes() const {
        int64_t l0 = 0, up = 0, nm = 0, fx = 0;
        memory_parts(l0, up, nm, fx);
        return (size_t)(l0 + up + nm + fx);
    }
};

inline bool pass(const uint64_t* f, int32_t v) { return !f || ((f[v >> 6] >> (v & 63)) & 1ULL); }

using P = std::pair<float, int32_t>;
using MinQ = std::priority_queue<P, std::vector<P>, std::greater<P>>;
using MaxQ = std::priority_queue<P>;

inline const float* vec(const Graph& g, const float* X, int32_t v) { return X + (size_t)g.gid[v] * g.dim; }

int32_t descend(const Graph& g, const float* X, const float* q, uint64_t& cnt) {
    int32_t curr = g.enterpoint;
    float cd = l2_sq(q, vec(g, X, curr), g.dim, cnt);
    for (int lv = g.max_level; lv >= 1; --lv) {
        bool changed = true;
        while (changed) {
            changed = false;
            if (g.levels[curr] < lv) break;
            int32_t list_idx = g.upper_node_off[curr] + (lv - 1);
            int32_t s = g.upper_list_off[list_idx];
            int32_t e = g.upper_list_off[list_idx + 1];
            for (int32_t p = s; p < e; ++p) {
                int32_t nb = g.upper_adj[p];
                float d = l2_sq(q, vec(g, X, nb), g.dim, cnt);
                if (d < cd) { cd = d; curr = nb; changed = true; }
            }
        }
    }
    return curr;
}

void finish(MaxQ& top, int k, const Graph& g, int32_t* oi, float* od) {
    std::vector<P> r;
    r.reserve(top.size());
    while (!top.empty()) { r.push_back(top.top()); top.pop(); }
    // Deterministic tie-break by smaller global ID
    std::sort(r.begin(), r.end(), [&](const P& a, const P& b) {
        if (a.first != b.first) return a.first < b.first;
        return g.gid[a.second] < g.gid[b.second];
    });
    int c = std::min(k, (int)r.size());
    for (int i = 0; i < c; ++i) { oi[i] = g.gid[r[i].second]; od[i] = r[i].first; }
    for (int i = c; i < k; ++i) { oi[i] = -1; od[i] = 1e30f; }
}

inline void stamp_next(std::vector<uint32_t>& vis, uint32_t& st) {
    if (++st == 0) { std::fill(vis.begin(), vis.end(), 0); st = 1; }
}

// HNSW search with an inline filter: nodes that fail it are traversed but not returned. Without a filter, plain HNSW.
void s_inline(const Graph& g, const float* X, const uint64_t* f, const float* q, int ef, int k,
              std::vector<uint32_t>& vis, uint32_t& st, int32_t* oi, float* od, uint64_t& cnt) {
    if (g.n <= 0) {
        for (int i = 0; i < k; ++i) { oi[i] = -1; od[i] = 1e30f; }
        return;
    }
    int32_t curr = descend(g, X, q, cnt);
    stamp_next(vis, st);
    MinQ cand; MaxQ top;
    vis[curr] = st;
    float d0 = l2_sq(q, vec(g, X, curr), g.dim, cnt);
    cand.push({d0, curr});
    if (pass(f, curr)) top.push({d0, curr});
    float lb = 1e30f;
    int max_exp = std::max(ef * 80, 30000), exp_cnt = 0;
    while (!cand.empty()) {
        auto [cdist, cid] = cand.top();
        if (cdist > lb && (int)top.size() >= ef) break;
        cand.pop();
        if (++exp_cnt > max_exp) break;
        const int32_t* nb = g.adj0.data() + (size_t)cid * g.M0;
        int deg = g.deg0[cid];
        for (int j = 0; j < deg; ++j) {
            int32_t v = nb[j];
            if (vis[v] == st) continue;
            vis[v] = st;
            if (j + 2 < deg) __builtin_prefetch(vec(g, X, nb[j + 2]), 0, 1);
            float d = l2_sq(q, vec(g, X, v), g.dim, cnt);
            if ((int)top.size() < ef || d < lb) {
                cand.push({d, v});
                if (pass(f, v)) {
                    top.push({d, v});
                    if ((int)top.size() > ef) top.pop();
                    if ((int)top.size() >= ef) lb = top.top().first;
                }
            }
        }
    }
    finish(top, k, g, oi, od);
}

// HNSW heuristic neighbor selection (Algorithm 4) over X[gid[v]]
inline void hnsw_select_heuristic(const Graph& g, const float* X, std::vector<P>& cands, int max_m,
                                  std::vector<int32_t>& out, uint64_t& cnt) {
    out.clear();
    if ((int)cands.size() <= max_m) {
        std::sort(cands.begin(), cands.end());
        for (const auto& p : cands) out.push_back(p.second);
        return;
    }
    std::sort(cands.begin(), cands.end());
    for (const auto& [dc, c] : cands) {
        if ((int)out.size() >= max_m) break;
        const float* pc = vec(g, X, c);
        bool good = true;
        for (int32_t r : out) {
            if (l2_sq(vec(g, X, r), pc, g.dim, cnt) < dc) {
                good = false;
                break;
            }
        }
        if (good) out.push_back(c);
    }
}

struct Idx {
    CountingL2Space* space;
    hnswlib::L2Space* raw_space;
    SafeAlg* alg;
    uint64_t last_dist_comps = 0;
};
}  // namespace

extern "C" {

// Build an hnswlib index over rows gids[0..n) of X (label = gid). capacity >= n.
// Uses per-instance CountingL2Space + race-free deterministic-level addPointSafe.
void* espalier_hnsw_build(const float* X, const int32_t* gids, int n, int dim, int M, int efC, int threads, int capacity,
                    double* secs) {
    auto t0 = Clock::now();
    auto* ix = new Idx;
    ix->space = new CountingL2Space((size_t)dim);
    ix->raw_space = new hnswlib::L2Space((size_t)dim);
    ix->alg = new SafeAlg(ix->space, std::max(capacity, std::max(n, 1)), M, efC, 100, true);
    if (n > 0) {
        ix->alg->addPointSafe(X + (size_t)gids[0] * dim, (size_t)gids[0]);
        omp_set_num_threads(threads);
#pragma omp parallel for schedule(dynamic, 128)
        for (int i = 1; i < n; ++i) {
            ix->alg->addPointSafe(X + (size_t)gids[i] * dim, (size_t)gids[i]);
        }
    }
    *secs = std::chrono::duration<double>(Clock::now() - t0).count();
    ix->last_dist_comps = ix->space->read_count();
    return ix;
}

uint64_t espalier_hnsw_last_dist_comps(void* p) {
    return static_cast<Idx*>(p)->last_dist_comps;
}

void espalier_hnsw_free(void* p) {
    auto* ix = static_cast<Idx*>(p);
    delete ix->alg; delete ix->raw_space; delete ix->space; delete ix;
}

// Convert hnswlib index to flat-CSR Graph (local id = internal id).
void* espalier_convert(void* p) {
    auto* alg = static_cast<Idx*>(p)->alg;
    int n = (int)alg->cur_element_count;
    auto* g = new Graph();
    g->n = n;
    g->dim = (int)(alg->data_size_ / sizeof(float));
    g->M0 = (int)alg->maxM0_;
    g->max_level = alg->maxlevel_;
    g->enterpoint = (int32_t)alg->enterpoint_node_;
    g->levels.resize(n);
    g->deg0.resize(n);
    g->gid.resize(n);
    g->deleted.resize(n);
    g->adj0.assign((size_t)n * g->M0, 0);
    g->upper_node_off.resize(n + 1, 0);

    size_t tot_lists = 0;
    size_t tot_upper_edges = 0;
    for (int i = 0; i < n; ++i) {
        int lv = alg->element_levels_[i];
        g->levels[i] = lv;
        g->upper_node_off[i] = (int32_t)tot_lists;
        if (lv > 0) {
            tot_lists += (size_t)lv;
            for (int l = 1; l <= lv; ++l) {
                auto* ll = alg->get_linklist(i, l);
                tot_upper_edges += (size_t)alg->getListCount(ll);
            }
        }
    }
    g->upper_node_off[n] = (int32_t)tot_lists;
    g->upper_list_off.resize(tot_lists + 1, 0);
    g->upper_adj.resize(tot_upper_edges, 0);

    size_t cur_list = 0;
    size_t cur_edge = 0;
    for (int i = 0; i < n; ++i) {
        g->gid[i] = (int32_t)alg->getExternalLabel(i);
        g->deleted[i] = alg->isMarkedDeleted(i) ? 1 : 0;
        auto* ll0 = alg->get_linklist0(i);
        int c0 = alg->getListCount(ll0);
        auto* d0 = (hnswlib::tableint*)(ll0 + 1);
        g->deg0[i] = c0;
        for (int j = 0; j < c0; ++j) g->adj0[(size_t)i * g->M0 + j] = (int32_t)d0[j];
        int lv = g->levels[i];
        for (int l = 1; l <= lv; ++l) {
            auto* ll = alg->get_linklist(i, l);
            int c = alg->getListCount(ll);
            auto* d = (hnswlib::tableint*)(ll + 1);
            g->upper_list_off[cur_list] = (int32_t)cur_edge;
            for (int j = 0; j < c; ++j) g->upper_adj[cur_edge++] = (int32_t)d[j];
            ++cur_list;
        }
    }
    g->upper_list_off[cur_list] = (int32_t)cur_edge;
    g->shrink_exact();
    return g;
}

// Native incremental HNSW insertion (+ optional tombstones) into the flat graph.
// Re-expands upper levels cleanly during the batch and compacts back to flat CSR + shrink_exact().
void espalier_graph_insert_points(void* gp, const float* X,
                              const int32_t* del_gids, int ndel,
                              const int32_t* add_gids, int nadd,
                              int M, int efC, int threads,
                              double* secs_out, uint64_t* dist_out) {
    auto t0 = Clock::now();
    auto* g = static_cast<Graph*>(gp);
    int dim = g->dim;
    int M0 = g->M0;
    int M_up = std::max(4, M);
    double mult = 1.0 / std::log((double)std::max(2, M_up));

    // Apply tombstones if requested
    if (ndel > 0 && del_gids && g->n > 0) {
        std::unordered_map<int32_t, int32_t> g2l;
        g2l.reserve((size_t)g->n * 2);
        for (int i = 0; i < g->n; ++i) g2l[g->gid[i]] = i;
        for (int i = 0; i < ndel; ++i) {
            auto it = g2l.find(del_gids[i]);
            if (it != g2l.end()) g->deleted[it->second] = 1;
        }
    }

    uint64_t total_dists = 0;
    if (nadd > 0 && add_gids) {
        int old_n = g->n;
        int new_n = old_n + nadd;
        // Allocate exact space for new_n nodes in Graph
        g->gid.resize(new_n);
        g->levels.resize(new_n, 0);
        g->deg0.resize(new_n, 0);
        g->deleted.resize(new_n, 0);
        g->adj0.resize((size_t)new_n * M0, 0);

        // Expand existing CSR upper lists into mutable per-node lists for the batch
        std::vector<std::vector<std::vector<int32_t>>> up_lists((size_t)new_n);
        for (int i = 0; i < old_n; ++i) {
            int lv = g->levels[i];
            if (lv > 0) {
                up_lists[i].resize((size_t)lv);
                int32_t base_l = g->upper_node_off[i];
                for (int l = 1; l <= lv; ++l) {
                    int32_t s = g->upper_list_off[base_l + (l - 1)];
                    int32_t e = g->upper_list_off[base_l + l];
                    up_lists[i][l - 1].assign(g->upper_adj.begin() + s, g->upper_adj.begin() + e);
                }
            }
        }

        // Preassign gids and deterministic levels for all new nodes
        for (int k = 0; k < nadd; ++k) {
            int u = old_n + k;
            int32_t gd = add_gids[k];
            g->gid[u] = gd;
            int lv = deterministic_hnsw_level((uint64_t)gd, 100ULL, mult);
            g->levels[u] = lv;
            if (lv > 0) up_lists[u].resize((size_t)lv);
        }

        // Handle initially empty graph
        int start_k = 0;
        if (old_n == 0) {
            g->enterpoint = 0;
            g->max_level = g->levels[0];
            g->n = 1;
            start_k = 1;
        }

        std::vector<std::mutex> node_locks((size_t)new_n);
        std::mutex global_mtx;

        omp_set_num_threads(threads);
#pragma omp parallel reduction(+:total_dists)
        {
            std::vector<uint32_t> vis((size_t)new_n, 0);
            uint32_t st = 0;
            std::vector<P> cand_vec;
            std::vector<int32_t> sel_vec;
            std::vector<P> nb_cands;
            std::vector<int32_t> nb_sel;
            cand_vec.reserve((size_t)efC + 16);
            sel_vec.reserve((size_t)M0 + 8);
            nb_cands.reserve((size_t)M0 + 8);
            nb_sel.reserve((size_t)M0 + 8);
            uint64_t local_cnt = 0;

#pragma omp for schedule(dynamic, 32)
            for (int k = start_k; k < nadd; ++k) {
                int32_t u = old_n + k;
                int curlevel = g->levels[u];
                const float* pu = vec(*g, X, u);

                std::unique_lock<std::mutex> glk(global_mtx);
                int maxlevelcopy = g->max_level;
                int32_t currObj = g->enterpoint;
                if (curlevel <= maxlevelcopy) glk.unlock();

                // Greedy descend upper layers > curlevel
                if (curlevel < maxlevelcopy) {
                    float curdist = l2_sq(pu, vec(*g, X, currObj), dim, local_cnt);
                    for (int lv = maxlevelcopy; lv > curlevel; --lv) {
                        bool changed = true;
                        while (changed) {
                            changed = false;
                            std::unique_lock<std::mutex> lk(node_locks[currObj]);
                            if (g->levels[currObj] < lv) break;
                            const auto& lst = up_lists[currObj][lv - 1];
                            for (int32_t nb : lst) {
                                float d = l2_sq(pu, vec(*g, X, nb), dim, local_cnt);
                                if (d < curdist) {
                                    curdist = d;
                                    currObj = nb;
                                    changed = true;
                                }
                            }
                        }
                    }
                }

                // Search & connect from min(curlevel, maxlevelcopy) down to 0
                for (int lv = std::min(curlevel, maxlevelcopy); lv >= 0; --lv) {
                    stamp_next(vis, st);
                    MinQ cand;
                    MaxQ top;
                    vis[currObj] = st;
                    vis[u] = st;
                    float d0 = l2_sq(pu, vec(*g, X, currObj), dim, local_cnt);
                    cand.push({d0, currObj});
                    top.push({d0, currObj});
                    float lb = d0;
                    int max_exp = std::max(efC * 12, 4000), exp_cnt = 0;

                    while (!cand.empty()) {
                        auto [cdist, cid] = cand.top();
                        if (cdist > lb && (int)top.size() >= efC) break;
                        cand.pop();
                        if (++exp_cnt > max_exp) break;

                        std::vector<int32_t> nbs_copy;
                        {
                            std::unique_lock<std::mutex> lk(node_locks[cid]);
                            if (lv == 0) {
                                int dg = g->deg0[cid];
                                const int32_t* ptr = g->adj0.data() + (size_t)cid * M0;
                                nbs_copy.assign(ptr, ptr + dg);
                            } else if (g->levels[cid] >= lv) {
                                nbs_copy = up_lists[cid][lv - 1];
                            }
                        }
                        for (int32_t v : nbs_copy) {
                            if (vis[v] == st) continue;
                            vis[v] = st;
                            float d = l2_sq(pu, vec(*g, X, v), dim, local_cnt);
                            if ((int)top.size() < efC || d < lb) {
                                cand.push({d, v});
                                top.push({d, v});
                                if ((int)top.size() > efC) top.pop();
                                lb = top.top().first;
                            }
                        }
                    }

                    cand_vec.clear();
                    while (!top.empty()) { cand_vec.push_back(top.top()); top.pop(); }
                    int max_m = (lv == 0) ? M0 : M_up;
                    hnsw_select_heuristic(*g, X, cand_vec, max_m, sel_vec, local_cnt);
                    if (!sel_vec.empty()) currObj = sel_vec[0];

                    // Write u's outgoing edges
                    {
                        std::unique_lock<std::mutex> lk(node_locks[u]);
                        if (lv == 0) {
                            int dg = std::min((int)sel_vec.size(), M0);
                            g->deg0[u] = dg;
                            for (int j = 0; j < dg; ++j) g->adj0[(size_t)u * M0 + j] = sel_vec[j];
                        } else {
                            up_lists[u][lv - 1] = sel_vec;
                        }
                    }

                    // Bidirectional connect into each neighbor
                    for (int32_t nb : sel_vec) {
                        std::unique_lock<std::mutex> lk(node_locks[nb]);
                        if (lv == 0) {
                            int dg = g->deg0[nb];
                            int32_t* ptr = g->adj0.data() + (size_t)nb * M0;
                            bool exists = false;
                            for (int j = 0; j < dg; ++j) if (ptr[j] == u) { exists = true; break; }
                            if (exists) continue;
                            if (dg < M0) {
                                ptr[dg] = u;
                                g->deg0[nb] = dg + 1;
                            } else {
                                nb_cands.clear();
                                const float* pnb = vec(*g, X, nb);
                                nb_cands.push_back({l2_sq(pnb, pu, dim, local_cnt), u});
                                for (int j = 0; j < dg; ++j) {
                                    nb_cands.push_back({l2_sq(pnb, vec(*g, X, ptr[j]), dim, local_cnt), ptr[j]});
                                }
                                hnsw_select_heuristic(*g, X, nb_cands, M0, nb_sel, local_cnt);
                                int ndg = std::min((int)nb_sel.size(), M0);
                                for (int j = 0; j < ndg; ++j) ptr[j] = nb_sel[j];
                                g->deg0[nb] = ndg;
                            }
                        } else if (g->levels[nb] >= lv) {
                            auto& lst = up_lists[nb][lv - 1];
                            if (std::find(lst.begin(), lst.end(), u) != lst.end()) continue;
                            if ((int)lst.size() < M_up) {
                                lst.push_back(u);
                            } else {
                                nb_cands.clear();
                                const float* pnb = vec(*g, X, nb);
                                nb_cands.push_back({l2_sq(pnb, pu, dim, local_cnt), u});
                                for (int32_t x : lst) {
                                    nb_cands.push_back({l2_sq(pnb, vec(*g, X, x), dim, local_cnt), x});
                                }
                                hnsw_select_heuristic(*g, X, nb_cands, M_up, nb_sel, local_cnt);
                                lst = nb_sel;
                            }
                        }
                    }
                }

                if (curlevel > maxlevelcopy) {
                    g->enterpoint = u;
                    g->max_level = curlevel;
                }
            }
            total_dists += local_cnt;
        }

        // Re-pack upper lists back into flat CSR
        g->n = new_n;
        g->upper_node_off.assign(new_n + 1, 0);
        size_t tot_lists = 0, tot_edges = 0;
        for (int i = 0; i < new_n; ++i) {
            g->upper_node_off[i] = (int32_t)tot_lists;
            int lv = g->levels[i];
            if (lv > 0) {
                tot_lists += (size_t)lv;
                for (int l = 0; l < lv; ++l) tot_edges += up_lists[i][l].size();
            }
        }
        g->upper_node_off[new_n] = (int32_t)tot_lists;
        g->upper_list_off.assign(tot_lists + 1, 0);
        g->upper_adj.assign(tot_edges, 0);
        size_t cl = 0, ce = 0;
        for (int i = 0; i < new_n; ++i) {
            int lv = g->levels[i];
            for (int l = 0; l < lv; ++l) {
                g->upper_list_off[cl++] = (int32_t)ce;
                for (int32_t nb : up_lists[i][l]) g->upper_adj[ce++] = nb;
            }
        }
        g->upper_list_off[cl] = (int32_t)ce;
        g->shrink_exact();
    }

    if (secs_out) *secs_out = std::chrono::duration<double>(Clock::now() - t0).count();
    if (dist_out) *dist_out = total_dists;
}

void espalier_graph_free(void* g) { delete static_cast<Graph*>(g); }
long long espalier_graph_bytes(void* g) { return (long long)static_cast<Graph*>(g)->bytes(); }
int espalier_graph_n(void* g) { return static_cast<Graph*>(g)->n; }
int espalier_graph_sizeof() { return (int)sizeof(Graph); }

void espalier_graph_info(void* gp, int32_t* gid, uint8_t* deleted) {
    auto* g = static_cast<Graph*>(gp);
    if (g->n > 0) {
        std::memcpy(gid, g->gid.data(), (size_t)g->n * 4);
        std::memcpy(deleted, g->deleted.data(), (size_t)g->n);
    }
}

void espalier_graph_memory(void* gp, int64_t* out_4) {
    auto* g = static_cast<Graph*>(gp);
    g->memory_parts(out_4[0], out_4[1], out_4[2], out_4[3]);
}

// Allocated bytes of a set of graphs with their vectors, visibility structures and routing table:
// out_7 = [vectors_bytes, level0_bytes, upper_bytes, node_meta_bytes, fixed_bytes, visibility_bytes, total_bytes]
// Note: visibility_bytes = sum(vis_meta_bytes_per_seg) + routing_bytes (passed via espalier_account_memory).
void espalier_account_memory(int64_t n_union_vecs, int dim, int elem_bytes,
                            void** graphs, int n_graphs,
                            const int64_t* vis_meta_bytes_per_seg,
                            int64_t routing_bytes,
                            int64_t extra_state_bytes,
                            int64_t* out_8) {
    int64_t vec_b = n_union_vecs * (int64_t)dim * (int64_t)elem_bytes;
    int64_t l0_b = 0, up_b = 0, nm_b = 0, fx_b = 0, vis_b = routing_bytes;
    for (int i = 0; i < n_graphs; ++i) {
        if (graphs && graphs[i]) {
            int64_t gl0 = 0, gup = 0, gnm = 0, gfx = 0;
            static_cast<Graph*>(graphs[i])->memory_parts(gl0, gup, gnm, gfx);
            l0_b += gl0;
            up_b += gup;
            nm_b += gnm;
            fx_b += gfx;
        }
        if (vis_meta_bytes_per_seg) {
            vis_b += vis_meta_bytes_per_seg[i];
        }
    }
    fx_b += extra_state_bytes;
    out_8[0] = vec_b;
    out_8[1] = l0_b;
    out_8[2] = up_b;
    out_8[3] = nm_b;
    out_8[4] = fx_b;
    out_8[5] = vis_b;
    out_8[6] = routing_bytes;
    out_8[7] = vec_b + l0_b + up_b + nm_b + fx_b + vis_b;
}

}  // extern "C"
