// Espalier C++ core: HNSW base
// - Flat CSR upper-level representation
// - Per-instance thread-safe CountingL2Space (no global counter races across concurrent teams)
// - Race-free SafeHierarchicalNSW with deterministic per-gid level assignment (fixes upstream level_generator_ race)
// - Single authoritative A_full byte accounting using allocated vector capacities (capacity(), not size())
// - Native incremental HNSW insertion directly onto Graph* (zero duplicate vector store for online segments)
// - Binary Graph save/load for fast interleaved U_k reference timing across child processes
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

// Per-instance padded atomic distance counter (safe across concurrent foreground & background threads)
constexpr int MAX_COUNT_SLOTS = 256;

struct alignas(64) PaddedCounter {
    std::atomic<uint64_t> count{0};
};

struct CountingParam {
    size_t dim;  // MUST be first field: L2SqrSIMD16ExtAVX512 reads *(const size_t*)qty_ptr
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

// Thread-safe deterministic exponential level assignment (eliminates upstream hnswlib level_generator_ race)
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

    // Authoritative A_full per-graph component breakdown using ALLOCATED capacity():
    //   level0_bytes   = deg0.capacity()*4 + adj0.capacity()*4
    //   upper_bytes    = (upper_node_off.capacity() + upper_list_off.capacity() + upper_adj.capacity())*4
    //   node_meta_bytes= gid.capacity()*4 + levels.capacity()*4 + deleted.capacity()*1
    //   fixed_bytes    = sizeof(Graph) (enterpoint, scalar state, std::vector container headers)
    void afull_parts(int64_t& level0_b, int64_t& upper_b, int64_t& node_meta_b, int64_t& fixed_b) const {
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
        afull_parts(l0, up, nm, fx);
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
    // Deterministic tie-break by smaller global ID (consistent across FP32 & SQ8!)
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

// mode 0: HNSW with inline filter (failing nodes traversed, not returned); f == nullptr -> plain HNSW (U_k)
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

inline void consider(float d, int32_t v, int ef, MinQ& cand, MaxQ& top, float& lb) {
    if ((int)top.size() < ef || d < lb) {
        cand.push({d, v}); top.push({d, v});
        if ((int)top.size() > ef) top.pop();
        if ((int)top.size() >= ef) lb = top.top().first;
    }
}

void s_acorn1(const Graph& g, const float* X, const uint64_t* f, const float* q, int ef, int k,
              std::vector<uint32_t>& vis, uint32_t& st, int32_t* oi, float* od, uint64_t& cnt) {
    const int cap = g.M0;
    int32_t curr = descend(g, X, q, cnt);
    stamp_next(vis, st);
    MinQ cand; MaxQ top;
    vis[curr] = st;
    float d0 = l2_sq(q, vec(g, X, curr), g.dim, cnt);
    cand.push({d0, curr});
    if (pass(f, curr)) top.push({d0, curr});
    float lb = 1e30f;
    int max_exp = std::max(ef * 60, 25000), exp_cnt = 0;
    while (!cand.empty()) {
        auto [cdist, cid] = cand.top();
        if (cdist > lb && (int)top.size() >= ef) break;
        cand.pop();
        if (++exp_cnt > max_exp) break;
        const int32_t* nb = g.adj0.data() + (size_t)cid * g.M0;
        int deg = g.deg0[cid];
        int num_found = 0;
        bool stop = false;
        for (int j = 0; j < deg && !stop; ++j) {
            int32_t v1 = nb[j];
            bool p1 = pass(f, v1);
            if (p1) ++num_found;
            if (vis[v1] == st) continue;
            if (p1) {
                vis[v1] = st;
                float d = l2_sq(q, vec(g, X, v1), g.dim, cnt);
                consider(d, v1, ef, cand, top, lb);
                if (num_found >= cap) { stop = true; break; }
            }
            const int32_t* n2 = g.adj0.data() + (size_t)v1 * g.M0;
            int deg2 = g.deg0[v1];
            for (int t = 0; t < deg2; ++t) {
                int32_t v2 = n2[t];
                if (!pass(f, v2)) continue;
                ++num_found;
                if (vis[v2] == st) continue;
                vis[v2] = st;
                float d2 = l2_sq(q, vec(g, X, v2), g.dim, cnt);
                consider(d2, v2, ef, cand, top, lb);
                if (num_found >= cap) break;
            }
        }
    }
    finish(top, k, g, oi, od);
}

void s_exact(const Graph& g, const float* X, const uint64_t* f, const float* q, int k,
             int32_t* oi, float* od, uint64_t& cnt) {
    MaxQ top;
    float lb = 1e30f;
    for (int32_t v = 0; v < g.n; ++v) {
        if (!pass(f, v)) continue;
        float d = l2_sq(q, vec(g, X, v), g.dim, cnt);
        if ((int)top.size() < k || d < lb) {
            top.push({d, v});
            if ((int)top.size() > k) top.pop();
            if ((int)top.size() >= k) lb = top.top().first;
        }
    }
    finish(top, k, g, oi, od);
}

void s_cgif(const Graph& g, const float* X, const uint64_t* f, const float* q, int ef, int k,
            const int32_t* ivf_off, const int32_t* ivf_mem, const int32_t* node_cid,
            std::vector<uint32_t>& vis, uint32_t& stamp, std::vector<int32_t>& cursors, std::vector<int32_t>& touched,
            int32_t* oi, float* od, uint64_t& cnt) {
    const int w = 3;
    const int x = std::max(1, ef / 10);
    int32_t ep = descend(g, X, q, cnt);
    stamp_next(vis, stamp);
    MinQ pool; MaxQ ann;
    vis[ep] = stamp;
    float dep = l2_sq(q, vec(g, X, ep), g.dim, cnt);
    pool.push({dep, ep});
    if (pass(f, ep)) ann.push({dep, ep});
    auto worst = [&]() { return ann.empty() ? 1e30f : ann.top().first; };
    float MA = 3.4e38f, current = dep;
    std::deque<float> win;
    int max_exp = std::max(ef * 60, 25000), exp_cnt = 0;
    while (!pool.empty() && MA >= current) {
        auto [dv, v] = pool.top();
        pool.pop();
        ++exp_cnt;
        win.push_back(dv);
        current = dv;
        if ((int)win.size() > w) {
            win.pop_front();
            float s = 0.0f;
            for (float t : win) s += t;
            MA = s / (float)win.size();
        }
        const int32_t* nb = g.adj0.data() + (size_t)v * g.M0;
        int deg = g.deg0[v];
        for (int j = 0; j < deg; ++j) {
            int32_t o = nb[j];
            if (vis[o] == stamp) continue;
            vis[o] = stamp;
            float d = l2_sq(q, vec(g, X, o), g.dim, cnt);
            if ((int)ann.size() < ef || d < worst()) {
                pool.push({d, o});
                if (pass(f, o)) {
                    ann.push({d, o});
                    if ((int)ann.size() > ef) ann.pop();
                }
            }
        }
        if (exp_cnt > max_exp) break;
    }
    std::vector<int32_t> cands, failn;
    cands.reserve(256); failn.reserve(g.M0);
    while (!pool.empty() && exp_cnt <= max_exp) {
        auto [dv, v] = pool.top();
        if ((int)ann.size() >= ef && dv > worst()) break;
        pool.pop();
        ++exp_cnt;
        cands.clear(); failn.clear();
        const int32_t* nb = g.adj0.data() + (size_t)v * g.M0;
        int deg = g.deg0[v];
        for (int j = 0; j < deg; ++j) {
            int32_t o = nb[j];
            if (pass(f, o)) cands.push_back(o); else failn.push_back(o);
        }
        int fail = (int)failn.size();
        size_t budget = (size_t)x * (size_t)fail;
        bool full = cands.size() >= budget;
        for (size_t fi = 0; fi < failn.size() && !full; ++fi) {
            int32_t o = failn[fi];
            const int32_t* n2 = g.adj0.data() + (size_t)o * g.M0;
            int deg2 = g.deg0[o];
            for (int t = 0; t < deg2; ++t) {
                int32_t c = n2[t];
                if (vis[c] == stamp) continue;
                if (pass(f, c)) {
                    cands.push_back(c);
                    if (cands.size() >= budget) { full = true; break; }
                }
            }
        }
        if (!full && fail > 0) {
            int32_t cl = node_cid[v];
            if (cursors[cl] < 0) { cursors[cl] = ivf_off[cl]; touched.push_back(cl); }
            int32_t cur = cursors[cl], end = ivf_off[cl + 1];
            while (cur < end) {
                if (cands.size() >= budget) break;
                int32_t c = ivf_mem[cur++];
                if (vis[c] != stamp && pass(f, c)) cands.push_back(c);
            }
            cursors[cl] = cur;
        }
        for (int32_t o : cands) {
            if (vis[o] == stamp) continue;
            vis[o] = stamp;
            float d = l2_sq(q, vec(g, X, o), g.dim, cnt);
            if ((int)ann.size() < ef || d < worst()) {
                pool.push({d, o});
                ann.push({d, o});
                if ((int)ann.size() > ef) ann.pop();
            }
        }
    }
    for (int32_t cl : touched) cursors[cl] = -1;
    touched.clear();
    finish(ann, k, g, oi, od);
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
void* l3_hnsw_build(const float* X, const int32_t* gids, int n, int dim, int M, int efC, int threads, int capacity,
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

uint64_t l3_hnsw_last_dist_comps(void* p) {
    return static_cast<Idx*>(p)->last_dist_comps;
}

int l3_hnsw_count(void* p) {
    return (int)static_cast<Idx*>(p)->alg->cur_element_count;
}

int l3_hnsw_capacity(void* p) {
    return (int)static_cast<Idx*>(p)->alg->max_elements_;
}

void l3_hnsw_resize(void* p, int new_capacity) {
    static_cast<Idx*>(p)->alg->resizeIndex((size_t)new_capacity);
}

void l3_hnsw_save(void* p, const char* path) { static_cast<Idx*>(p)->alg->saveIndex(std::string(path)); }

void* l3_hnsw_load(const char* path, int dim, int capacity, double* secs) {
    auto t0 = Clock::now();
    auto* ix = new Idx;
    ix->space = new CountingL2Space((size_t)dim);
    ix->raw_space = new hnswlib::L2Space((size_t)dim);
    ix->alg = new SafeAlg(ix->space, std::string(path), false, (size_t)capacity, true);
    *secs = std::chrono::duration<double>(Clock::now() - t0).count();
    return ix;
}

void l3_hnsw_free(void* p) {
    auto* ix = static_cast<Idx*>(p);
    delete ix->alg; delete ix->raw_space; delete ix->space; delete ix;
}

void l3_hnsw_fork_apply(void* p, const float* X, int dim, const int32_t* del, int ndel, const int32_t* add, int nadd,
                        int threads, double* secs_del, double* secs_add) {
    auto* ix = static_cast<Idx*>(p);
    auto* alg = ix->alg;
    size_t needed = (size_t)alg->cur_element_count + (size_t)nadd;
    if (needed > alg->max_elements_) {
        alg->resizeIndex(std::max(needed + 1024, alg->max_elements_ * 2));
    }
    ix->space->reset_count();
    auto t0 = Clock::now();
    for (int i = 0; i < ndel; ++i) {
        try { alg->markDelete((size_t)del[i]); } catch (...) {}
    }
    auto t1 = Clock::now();
    omp_set_num_threads(threads);
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < nadd; ++i) alg->addPointSafe(X + (size_t)add[i] * dim, (size_t)add[i]);
    auto t2 = Clock::now();
    *secs_del = std::chrono::duration<double>(t1 - t0).count();
    *secs_add = std::chrono::duration<double>(t2 - t1).count();
    ix->last_dist_comps = ix->space->read_count();
}

// Convert hnswlib index to flat-CSR Graph (local id = internal id).
void* l3_convert(void* p) {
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

// Native incremental HNSW insertion (+ optional tombstones) directly onto Graph* (NO duplicate vector copy!).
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

void l3_graph_free(void* g) { delete static_cast<Graph*>(g); }
long long l3_graph_bytes(void* g) { return (long long)static_cast<Graph*>(g)->bytes(); }
int l3_graph_n(void* g) { return static_cast<Graph*>(g)->n; }
int l3_graph_sizeof() { return (int)sizeof(Graph); }

void l3_graph_info(void* gp, int32_t* gid, uint8_t* deleted) {
    auto* g = static_cast<Graph*>(gp);
    if (g->n > 0) {
        std::memcpy(gid, g->gid.data(), (size_t)g->n * 4);
        std::memcpy(deleted, g->deleted.data(), (size_t)g->n);
    }
}

// Export exact structural capacities for hand-count A_full unit test:
// out_6 = [n, M0, upper_node_off.capacity(), upper_list_off.capacity(), upper_adj.capacity(), sizeof(Graph)]
void espalier_graph_struct_counts(void* gp, int64_t* out_6) {
    auto* g = static_cast<Graph*>(gp);
    out_6[0] = (int64_t)g->n;
    out_6[1] = (int64_t)g->M0;
    out_6[2] = (int64_t)g->upper_node_off.capacity();
    out_6[3] = (int64_t)g->upper_list_off.capacity();
    out_6[4] = (int64_t)g->upper_adj.capacity();
    out_6[5] = (int64_t)sizeof(Graph);
}

void espalier_graph_afull_parts(void* gp, int64_t* out_4) {
    auto* g = static_cast<Graph*>(gp);
    g->afull_parts(out_4[0], out_4[1], out_4[2], out_4[3]);
}

// Single authoritative A_full accounting function for EVERY arm and denominator:
// out_7 = [vectors_bytes, level0_bytes, upper_bytes, node_meta_bytes, fixed_bytes, visibility_bytes, total_bytes]
// Note: visibility_bytes = sum(vis_meta_bytes_per_seg) + routing_bytes (passed via espalier_account_afull_ext).
void espalier_account_afull_ext(int64_t n_union_vecs, int dim, int elem_bytes,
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
            static_cast<Graph*>(graphs[i])->afull_parts(gl0, gup, gnm, gfx);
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

void espalier_account_afull(int64_t n_union_vecs, int dim, int elem_bytes,
                        void** graphs, int n_graphs,
                        const int64_t* vis_meta_bytes_per_seg,
                        int64_t* out_7) {
    int64_t tmp[8];
    espalier_account_afull_ext(n_union_vecs, dim, elem_bytes, graphs, n_graphs, vis_meta_bytes_per_seg, 0, 0, tmp);
    out_7[0] = tmp[0];
    out_7[1] = tmp[1];
    out_7[2] = tmp[2];
    out_7[3] = tmp[3];
    out_7[4] = tmp[4];
    out_7[5] = tmp[5];
    out_7[6] = tmp[7];
}

int espalier_graph_save(void* gp, const char* path) {
    auto* g = static_cast<Graph*>(gp);
    FILE* fp = std::fopen(path, "wb");
    if (!fp) return -1;
    int64_t hdr[8] = {
        (int64_t)g->n, (int64_t)g->dim, (int64_t)g->M0, (int64_t)g->max_level,
        (int64_t)g->enterpoint,
        (int64_t)g->upper_node_off.size(),
        (int64_t)g->upper_list_off.size(),
        (int64_t)g->upper_adj.size(),
    };
    bool ok = (std::fwrite(hdr, sizeof(int64_t), 8, fp) == 8);
    if (ok && g->n > 0) {
        ok &= (std::fwrite(g->levels.data(), sizeof(int32_t), g->levels.size(), fp) == g->levels.size());
        ok &= (std::fwrite(g->adj0.data(), sizeof(int32_t), g->adj0.size(), fp) == g->adj0.size());
        ok &= (std::fwrite(g->deg0.data(), sizeof(int32_t), g->deg0.size(), fp) == g->deg0.size());
        ok &= (std::fwrite(g->gid.data(), sizeof(int32_t), g->gid.size(), fp) == g->gid.size());
        ok &= (std::fwrite(g->deleted.data(), sizeof(uint8_t), g->deleted.size(), fp) == g->deleted.size());
    }
    if (ok && !g->upper_node_off.empty())
        ok &= (std::fwrite(g->upper_node_off.data(), sizeof(int32_t), g->upper_node_off.size(), fp) == g->upper_node_off.size());
    if (ok && !g->upper_list_off.empty())
        ok &= (std::fwrite(g->upper_list_off.data(), sizeof(int32_t), g->upper_list_off.size(), fp) == g->upper_list_off.size());
    if (ok && !g->upper_adj.empty())
        ok &= (std::fwrite(g->upper_adj.data(), sizeof(int32_t), g->upper_adj.size(), fp) == g->upper_adj.size());
    std::fclose(fp);
    return ok ? 0 : -2;
}

void* espalier_graph_load(const char* path) {
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return nullptr;
    int64_t hdr[8];
    if (std::fread(hdr, sizeof(int64_t), 8, fp) != 8) { std::fclose(fp); return nullptr; }
    auto* g = new Graph();
    g->n = (int)hdr[0]; g->dim = (int)hdr[1]; g->M0 = (int)hdr[2];
    g->max_level = (int)hdr[3]; g->enterpoint = (int32_t)hdr[4];
    g->levels.resize(g->n);
    g->adj0.resize((size_t)g->n * g->M0);
    g->deg0.resize(g->n);
    g->gid.resize(g->n);
    g->deleted.resize(g->n);
    g->upper_node_off.resize((size_t)hdr[5]);
    g->upper_list_off.resize((size_t)hdr[6]);
    g->upper_adj.resize((size_t)hdr[7]);
    bool ok = true;
    if (g->n > 0) {
        ok &= (std::fread(g->levels.data(), sizeof(int32_t), g->levels.size(), fp) == g->levels.size());
        ok &= (std::fread(g->adj0.data(), sizeof(int32_t), g->adj0.size(), fp) == g->adj0.size());
        ok &= (std::fread(g->deg0.data(), sizeof(int32_t), g->deg0.size(), fp) == g->deg0.size());
        ok &= (std::fread(g->gid.data(), sizeof(int32_t), g->gid.size(), fp) == g->gid.size());
        ok &= (std::fread(g->deleted.data(), sizeof(uint8_t), g->deleted.size(), fp) == g->deleted.size());
    }
    if (ok && !g->upper_node_off.empty())
        ok &= (std::fread(g->upper_node_off.data(), sizeof(int32_t), g->upper_node_off.size(), fp) == g->upper_node_off.size());
    if (ok && !g->upper_list_off.empty())
        ok &= (std::fread(g->upper_list_off.data(), sizeof(int32_t), g->upper_list_off.size(), fp) == g->upper_list_off.size());
    if (ok && !g->upper_adj.empty())
        ok &= (std::fread(g->upper_adj.data(), sizeof(int32_t), g->upper_adj.size(), fp) == g->upper_adj.size());
    std::fclose(fp);
    if (!ok) { delete g; return nullptr; }
    g->shrink_exact();
    return g;
}

void l3_page_diff(void* pp, void* cp, int page, long long* out) {
    auto* pa = static_cast<Idx*>(pp)->alg;
    auto* ca = static_cast<Idx*>(cp)->alg;
    size_t sz = ca->size_data_per_element_;
    size_t np = pa->cur_element_count, nc = ca->cur_element_count;
    auto cmp_pages = [&](const char* A, size_t na, const char* B, size_t nb, long long* o) {
        size_t pages = (nb + page - 1) / page, same = 0;
        for (size_t p = 0; p < pages; ++p) {
            size_t s = p * page, e = std::min(nb, s + page);
            if (e <= na && std::memcmp(A + s, B + s, e - s) == 0) ++same;
        }
        o[0] = (long long)pages; o[1] = (long long)same;
    };
    cmp_pages(pa->data_level0_memory_, np * sz, ca->data_level0_memory_, nc * sz, out);
    size_t vb = ca->data_size_, lb = ca->size_links_level0_;
    std::vector<char> pv(np * vb), cv(nc * vb), pl(np * (lb + 8)), cl(nc * (lb + 8));
    for (size_t i = 0; i < np; ++i) {
        const char* e = pa->data_level0_memory_ + i * sz;
        std::memcpy(pv.data() + i * vb, e + pa->offsetData_, vb);
        std::memcpy(pl.data() + i * (lb + 8), e, lb);
        std::memcpy(pl.data() + i * (lb + 8) + lb, e + pa->label_offset_, 8);
    }
    for (size_t i = 0; i < nc; ++i) {
        const char* e = ca->data_level0_memory_ + i * sz;
        std::memcpy(cv.data() + i * vb, e + ca->offsetData_, vb);
        std::memcpy(cl.data() + i * (lb + 8), e, lb);
        std::memcpy(cl.data() + i * (lb + 8) + lb, e + ca->label_offset_, 8);
    }
    cmp_pages(pv.data(), pv.size(), cv.data(), cv.size(), out + 2);
    cmp_pages(pl.data(), pl.size(), cl.data(), cl.size(), out + 4);
    long long up = 0;
    for (size_t i = 0; i < nc; ++i) if (ca->element_levels_[i] > 0) up += (long long)ca->size_links_per_element_ * ca->element_levels_[i];
    out[6] = up;
}

void l3_run(int mode, void* gp, const float* X, const uint64_t* f, const float* Q, int nq, int ef, int k, int threads,
            int32_t* oi, float* od, uint64_t* ndist, double* qsecs, const int32_t* ivf_off, const int32_t* ivf_mem,
            const int32_t* node_cid, int nlist) {
    auto* g = static_cast<Graph*>(gp);
    int dim = g->dim;
    omp_set_num_threads(threads);
#pragma omp parallel
    {
        std::vector<uint32_t> vis(mode == 2 ? 1 : std::max(1, g->n), 0);
        uint32_t st = 0;
        std::vector<int32_t> cursors(mode == 3 ? nlist : 0, -1), touched;
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < nq; ++i) {
            uint64_t cnt = 0;
            auto t0 = Clock::now();
            const float* q = Q + (size_t)i * dim;
            if (mode == 0) s_inline(*g, X, f, q, ef, k, vis, st, oi + (size_t)i * k, od + (size_t)i * k, cnt);
            else if (mode == 1) s_acorn1(*g, X, f, q, ef, k, vis, st, oi + (size_t)i * k, od + (size_t)i * k, cnt);
            else if (mode == 2) s_exact(*g, X, f, q, k, oi + (size_t)i * k, od + (size_t)i * k, cnt);
            else s_cgif(*g, X, f, q, ef, k, ivf_off, ivf_mem, node_cid, vis, st, cursors, touched,
                        oi + (size_t)i * k, od + (size_t)i * k, cnt);
            qsecs[i] = std::chrono::duration<double>(Clock::now() - t0).count();
            ndist[i] = cnt;
        }
    }
}

// Shared helper: prune dead nodes from upper-level CSR and replace dead enterpoint with highest-level live node.
static long long gc_prune_upper_and_ep(Graph* g, const uint8_t* dead) {
    int n = g->n;
    long long changedu = 0;
    std::vector<int32_t> new_list_off(g->upper_list_off.size(), 0);
    std::vector<int32_t> new_adj;
    new_adj.reserve(g->upper_adj.size());
    size_t n_lists = g->upper_list_off.size() > 0 ? g->upper_list_off.size() - 1 : 0;
    for (size_t k = 0; k < n_lists; ++k) {
        new_list_off[k] = (int32_t)new_adj.size();
        int32_t s = g->upper_list_off[k], e = g->upper_list_off[k + 1];
        size_t before = (size_t)(e - s);
        for (int32_t p = s; p < e; ++p) {
            int32_t v = g->upper_adj[p];
            if (!dead[v]) new_adj.push_back(v);
        }
        if ((size_t)(new_adj.size() - new_list_off[k]) != before) ++changedu;
    }
    new_list_off[n_lists] = (int32_t)new_adj.size();
    g->upper_list_off.swap(new_list_off);
    g->upper_adj.swap(new_adj);
    g->shrink_exact();

    if (g->enterpoint >= 0 && g->enterpoint < n && dead[g->enterpoint]) {
        int best = -1;
        for (int u = 0; u < n; ++u) {
            if (!dead[u] && (best < 0 || g->levels[u] > g->levels[best])) best = u;
        }
        if (best >= 0) {
            g->enterpoint = best;
            g->max_level = g->levels[best];
        }
    }
    return changedu;
}

// GC of dead local ids: mode 0 = edge-drop, mode 1 = 2-hop heuristic in-place repair.
// Both modes apply IDENTICAL tombstones, upper-level pruning, and live enterpoint selection.
void l3b_gc(void* gp, const float* X, const uint8_t* dead, int mode, int threads, long long* out) {
    auto* g = static_cast<Graph*>(gp);
    int n = g->n, M0 = g->M0;
    long long changed0 = 0;
    uint64_t dist_total = 0;
    std::vector<int32_t> newadj((size_t)n * M0);
    std::vector<int32_t> newdeg(n);
    omp_set_num_threads(threads);
#pragma omp parallel reduction(+:changed0, dist_total)
    {
        std::vector<int32_t> cand; std::vector<P> sc; std::vector<int32_t> keep;
        std::vector<uint32_t> mark(n, 0); uint32_t st = 0;
#pragma omp for schedule(dynamic, 256)
        for (int32_t u = 0; u < n; ++u) {
            if (dead[u]) {
                newdeg[u] = 0;
                continue;
            }
            const int32_t* nb = g->adj0.data() + (size_t)u * M0;
            int deg = g->deg0[u];
            bool any = false;
            for (int j = 0; j < deg; ++j) if (dead[nb[j]]) { any = true; break; }
            if (!any) {
                std::memcpy(newadj.data() + (size_t)u * M0, nb, (size_t)deg * 4);
                newdeg[u] = deg;
                continue;
            }
            ++changed0;
            if (mode == 0) {
                int c = 0;
                for (int j = 0; j < deg; ++j) if (!dead[nb[j]]) newadj[(size_t)u * M0 + c++] = nb[j];
                newdeg[u] = c;
                continue;
            }
            if (++st == 0) { std::fill(mark.begin(), mark.end(), 0); st = 1; }
            cand.clear(); mark[u] = st;
            for (int j = 0; j < deg; ++j) {
                int32_t v = nb[j];
                if (!dead[v]) { if (mark[v] != st) { mark[v] = st; cand.push_back(v); } continue; }
                const int32_t* n2 = g->adj0.data() + (size_t)v * M0;
                for (int t = 0; t < g->deg0[v]; ++t) {
                    int32_t w = n2[t];
                    if (!dead[w] && mark[w] != st) { mark[w] = st; cand.push_back(w); }
                }
            }
            uint64_t cnt = 0;
            const float* pu = vec(*g, X, u);
            sc.clear();
            for (int32_t c : cand) sc.push_back({l2_sq(pu, vec(*g, X, c), g->dim, cnt), c});
            std::sort(sc.begin(), sc.end());
            keep.clear();
            for (auto& [dc, c] : sc) {
                if ((int)keep.size() >= M0) break;
                bool ok = true;
                for (int32_t r : keep) if (l2_sq(vec(*g, X, r), vec(*g, X, c), g->dim, cnt) < dc) { ok = false; break; }
                if (ok) keep.push_back(c);
            }
            for (size_t j = 0; j < keep.size(); ++j) newadj[(size_t)u * M0 + j] = keep[j];
            newdeg[u] = (int)keep.size();
            dist_total += cnt;
        }
    }
    g->adj0.swap(newadj);
    for (int u = 0; u < n; ++u) {
        g->deg0[u] = newdeg[u];
        if (dead[u]) g->deleted[u] = 1;
    }
    long long changedu = gc_prune_upper_and_ep(g, dead);
    out[0] = changed0; out[1] = changedu; out[2] = (long long)dist_total;
}

int32_t l3_graph_enterpoint(void* gp) {
    return static_cast<Graph*>(gp)->enterpoint;
}

void l3b_graph_adj(void* gp, int32_t* adj) {
    auto* g = static_cast<Graph*>(gp);
    for (int u = 0; u < g->n; ++u) {
        int d = g->deg0[u];
        for (int j = 0; j < g->M0; ++j) adj[(size_t)u * g->M0 + j] = j < d ? g->adj0[(size_t)u * g->M0 + j] : -1;
    }
}

void* l3b_graph_copy(void* gp, long long* bytes) {
    auto* g = static_cast<Graph*>(gp);
    auto* c = new Graph(*g);
    c->shrink_exact();
    if (bytes) *bytes = (long long)c->bytes();
    return c;
}

}  // extern "C"
