// Espalier C++ core
// - AVX-512 FP32 L2 kernel & AVX-512 SQ8 integer L2 kernel (consistent tie-break by smaller gid)
// - Uncounted native hnswlib::searchKnn reference (U_h)
// - Packed, enumerable C++ SegmentVis & RoutingTable with exact allocated capacity() accounting
// - Native C++ multi-segment / multi-epoch search (skips proven-empty epochs, C++ top-k merge)
// - Exact O(n^2 + sum|C_i|) union-size matrix + branch-inclusive T1 Min-Max & WDP solvers
// - Faithful R2 Ablations: SIEVE GreedyRatio (PVLDB'25, min(C_bf, C_idx) + incremental A_full)
//   and OrpheusDB LyreSplit (PVLDB'17 §4.2, exact |R||V|<|E|/delta & edge overlap <= delta|R|)
// - Real C++ ServingSeg lifecycle ops (branch_create, commit, merge, delete_branch, async delete_history + swap)
// - 32-thread mixed-version query-stream dispatcher (pre-allocated warmed scratch outside timer, real thread count)
// - Ascending-grid shadow ef calibration + isolated edge-drop GC (shared upper-level & enterpoint handling)
#include "hnsw_base.cc"
#include <cmath>
#include <immintrin.h>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace {

// ============================================================================
// Packed, Enumerable C++ Visibility Metadata (SegmentVis) & RoutingTable
// ============================================================================
struct SegmentVis {
    // mode: 0 = empty, 1 = unfiltered (single version covering all n_nodes), 2 = dense, 3 = twotier16
    int mode = 0;
    int n_nodes = 0;
    int n_versions = 0;
    int words = 0;

    // Dense mode (flat [n_versions * words] uint64_t array, zero per-version container overhead)
    std::vector<uint64_t> dense_bits;

    // Two-tier packed uint16_t mode
    std::vector<uint16_t> b16;
    std::vector<uint16_t> d16;
    std::vector<int32_t> ov_off;
    std::vector<uint16_t> ov_b;
    std::vector<uint16_t> ov_d;
    std::vector<int32_t> ov_ext;

    // Flat CSR branch deltas for twotier16 mode (branch index bi = -(slot + 1))
    std::vector<uint16_t> br_base_ver16;
    std::vector<int32_t> br_add_off;
    std::vector<int32_t> br_add_lids;
    std::vector<int32_t> br_rem_off;
    std::vector<int32_t> br_rem_lids;

    // Per-slot non-empty bit (1 byte per routed slot; lets A6birth skip proven-empty epochs in O(1))
    // Indexed by slot_ord: [0..n_spine-1] for spine/dense, [n_spine..n_spine+n_br-1] for branches
    int n_spine = 0;
    std::vector<uint8_t> slot_nonempty;

    void shrink_exact() {
        dense_bits.shrink_to_fit();
        b16.shrink_to_fit();
        d16.shrink_to_fit();
        ov_off.shrink_to_fit();
        ov_b.shrink_to_fit();
        ov_d.shrink_to_fit();
        ov_ext.shrink_to_fit();
        br_base_ver16.shrink_to_fit();
        br_add_off.shrink_to_fit();
        br_add_lids.shrink_to_fit();
        br_rem_off.shrink_to_fit();
        br_rem_lids.shrink_to_fit();
        slot_nonempty.shrink_to_fit();
    }

    int64_t allocated_bytes() const {
        if (mode == 0 || mode == 1) return 0;  // empty or unfiltered single-version segment -> 0 visibility bytes
        int64_t b = (int64_t)sizeof(SegmentVis);
        b += (int64_t)dense_bits.capacity() * (int64_t)sizeof(uint64_t);
        b += (int64_t)b16.capacity() * (int64_t)sizeof(uint16_t);
        b += (int64_t)d16.capacity() * (int64_t)sizeof(uint16_t);
        b += (int64_t)ov_off.capacity() * (int64_t)sizeof(int32_t);
        b += (int64_t)ov_b.capacity() * (int64_t)sizeof(uint16_t);
        b += (int64_t)ov_d.capacity() * (int64_t)sizeof(uint16_t);
        b += (int64_t)ov_ext.capacity() * (int64_t)sizeof(int32_t);
        b += (int64_t)br_base_ver16.capacity() * (int64_t)sizeof(uint16_t);
        b += (int64_t)br_add_off.capacity() * (int64_t)sizeof(int32_t);
        b += (int64_t)br_add_lids.capacity() * (int64_t)sizeof(int32_t);
        b += (int64_t)br_rem_off.capacity() * (int64_t)sizeof(int32_t);
        b += (int64_t)br_rem_lids.capacity() * (int64_t)sizeof(int32_t);
        b += (int64_t)slot_nonempty.capacity() * (int64_t)sizeof(uint8_t);
        return b;
    }

    inline bool is_slot_nonempty(int32_t slot) const {
        if (mode == 0) return false;
        if (mode == 1) return n_nodes > 0;
        if (slot_nonempty.empty()) return true;
        int idx = (slot >= 0) ? slot : (n_spine + (-slot - 1));
        if (idx < 0 || idx >= (int)slot_nonempty.size()) return false;
        return slot_nonempty[idx] != 0;
    }

    inline bool has_branch_deltas() const {
        return mode == 3 && (!br_add_lids.empty() || !br_rem_lids.empty());
    }
};

// Materialized flat C++ RoutingTable actually used for serving
struct RoutingTable {
    std::vector<int32_t> ver_to_seg;
    std::vector<int32_t> ver_to_slot;

    void shrink_exact() {
        ver_to_seg.shrink_to_fit();
        ver_to_slot.shrink_to_fit();
    }

    int64_t allocated_bytes() const {
        if (ver_to_seg.size() <= 1) return 0;
        return (int64_t)sizeof(RoutingTable)
             + (int64_t)ver_to_seg.capacity() * (int64_t)sizeof(int32_t)
             + (int64_t)ver_to_slot.capacity() * (int64_t)sizeof(int32_t);
    }
};

// ============================================================================
// Packed uint16_t 4 B/node Two-Tier Interval + Sparse Branch-Delta Visibility
// ============================================================================
inline bool pass_twotier16(int32_t v, uint16_t ver16,
                           const uint16_t* __restrict__ b16,
                           const uint16_t* __restrict__ d16,
                           const int32_t* __restrict__ ov_off,
                           const uint16_t* __restrict__ ov_b,
                           const uint16_t* __restrict__ ov_d,
                           const int32_t* __restrict__ ov_ext_idx,
                           const uint32_t* __restrict__ dmark,
                           const uint8_t* __restrict__ dval,
                           uint32_t dstamp) {
    if (dmark && dmark[v] == dstamp) return dval[v] != 0;
    uint16_t b = b16[v];
    if (__builtin_expect(b < 0xFFFEu, 1)) {
        return ver16 >= b && ver16 < d16[v];
    }
    if (b == 0xFFFEu) return false;
    int32_t idx = (d16[v] < 0xFFFFu) ? (int32_t)d16[v] : ov_ext_idx[v];
    for (int32_t i = ov_off[idx], e = ov_off[idx + 1]; i < e; ++i) {
        if (ver16 >= ov_b[i] && ver16 < ov_d[i]) return true;
    }
    return false;
}

inline bool pass_twotier32(int32_t v, int32_t ver_id,
                           const int32_t* __restrict__ birth,
                           const int32_t* __restrict__ death,
                           const int32_t* __restrict__ ov_off,
                           const int32_t* __restrict__ ov_b,
                           const int32_t* __restrict__ ov_d,
                           const uint32_t* __restrict__ dmark,
                           const uint8_t* __restrict__ dval,
                           uint32_t dstamp) {
    if (dmark && dmark[v] == dstamp) return dval[v] != 0;
    int32_t b = birth[v];
    if (__builtin_expect(b >= 0, 1)) return ver_id >= b && ver_id < death[v];
    int32_t idx = -b - 1;
    for (int32_t i = ov_off[idx], e = ov_off[idx + 1]; i < e; ++i) {
        if (ver_id >= ov_b[i] && ver_id < ov_d[i]) return true;
    }
    return false;
}

void s_inline_twotier16(const Graph& g, const float* X,
                        uint16_t ver16,
                        const uint16_t* b16, const uint16_t* d16,
                        const int32_t* ov_off, const uint16_t* ov_b, const uint16_t* ov_d,
                        const int32_t* ov_ext_idx,
                        const uint32_t* dmark, const uint8_t* dval, uint32_t dstamp,
                        const float* q, int ef, int k,
                        std::vector<uint32_t>& vis, uint32_t& st,
                        int32_t* oi, float* od, uint64_t& cnt) {
    if (g.n <= 0) {
        for (int i = 0; i < k; ++i) { oi[i] = -1; od[i] = 1e30f; }
        return;
    }
    int32_t curr = descend(g, X, q, cnt);
    stamp_next(vis, st);
    MinQ cand;
    MaxQ top;
    vis[curr] = st;
    float d0 = l2_sq(q, vec(g, X, curr), g.dim, cnt);
    cand.push({d0, curr});
    if (pass_twotier16(curr, ver16, b16, d16, ov_off, ov_b, ov_d, ov_ext_idx, dmark, dval, dstamp)) {
        top.push({d0, curr});
    }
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
                if (pass_twotier16(v, ver16, b16, d16, ov_off, ov_b, ov_d, ov_ext_idx, dmark, dval, dstamp)) {
                    top.push({d, v});
                    if ((int)top.size() > ef) top.pop();
                    if ((int)top.size() >= ef) lb = top.top().first;
                }
            }
        }
    }
    finish(top, k, g, oi, od);
}

void s_inline_twotier32(const Graph& g, const float* X,
                        int32_t ver_id,
                        const int32_t* birth, const int32_t* death,
                        const int32_t* ov_off, const int32_t* ov_b, const int32_t* ov_d,
                        const uint32_t* dmark, const uint8_t* dval, uint32_t dstamp,
                        const float* q, int ef, int k,
                        std::vector<uint32_t>& vis, uint32_t& st,
                        int32_t* oi, float* od, uint64_t& cnt) {
    int32_t curr = descend(g, X, q, cnt);
    stamp_next(vis, st);
    MinQ cand;
    MaxQ top;
    vis[curr] = st;
    float d0 = l2_sq(q, vec(g, X, curr), g.dim, cnt);
    cand.push({d0, curr});
    if (pass_twotier32(curr, ver_id, birth, death, ov_off, ov_b, ov_d, dmark, dval, dstamp)) {
        top.push({d0, curr});
    }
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
                if (pass_twotier32(v, ver_id, birth, death, ov_off, ov_b, ov_d, dmark, dval, dstamp)) {
                    top.push({d, v});
                    if ((int)top.size() > ef) top.pop();
                    if ((int)top.size() >= ef) lb = top.top().first;
                }
            }
        }
    }
    finish(top, k, g, oi, od);
}

// Dispatch one query against (Graph, SegmentVis, slot) using pre-allocated worker scratch
inline void search_seg_vis_one(const Graph& g, const SegmentVis& sv, int32_t slot,
                               const float* X, const float* q, int ef, int k,
                               std::vector<uint32_t>& vis, uint32_t& st,
                               std::vector<uint32_t>& dmark, std::vector<uint8_t>& dval, uint32_t& dstamp,
                               int32_t* oi, float* od, uint64_t& cnt) {
    if (sv.mode == 0 || !sv.is_slot_nonempty(slot)) {
        for (int i = 0; i < k; ++i) { oi[i] = -1; od[i] = 1e30f; }
        return;
    }
    if (sv.mode == 1) {
        s_inline(g, X, nullptr, q, ef, k, vis, st, oi, od, cnt);
        return;
    }
    if (sv.mode == 2) {
        const uint64_t* bm = sv.dense_bits.data() + (size_t)slot * sv.words;
        s_inline(g, X, bm, q, ef, k, vis, st, oi, od, cnt);
        return;
    }
    // mode == 3: twotier16
    uint16_t ver16 = 0;
    const uint32_t* dm_ptr = nullptr;
    const uint8_t* dv_ptr = nullptr;
    if (slot >= 0) {
        ver16 = (uint16_t)slot;
    } else {
        int bi = -slot - 1;
        ver16 = sv.br_base_ver16[bi];
        int32_t a0 = sv.br_add_off[bi], a1 = sv.br_add_off[bi + 1];
        int32_t r0 = sv.br_rem_off[bi], r1 = sv.br_rem_off[bi + 1];
        if (a1 > a0 || r1 > r0) {
            stamp_next(dmark, dstamp);
            for (int32_t p = a0; p < a1; ++p) { int32_t u = sv.br_add_lids[p]; dmark[u] = dstamp; dval[u] = 1; }
            for (int32_t p = r0; p < r1; ++p) { int32_t u = sv.br_rem_lids[p]; dmark[u] = dstamp; dval[u] = 0; }
            dm_ptr = dmark.data();
            dv_ptr = dval.data();
        }
    }
    s_inline_twotier16(
        g, X, ver16,
        sv.b16.data(), sv.d16.data(),
        sv.ov_off.data(), sv.ov_b.empty() ? nullptr : sv.ov_b.data(),
        sv.ov_d.empty() ? nullptr : sv.ov_d.data(),
        sv.ov_ext.data(),
        dm_ptr, dv_ptr, dstamp, q, ef, k, vis, st, oi, od, cnt);
}

// ============================================================================
// AVX-512 SQ8 Quantized L2 Kernel (1 B/dim uint8_t vectors for R6)
// ============================================================================
inline float l2_sq_sq8(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int dim, uint64_t& cnt) {
    ++cnt;
#ifdef __AVX512BW__
    __m512i acc = _mm512_setzero_si512();
    int i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m256i va8 = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i vb8 = _mm256_loadu_si256((const __m256i*)(b + i));
        __m512i va16 = _mm512_cvtepu8_epi16(va8);
        __m512i vb16 = _mm512_cvtepu8_epi16(vb8);
        __m512i diff = _mm512_sub_epi16(va16, vb16);
        __m512i sq = _mm512_madd_epi16(diff, diff);
        acc = _mm512_add_epi32(acc, sq);
    }
    int32_t sum = _mm512_reduce_add_epi32(acc);
    for (; i < dim; ++i) {
        int32_t d = (int32_t)a[i] - (int32_t)b[i];
        sum += d * d;
    }
    return (float)sum;
#else
    int32_t sum = 0;
    for (int i = 0; i < dim; ++i) {
        int32_t d = (int32_t)a[i] - (int32_t)b[i];
        sum += d * d;
    }
    return (float)sum;
#endif
}

inline const uint8_t* vec_u8(const Graph& g, const uint8_t* X8, int32_t v) {
    return X8 + (size_t)g.gid[v] * g.dim;
}

int32_t descend_sq8(const Graph& g, const uint8_t* X8, const uint8_t* q8, uint64_t& cnt) {
    int32_t curr = g.enterpoint;
    float cd = l2_sq_sq8(q8, vec_u8(g, X8, curr), g.dim, cnt);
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
                float d = l2_sq_sq8(q8, vec_u8(g, X8, nb), g.dim, cnt);
                if (d < cd) { cd = d; curr = nb; changed = true; }
            }
        }
    }
    return curr;
}

struct TopCmpGid {
    const int32_t* gid;
    // Max-heap comparator: returns true if a is BETTER than b (smaller dist, or equal dist & smaller gid),
    // so the WORST element stays at top.top(). Matches exact SQ8 GT tie-break.
    bool operator()(const P& a, const P& b) const {
        if (a.first != b.first) return a.first < b.first;
        return gid[a.second] < gid[b.second];
    }
};

using MaxQGid = std::priority_queue<P, std::vector<P>, TopCmpGid>;

void finish_gid_heap(MaxQGid& top, int k, const Graph& g, int32_t* oi, float* od) {
    std::vector<P> r;
    r.reserve(top.size());
    while (!top.empty()) { r.push_back(top.top()); top.pop(); }
    std::sort(r.begin(), r.end(), [&](const P& a, const P& b) {
        if (a.first != b.first) return a.first < b.first;
        return g.gid[a.second] < g.gid[b.second];
    });
    int c = std::min(k, (int)r.size());
    for (int i = 0; i < c; ++i) { oi[i] = g.gid[r[i].second]; od[i] = r[i].first; }
    for (int i = c; i < k; ++i) { oi[i] = -1; od[i] = 1e30f; }
}

void s_inline_sq8(const Graph& g, const uint8_t* X8, const uint64_t* f, const uint8_t* q8,
                  int ef, int k, std::vector<uint32_t>& vis, uint32_t& st,
                  int32_t* oi, float* od, uint64_t& cnt) {
    if (g.n <= 0) {
        for (int i = 0; i < k; ++i) { oi[i] = -1; od[i] = 1e30f; }
        return;
    }
    int32_t curr = descend_sq8(g, X8, q8, cnt);
    stamp_next(vis, st);
    TopCmpGid tcmp{g.gid.data()};
    MinQ cand; MaxQGid top(tcmp);
    vis[curr] = st;
    float d0 = l2_sq_sq8(q8, vec_u8(g, X8, curr), g.dim, cnt);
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
            if (j + 2 < deg) __builtin_prefetch(vec_u8(g, X8, nb[j + 2]), 0, 1);
            float d = l2_sq_sq8(q8, vec_u8(g, X8, v), g.dim, cnt);
            bool admit = ((int)top.size() < ef) || (d < lb) ||
                         (d == lb && g.gid[v] < g.gid[top.top().second]);
            if (admit) {
                cand.push({d, v});
                if (pass(f, v)) {
                    top.push({d, v});
                    if ((int)top.size() > ef) top.pop();
                    if ((int)top.size() >= ef) lb = top.top().first;
                }
            }
        }
    }
    finish_gid_heap(top, k, g, oi, od);
}

void s_inline_sq8_twotier16(const Graph& g, const uint8_t* X8,
                            uint16_t ver16,
                            const uint16_t* b16, const uint16_t* d16,
                            const int32_t* ov_off, const uint16_t* ov_b, const uint16_t* ov_d,
                            const int32_t* ov_ext_idx,
                            const uint32_t* dmark, const uint8_t* dval, uint32_t dstamp,
                            const uint8_t* q8, int ef, int k,
                            std::vector<uint32_t>& vis, uint32_t& st,
                            int32_t* oi, float* od, uint64_t& cnt) {
    if (g.n <= 0) {
        for (int i = 0; i < k; ++i) { oi[i] = -1; od[i] = 1e30f; }
        return;
    }
    int32_t curr = descend_sq8(g, X8, q8, cnt);
    stamp_next(vis, st);
    TopCmpGid tcmp{g.gid.data()};
    MinQ cand; MaxQGid top(tcmp);
    vis[curr] = st;
    float d0 = l2_sq_sq8(q8, vec_u8(g, X8, curr), g.dim, cnt);
    cand.push({d0, curr});
    if (pass_twotier16(curr, ver16, b16, d16, ov_off, ov_b, ov_d, ov_ext_idx, dmark, dval, dstamp)) {
        top.push({d0, curr});
    }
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
            if (j + 2 < deg) __builtin_prefetch(vec_u8(g, X8, nb[j + 2]), 0, 1);
            float d = l2_sq_sq8(q8, vec_u8(g, X8, v), g.dim, cnt);
            bool admit = ((int)top.size() < ef) || (d < lb) ||
                         (d == lb && g.gid[v] < g.gid[top.top().second]);
            if (admit) {
                cand.push({d, v});
                if (pass_twotier16(v, ver16, b16, d16, ov_off, ov_b, ov_d, ov_ext_idx, dmark, dval, dstamp)) {
                    top.push({d, v});
                    if ((int)top.size() > ef) top.pop();
                    if ((int)top.size() >= ef) lb = top.top().first;
                }
            }
        }
    }
    finish_gid_heap(top, k, g, oi, od);
}

// ============================================================================
// Exact 1-D DP Helpers (T1)
// ============================================================================
int64_t dp_min_nodes_cpp(int n, const int64_t* U, const int64_t* M, double s_star,
                         std::vector<int32_t>& out_l, std::vector<int32_t>& out_r) {
    const int64_t INF = (1LL << 60);
    std::vector<int64_t> dp(n + 1, INF);
    std::vector<int32_t> parent(n + 1, -1);
    dp[0] = 0;
    const double eps = 1e-12;
    for (int r = 0; r < n; ++r) {
        int64_t best_val = INF;
        int32_t best_l = r;
        for (int l = 0; l <= r; ++l) {
            int64_t u = U[(size_t)l * n + r];
            int64_t m = M[(size_t)l * n + r];
            double sh = (double)m / (double)std::max<int64_t>(1, u);
            if (sh + eps >= s_star || l == r) {
                int64_t c = dp[l] + u;
                if (c < best_val) { best_val = c; best_l = l; }
            }
        }
        dp[r + 1] = best_val;
        parent[r + 1] = best_l;
    }
    out_l.clear(); out_r.clear();
    int cur = n;
    while (cur > 0) {
        int l = parent[cur];
        out_l.push_back(l);
        out_r.push_back(cur - 1);
        cur = l;
    }
    std::reverse(out_l.begin(), out_l.end());
    std::reverse(out_r.begin(), out_r.end());
    return dp[n];
}

void dp_lagrangian_cpp(int n, const int64_t* U, const double* cost, double lam,
                       double& total_cost_out, int64_t& total_nodes_out,
                       std::vector<int32_t>& out_l, std::vector<int32_t>& out_r) {
    const double INF = 1e300;
    std::vector<double> dp(n + 1, INF);
    std::vector<int64_t> ndp(n + 1, 0);
    std::vector<int32_t> parent(n + 1, -1);
    dp[0] = 0.0;
    for (int r = 0; r < n; ++r) {
        double best_v = INF;
        int32_t best_l = r;
        for (int l = 0; l <= r; ++l) {
            size_t idx = (size_t)l * n + r;
            double v = dp[l] + cost[idx] + lam * (double)U[idx];
            if (v < best_v) { best_v = v; best_l = l; }
        }
        dp[r + 1] = best_v;
        ndp[r + 1] = ndp[best_l] + U[(size_t)best_l * n + r];
        parent[r + 1] = best_l;
    }
    out_l.clear(); out_r.clear();
    int cur = n;
    double tc = 0.0;
    while (cur > 0) {
        int l = parent[cur];
        out_l.push_back(l);
        out_r.push_back(cur - 1);
        tc += cost[(size_t)l * n + (cur - 1)];
        cur = l;
    }
    std::reverse(out_l.begin(), out_l.end());
    std::reverse(out_r.begin(), out_r.end());
    total_cost_out = tc;
    total_nodes_out = ndp[n];
}

// ============================================================================
// Faithful OrpheusDB (PVLDB'17 §4.2) LyreSplit Recursive Helper
// ============================================================================
// Tests stop condition: |R| * |V| < |E| / delta (equivalently delta * |R| * |V| < |E|).
// If not satisfied, considers all parent-child edges (k, k+1) with overlap w(k, k+1) <= delta * |R|,
// picking the edge minimizing |V_left - V_right| (OrpheusDB §4.2 p. 1137), tie-breaking on smallest
// overlap then smallest k.
void lyresplit_orpheus_recurse(int n, const int64_t* U,
                               const int64_t* pref_v, const int64_t* pref_e,
                               const int64_t* adj_overlap,
                               int l, int r, double delta,
                               std::vector<std::pair<int32_t, int32_t>>& out) {
    if (l >= r) {
        out.push_back({l, r});
        return;
    }
    int64_t R = U[(size_t)l * n + r];
    int64_t V = pref_v[r + 1] - pref_v[l];
    int64_t E = pref_e[r + 1] - pref_e[l];
    // OrpheusDB §4.2 stop test: |R| * |V| < |E| / delta  <=>  delta * |R| * |V| < |E|
    if (delta * (double)R * (double)V < (double)E - 1e-9) {
        out.push_back({l, r});
        return;
    }
    double ov_thresh = delta * (double)R + 1e-9;
    int best_k = -1;
    int64_t best_vdiff = (1LL << 60);
    int64_t best_ov = (1LL << 60);
    for (int k = l; k < r; ++k) {
        int64_t ov = adj_overlap[k];
        if ((double)ov <= ov_thresh) {
            int64_t vl = pref_v[k + 1] - pref_v[l];
            int64_t vr = pref_v[r + 1] - pref_v[k + 1];
            int64_t vdiff = std::llabs(vl - vr);
            if (vdiff < best_vdiff || (vdiff == best_vdiff && ov < best_ov)) {
                best_vdiff = vdiff;
                best_ov = ov;
                best_k = k;
            }
        }
    }
    if (best_k < 0) {
        // Rebirth edge case: Lemma 1 assumes no cross-version diff; if no adjacent edge qualifies, stop cleanly.
        out.push_back({l, r});
        return;
    }
    lyresplit_orpheus_recurse(n, U, pref_v, pref_e, adj_overlap, l, best_k, delta, out);
    lyresplit_orpheus_recurse(n, U, pref_v, pref_e, adj_overlap, best_k + 1, r, delta, out);
}

// ============================================================================
// Real C++ Branch Registry & Serving Segment for R4 Lifecycle Ops
// ============================================================================
struct BranchRec {
    int32_t branch_id = -1;
    int32_t parent_vid = -1;
    int32_t parent_slot = -1;
    int32_t slot = -1;
    bool deleted = false;
    bool merged = false;
    std::vector<int32_t> add_gids;
    std::vector<int32_t> rem_gids;
};

static constexpr int32_t SERVING_INVALID_SLOT = -2147483647 - 1;  // INT32_MIN

// Minimal self-contained SHA-256 for exact SegmentVis content digest
struct Sha256Ctx {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint64_t bitlen = 0;
    uint8_t buf[64]{};
    size_t buflen = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)block[4 * i] << 24) | ((uint32_t)block[4 * i + 1] << 16)
                 | ((uint32_t)block[4 * i + 2] << 8) | (uint32_t)block[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        bitlen += (uint64_t)len * 8ULL;
        if (buflen > 0) {
            size_t take = std::min(len, 64 - buflen);
            std::memcpy(buf + buflen, p, take);
            buflen += take;
            p += take;
            len -= take;
            if (buflen == 64) { transform(buf); buflen = 0; }
        }
        while (len >= 64) { transform(p); p += 64; len -= 64; }
        if (len > 0) { std::memcpy(buf, p, len); buflen = len; }
    }

    void final_hex(char out_hex[65]) {
        buf[buflen++] = 0x80;
        if (buflen > 56) {
            std::memset(buf + buflen, 0, 64 - buflen);
            transform(buf);
            buflen = 0;
        }
        std::memset(buf + buflen, 0, 56 - buflen);
        for (int i = 0; i < 8; ++i) buf[63 - i] = (uint8_t)((bitlen >> (8 * i)) & 0xFFu);
        transform(buf);
        static const char* HEX = "0123456789abcdef";
        for (int i = 0; i < 8; ++i) {
            uint32_t v = state[i];
            for (int j = 7; j >= 0; --j) {
                out_hex[i * 8 + (7 - j)] = HEX[(v >> (4 * j)) & 0xFu];
            }
        }
        out_hex[64] = '\0';
    }
};

struct BranchRegistry {
    std::shared_mutex mtx;
    std::unordered_map<int32_t, BranchRec> branches;
};

struct ServingSeg {
    std::shared_mutex rw_mtx;
    Graph* gp = nullptr;
    SegmentVis* vis = nullptr;
    BranchRegistry reg;
    std::vector<int32_t> ver_to_slot;  // global stable vid -> slot (SERVING_INVALID_SLOT if deleted/unassigned)
    std::vector<uint8_t> ver_alive;    // global stable vid -> 1 if live, 0 if deleted/unassigned (supports negative packed branch slots!)
    std::vector<int32_t> ver_ef;       // global stable vid -> calibrated ef (-1 if uncalibrated)
    uint64_t write_epoch = 0;          // monotonic writer counter for single-writer guard on async shadow publication

    int64_t meta_allocated_bytes() const {
        int64_t b = (int64_t)sizeof(ServingSeg)
                  + (int64_t)ver_to_slot.capacity() * (int64_t)sizeof(int32_t)
                  + (int64_t)ver_alive.capacity() * (int64_t)sizeof(uint8_t)
                  + (int64_t)ver_ef.capacity() * (int64_t)sizeof(int32_t);
        b += (int64_t)reg.branches.bucket_count() * (int64_t)sizeof(void*);
        for (const auto& kv : reg.branches) {
            b += (int64_t)sizeof(BranchRec) + (int64_t)sizeof(int32_t) + 2 * (int64_t)sizeof(void*);
            b += (int64_t)kv.second.add_gids.capacity() * (int64_t)sizeof(int32_t);
            b += (int64_t)kv.second.rem_gids.capacity() * (int64_t)sizeof(int32_t);
        }
        return b;
    }

    ~ServingSeg() {
        delete gp;
        delete vis;
    }
};

}  // namespace

extern "C" {

// ----------------------------------------------------------------------------
// Reference U_h search via hnswlib::searchKnn (RAW uncounted AVX-512 L2!)
// ----------------------------------------------------------------------------
void l3hs_native_search(void* p, const float* Q, int nq, int dim, int ef, int k,
                        int32_t* oi, float* od, double* qs) {
    auto* ix = static_cast<Idx*>(p);
    // Swap to uncounted raw L2Space so U_h pays ZERO build-distance counting overhead
    auto saved_fn = ix->alg->fstdistfunc_;
    auto saved_param = ix->alg->dist_func_param_;
    ix->alg->fstdistfunc_ = ix->raw_space->get_dist_func();
    ix->alg->dist_func_param_ = ix->raw_space->get_dist_func_param();
    ix->alg->setEf(ef);
    for (int i = 0; i < nq; ++i) {
        auto t0 = Clock::now();
        auto r = ix->alg->searchKnn(Q + (size_t)i * dim, k);
        qs[i] = std::chrono::duration<double>(Clock::now() - t0).count();
        while ((int)r.size() > k) r.pop();
        int c = (int)r.size();
        for (int j = k - 1; j >= c; --j) { oi[(size_t)i * k + j] = -1; od[(size_t)i * k + j] = 1e30f; }
        for (int j = c - 1; j >= 0; --j) {
            oi[(size_t)i * k + j] = (int32_t)r.top().second;
            od[(size_t)i * k + j] = r.top().first;
            r.pop();
        }
    }
    ix->alg->fstdistfunc_ = saved_fn;
    ix->alg->dist_func_param_ = saved_param;
}

// ----------------------------------------------------------------------------
// Packed C++ SegmentVis Lifecycle & Search API
// ----------------------------------------------------------------------------
void* espalier_vis_create_empty() {
    auto* sv = new SegmentVis();
    sv->mode = 0;
    return sv;
}

void* espalier_vis_create_unfiltered(int n_nodes) {
    auto* sv = new SegmentVis();
    sv->mode = 1;
    sv->n_nodes = n_nodes;
    sv->n_versions = 1;
    return sv;
}

void* espalier_vis_create_dense(int n_nodes, int n_vers, int words,
                            const uint64_t* bits, const uint8_t* nonempty) {
    auto* sv = new SegmentVis();
    sv->mode = 2;
    sv->n_nodes = n_nodes;
    sv->n_versions = n_vers;
    sv->n_spine = n_vers;
    sv->words = words;
    size_t tot = (size_t)n_vers * (size_t)words;
    sv->dense_bits.assign(bits, bits + tot);
    if (nonempty) sv->slot_nonempty.assign(nonempty, nonempty + n_vers);
    sv->shrink_exact();
    return sv;
}

void* espalier_vis_create_twotier16(
    int n_nodes, int n_spine, int n_vers,
    const uint16_t* b16, const uint16_t* d16,
    const int32_t* ov_off, int n_ov_off,
    const uint16_t* ov_b, const uint16_t* ov_d, int n_ov,
    const int32_t* ov_ext, int n_ov_ext,
    const uint16_t* br_base, int n_br,
    const int32_t* br_add_off, const int32_t* br_add_lids, int n_br_add,
    const int32_t* br_rem_off, const int32_t* br_rem_lids, int n_br_rem,
    const uint8_t* nonempty) {
    auto* sv = new SegmentVis();
    sv->mode = 3;
    sv->n_nodes = n_nodes;
    sv->n_spine = n_spine;
    sv->n_versions = n_vers;
    sv->b16.assign(b16, b16 + n_nodes);
    sv->d16.assign(d16, d16 + n_nodes);
    sv->ov_off.assign(ov_off, ov_off + n_ov_off);
    if (n_ov > 0 && ov_b && ov_d) {
        sv->ov_b.assign(ov_b, ov_b + n_ov);
        sv->ov_d.assign(ov_d, ov_d + n_ov);
    }
    sv->ov_ext.assign(ov_ext, ov_ext + n_ov_ext);
    if (n_br > 0) {
        sv->br_base_ver16.assign(br_base, br_base + n_br);
        sv->br_add_off.assign(br_add_off, br_add_off + n_br + 1);
        if (n_br_add > 0 && br_add_lids) sv->br_add_lids.assign(br_add_lids, br_add_lids + n_br_add);
        sv->br_rem_off.assign(br_rem_off, br_rem_off + n_br + 1);
        if (n_br_rem > 0 && br_rem_lids) sv->br_rem_lids.assign(br_rem_lids, br_rem_lids + n_br_rem);
    }
    if (nonempty) sv->slot_nonempty.assign(nonempty, nonempty + n_vers);
    sv->shrink_exact();
    return sv;
}

void espalier_vis_free(void* vp) { delete static_cast<SegmentVis*>(vp); }

int64_t espalier_vis_bytes(void* vp) {
    if (!vp) return 0;
    return static_cast<SegmentVis*>(vp)->allocated_bytes();
}

int espalier_vis_sizeof() { return (int)sizeof(SegmentVis); }

// Exact SHA-256 over ALL actual SegmentVis mask/interval/branch buffers
void espalier_vis_sha256(void* vp, char* hex65_out) {
    Sha256Ctx ctx;
    if (!vp) {
        int32_t zero = 0;
        ctx.update(&zero, sizeof(zero));
        ctx.final_hex(hex65_out);
        return;
    }
    const SegmentVis& sv = *static_cast<SegmentVis*>(vp);
    auto feed_vec = [&](const auto& v) {
        uint64_t sz = (uint64_t)v.size();
        ctx.update(&sz, sizeof(sz));
        if (sz > 0) ctx.update(v.data(), sz * sizeof(v[0]));
    };
    int32_t hdr[5] = {sv.mode, sv.n_nodes, sv.n_versions, sv.words, sv.n_spine};
    ctx.update(hdr, sizeof(hdr));
    feed_vec(sv.dense_bits);
    feed_vec(sv.b16);
    feed_vec(sv.d16);
    feed_vec(sv.ov_off);
    feed_vec(sv.ov_b);
    feed_vec(sv.ov_d);
    feed_vec(sv.ov_ext);
    feed_vec(sv.br_base_ver16);
    feed_vec(sv.br_add_off);
    feed_vec(sv.br_add_lids);
    feed_vec(sv.br_rem_off);
    feed_vec(sv.br_rem_lids);
    feed_vec(sv.slot_nonempty);
    ctx.final_hex(hex65_out);
}

// Materialize ACORN's uint8_t[n_nodes] query filter directly from a resident SegmentVis
// Returns 0 on success, -1 on invalid arguments or out-of-range slot.
int espalier_vis_fill_u8_filter(void* vp, int32_t slot, uint8_t* out_u8, int n_nodes) {
    if (!vp || !out_u8 || n_nodes < 0) return -1;
    const SegmentVis& sv = *static_cast<SegmentVis*>(vp);
    if (n_nodes == 0) return 0;
    if (sv.mode != 0 && sv.n_nodes != n_nodes) return -1;
    if (sv.mode == 0) {
        std::memset(out_u8, 0, (size_t)n_nodes);
        return 0;
    }
    if (sv.mode == 1) {
        std::memset(out_u8, 1, (size_t)n_nodes);
        return 0;
    }
    if (sv.mode == 2) {
        if (slot < 0 || slot >= sv.n_versions) return -1;
        if (!sv.is_slot_nonempty(slot)) {
            std::memset(out_u8, 0, (size_t)n_nodes);
            return 0;
        }
        const uint64_t* bm = sv.dense_bits.data() + (size_t)slot * sv.words;
        for (int u = 0; u < n_nodes; ++u) {
            out_u8[u] = (uint8_t)((bm[u >> 6] >> (u & 63)) & 1ULL);
        }
        return 0;
    }
    if (sv.mode != 3) return -1;
    // mode == 3: twotier16
    if (slot >= 0) {
        if (slot >= sv.n_spine) return -1;
    } else {
        int bi = -slot - 1;
        if (bi < 0 || bi >= (int)sv.br_base_ver16.size()) return -1;
    }
    if (!sv.is_slot_nonempty(slot)) {
        std::memset(out_u8, 0, (size_t)n_nodes);
        return 0;
    }
    uint16_t ver16 = 0;
    std::vector<uint32_t> dmark;
    std::vector<uint8_t> dval;
    uint32_t dstamp = 1;
    const uint32_t* dm_ptr = nullptr;
    const uint8_t* dv_ptr = nullptr;
    if (slot >= 0) {
        ver16 = (uint16_t)slot;
    } else {
        int bi = -slot - 1;
        ver16 = sv.br_base_ver16[bi];
        int32_t a0 = sv.br_add_off[bi], a1 = sv.br_add_off[bi + 1];
        int32_t r0 = sv.br_rem_off[bi], r1 = sv.br_rem_off[bi + 1];
        if (a1 > a0 || r1 > r0) {
            dmark.assign((size_t)n_nodes, 0);
            dval.assign((size_t)n_nodes, 0);
            for (int32_t p = a0; p < a1; ++p) { int32_t u = sv.br_add_lids[p]; dmark[u] = dstamp; dval[u] = 1; }
            for (int32_t p = r0; p < r1; ++p) { int32_t u = sv.br_rem_lids[p]; dmark[u] = dstamp; dval[u] = 0; }
            dm_ptr = dmark.data();
            dv_ptr = dval.data();
        }
    }
    for (int u = 0; u < n_nodes; ++u) {
        out_u8[u] = pass_twotier16(
            u, ver16, sv.b16.data(), sv.d16.data(), sv.ov_off.data(),
            sv.ov_b.empty() ? nullptr : sv.ov_b.data(),
            sv.ov_d.empty() ? nullptr : sv.ov_d.data(),
            sv.ov_ext.data(), dm_ptr, dv_ptr, dstamp) ? 1 : 0;
    }
    return 0;
}

// Materialized flat C++ RoutingTable API
void* espalier_routing_create(int n_vers, const int32_t* segs, const int32_t* slots) {
    auto* rt = new RoutingTable();
    if (n_vers > 0 && segs && slots) {
        rt->ver_to_seg.assign(segs, segs + n_vers);
        rt->ver_to_slot.assign(slots, slots + n_vers);
    }
    rt->shrink_exact();
    return rt;
}

void espalier_routing_free(void* rtp) { delete static_cast<RoutingTable*>(rtp); }

int64_t espalier_routing_bytes(void* rtp) {
    if (!rtp) return 0;
    return static_cast<RoutingTable*>(rtp)->allocated_bytes();
}

int espalier_routing_sizeof() { return (int)sizeof(RoutingTable); }

void espalier_vis_search_slot(void* gp, void* vp, const float* X, int32_t slot,
                          const float* Q, int nq, int ef, int k, int threads,
                          int32_t* oi, float* od, uint64_t* ndist, double* qsecs);
void espalier_vis_search_sq8_slot(void* gp, void* vp, const uint8_t* X8, int32_t slot,
                              const uint8_t* Q8, int nq, int ef, int k, int threads,
                              int32_t* oi, float* od, uint64_t* ndist, double* qsecs);

void espalier_routing_search_vid(void** graphs, void** vis_ptrs, void* rtp,
                             const float* X, int32_t vid,
                             const float* Q, int nq, int ef, int k, int threads,
                             int32_t* oi, float* od, uint64_t* ndist, double* qsecs) {
    const RoutingTable& rt = *static_cast<RoutingTable*>(rtp);
    if (vid < 0 || vid >= (int32_t)rt.ver_to_seg.size() || rt.ver_to_seg[vid] < 0) {
        for (int i = 0; i < nq * k; ++i) { oi[i] = -1; od[i] = 1e30f; }
        for (int i = 0; i < nq; ++i) { ndist[i] = 0; qsecs[i] = 0.0; }
        return;
    }
    int32_t s = rt.ver_to_seg[vid];
    int32_t slot = rt.ver_to_slot[vid];
    espalier_vis_search_slot(graphs[s], vis_ptrs[s], X, slot, Q, nq, ef, k, threads, oi, od, ndist, qsecs);
}

void espalier_routing_search_sq8_vid(void** graphs, void** vis_ptrs, void* rtp,
                                 const uint8_t* X8, int32_t vid,
                                 const uint8_t* Q8, int nq, int ef, int k, int threads,
                                 int32_t* oi, float* od, uint64_t* ndist, double* qsecs) {
    const RoutingTable& rt = *static_cast<RoutingTable*>(rtp);
    if (vid < 0 || vid >= (int32_t)rt.ver_to_seg.size() || rt.ver_to_seg[vid] < 0) {
        for (int i = 0; i < nq * k; ++i) { oi[i] = -1; od[i] = 1e30f; }
        for (int i = 0; i < nq; ++i) { ndist[i] = 0; qsecs[i] = 0.0; }
        return;
    }
    int32_t s = rt.ver_to_seg[vid];
    int32_t slot = rt.ver_to_slot[vid];
    espalier_vis_search_sq8_slot(graphs[s], vis_ptrs[s], X8, slot, Q8, nq, ef, k, threads, oi, od, ndist, qsecs);
}

void espalier_vis_search_slot(void* gp, void* vp, const float* X, int32_t slot,
                          const float* Q, int nq, int ef, int k, int threads,
                          int32_t* oi, float* od, uint64_t* ndist, double* qsecs) {
    const Graph& g = *static_cast<Graph*>(gp);
    const SegmentVis& sv = *static_cast<SegmentVis*>(vp);
    int dim = g.dim;
    bool need_delta = (sv.mode == 3 && slot < 0 && sv.has_branch_deltas());
    omp_set_num_threads(threads);
#pragma omp parallel
    {
        std::vector<uint32_t> vis((size_t)std::max(1, g.n), 0);
        uint32_t st = 0;
        std::vector<uint32_t> dmark(need_delta ? (size_t)std::max(1, g.n) : 0, 0);
        std::vector<uint8_t> dval(need_delta ? (size_t)std::max(1, g.n) : 0, 0);
        uint32_t dstamp = 0;
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < nq; ++i) {
            uint64_t cnt = 0;
            auto t0 = Clock::now();
            search_seg_vis_one(g, sv, slot, X, Q + (size_t)i * dim, ef, k,
                               vis, st, dmark, dval, dstamp,
                               oi + (size_t)i * k, od + (size_t)i * k, cnt);
            qsecs[i] = std::chrono::duration<double>(Clock::now() - t0).count();
            ndist[i] = cnt;
        }
    }
}

void espalier_vis_search_sq8_slot(void* gp, void* vp, const uint8_t* X8, int32_t slot,
                              const uint8_t* Q8, int nq, int ef, int k, int threads,
                              int32_t* oi, float* od, uint64_t* ndist, double* qsecs) {
    const Graph& g = *static_cast<Graph*>(gp);
    const SegmentVis& sv = *static_cast<SegmentVis*>(vp);
    int dim = g.dim;
    bool need_delta = (sv.mode == 3 && slot < 0 && sv.has_branch_deltas());
    omp_set_num_threads(threads);
#pragma omp parallel
    {
        std::vector<uint32_t> vis((size_t)std::max(1, g.n), 0);
        uint32_t st = 0;
        std::vector<uint32_t> dmark(need_delta ? (size_t)std::max(1, g.n) : 0, 0);
        std::vector<uint8_t> dval(need_delta ? (size_t)std::max(1, g.n) : 0, 0);
        uint32_t dstamp = 0;
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < nq; ++i) {
            uint64_t cnt = 0;
            auto t0 = Clock::now();
            const uint8_t* q8 = Q8 + (size_t)i * dim;
            if (sv.mode == 0 || !sv.is_slot_nonempty(slot)) {
                for (int j = 0; j < k; ++j) { oi[(size_t)i * k + j] = -1; od[(size_t)i * k + j] = 1e30f; }
            } else if (sv.mode == 1) {
                s_inline_sq8(g, X8, nullptr, q8, ef, k, vis, st, oi + (size_t)i * k, od + (size_t)i * k, cnt);
            } else if (sv.mode == 2) {
                const uint64_t* bm = sv.dense_bits.data() + (size_t)slot * sv.words;
                s_inline_sq8(g, X8, bm, q8, ef, k, vis, st, oi + (size_t)i * k, od + (size_t)i * k, cnt);
            } else {
                uint16_t ver16 = 0;
                const uint32_t* dm_ptr = nullptr;
                const uint8_t* dv_ptr = nullptr;
                if (slot >= 0) {
                    ver16 = (uint16_t)slot;
                } else {
                    int bi = -slot - 1;
                    ver16 = sv.br_base_ver16[bi];
                    int32_t a0 = sv.br_add_off[bi], a1 = sv.br_add_off[bi + 1];
                    int32_t r0 = sv.br_rem_off[bi], r1 = sv.br_rem_off[bi + 1];
                    if (a1 > a0 || r1 > r0) {
                        stamp_next(dmark, dstamp);
                        for (int32_t p = a0; p < a1; ++p) { int32_t u = sv.br_add_lids[p]; dmark[u] = dstamp; dval[u] = 1; }
                        for (int32_t p = r0; p < r1; ++p) { int32_t u = sv.br_rem_lids[p]; dmark[u] = dstamp; dval[u] = 0; }
                        dm_ptr = dmark.data();
                        dv_ptr = dval.data();
                    }
                }
                s_inline_sq8_twotier16(
                    g, X8, ver16, sv.b16.data(), sv.d16.data(),
                    sv.ov_off.data(), sv.ov_b.empty() ? nullptr : sv.ov_b.data(),
                    sv.ov_d.empty() ? nullptr : sv.ov_d.data(), sv.ov_ext.data(),
                    dm_ptr, dv_ptr, dstamp, q8, ef, k, vis, st,
                    oi + (size_t)i * k, od + (size_t)i * k, cnt);
            }
            qsecs[i] = std::chrono::duration<double>(Clock::now() - t0).count();
            ndist[i] = cnt;
        }
    }
}

// Native C++ multi-segment / multi-epoch batch search (for time epochs).
// Skips proven-empty epochs in O(1), merges & deduplicates top-k strictly inside C++ (zero Python loop).
void espalier_run_multi_seg_batch(void** graphs, void** vis_ptrs, const int32_t* slots, int n_parts,
                              const float* X, int dim, const float* Q, int nq, int ef, int k, int threads,
                              int32_t* oi, float* od, uint64_t* ndist, double* qsecs) {
    int max_n = 1;
    bool any_delta = false;
    for (int p = 0; p < n_parts; ++p) {
        if (graphs[p]) max_n = std::max(max_n, static_cast<Graph*>(graphs[p])->n);
        if (vis_ptrs[p] && slots[p] < 0 && static_cast<SegmentVis*>(vis_ptrs[p])->has_branch_deltas()) {
            any_delta = true;
        }
    }
    omp_set_num_threads(threads);
#pragma omp parallel
    {
        std::vector<uint32_t> vis((size_t)max_n, 0);
        uint32_t st = 0;
        std::vector<uint32_t> dmark(any_delta ? (size_t)max_n : 0, 0);
        std::vector<uint8_t> dval(any_delta ? (size_t)max_n : 0, 0);
        uint32_t dstamp = 0;
        std::vector<int32_t> tmp_i((size_t)k);
        std::vector<float> tmp_d((size_t)k);
        std::vector<P> merged;
        merged.reserve((size_t)std::max(1, n_parts) * k);
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < nq; ++i) {
            auto t0 = Clock::now();
            const float* q = Q + (size_t)i * dim;
            uint64_t cnt_tot = 0;
            merged.clear();
            for (int p = 0; p < n_parts; ++p) {
                if (!graphs[p] || !vis_ptrs[p]) continue;
                const SegmentVis& sv = *static_cast<SegmentVis*>(vis_ptrs[p]);
                if (!sv.is_slot_nonempty(slots[p])) continue;  // skip proven-empty epochs!
                uint64_t cnt = 0;
                search_seg_vis_one(*static_cast<Graph*>(graphs[p]), sv, slots[p], X, q, ef, k,
                                   vis, st, dmark, dval, dstamp, tmp_i.data(), tmp_d.data(), cnt);
                cnt_tot += cnt;
                for (int j = 0; j < k; ++j) {
                    if (tmp_i[j] >= 0) merged.push_back({tmp_d[j], tmp_i[j]});
                }
            }
            std::sort(merged.begin(), merged.end(), [](const P& a, const P& b) {
                if (a.first != b.first) return a.first < b.first;
                return a.second < b.second;
            });
            // Deduplicate global IDs (needed when partitions overlap)
            int w = 0;
            for (const auto& pr : merged) {
                bool dup = false;
                for (int u = 0; u < w; ++u) {
                    if (oi[(size_t)i * k + u] == pr.second) { dup = true; break; }
                }
                if (!dup) {
                    oi[(size_t)i * k + w] = pr.second;
                    od[(size_t)i * k + w] = pr.first;
                    if (++w >= k) break;
                }
            }
            for (int j = w; j < k; ++j) {
                oi[(size_t)i * k + j] = -1;
                od[(size_t)i * k + j] = 1e30f;
            }
            qsecs[i] = std::chrono::duration<double>(Clock::now() - t0).count();
            ndist[i] = cnt_tot;
        }
    }
}

// ----------------------------------------------------------------------------
// Native C++ T1 Solvers + Faithful R2 Ablation Solvers
// ----------------------------------------------------------------------------
void espalier_compute_union_matrix(int n, const int64_t* offsets, const int32_t* flat_chunks,
                               int32_t max_chunk_id, int64_t* U_out, int64_t* M_out, double* ms_out) {
    auto t0 = Clock::now();
    std::vector<int32_t> last_seen((size_t)max_chunk_id + 1, -1);
    std::vector<int64_t> prev_col(n, 0);
    std::vector<int64_t> diff(n + 1, 0);
    std::vector<int64_t> sizes(n, 0);
    for (int i = 0; i < n; ++i) sizes[i] = offsets[i + 1] - offsets[i];

    for (int r = 0; r < n; ++r) {
        std::fill(diff.begin(), diff.begin() + r + 2, 0);
        int64_t s = offsets[r], e = offsets[r + 1];
        for (int64_t k = s; k < e; ++k) {
            int32_t x = flat_chunks[k];
            int32_t p = last_seen[x];
            diff[p + 1] += 1;
            diff[r + 1] -= 1;
            last_seen[x] = r;
        }
        int64_t run = 0;
        for (int l = 0; l <= r; ++l) {
            run += diff[l];
            int64_t val = prev_col[l] + run;
            prev_col[l] = val;
            U_out[(size_t)l * n + r] = val;
        }
        int64_t cur_min = sizes[r];
        M_out[(size_t)r * n + r] = cur_min;
        for (int l = r - 1; l >= 0; --l) {
            if (sizes[l] < cur_min) cur_min = sizes[l];
            M_out[(size_t)l * n + r] = cur_min;
        }
    }
    *ms_out = std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;
}

void espalier_solve_minmax(int n, const int64_t* U, const int64_t* M, int64_t C_max, int /*iters*/,
                       int32_t* seg_l, int32_t* seg_r, int32_t* n_segs,
                       double* s_star_out, int64_t* total_nodes_out, double* solver_ms_out) {
    auto t0 = Clock::now();
    std::vector<int32_t> best_l, best_r, tmp_l, tmp_r;
    if (U[n - 1] > C_max) {
        seg_l[0] = 0; seg_r[0] = n - 1; *n_segs = 1;
        *s_star_out = (double)M[n - 1] / (double)std::max<int64_t>(1, U[n - 1]);
        *total_nodes_out = U[n - 1];
        *solver_ms_out = std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;
        return;
    }
    int64_t n1 = dp_min_nodes_cpp(n, U, M, 1.0, best_l, best_r);
    if (n1 <= C_max) {
        *n_segs = (int32_t)best_l.size();
        for (int i = 0; i < *n_segs; ++i) { seg_l[i] = best_l[i]; seg_r[i] = best_r[i]; }
        *s_star_out = 1.0; *total_nodes_out = n1;
        *solver_ms_out = std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;
        return;
    }
    std::vector<double> cands;
    cands.reserve((size_t)n * (n + 1) / 2);
    double s0 = (double)M[n - 1] / (double)std::max<int64_t>(1, U[n - 1]);
    for (int l = 0; l < n; ++l) {
        for (int r = l; r < n; ++r) {
            double sh = (double)M[(size_t)l * n + r] / (double)std::max<int64_t>(1, U[(size_t)l * n + r]);
            if (sh >= s0 - 1e-12) cands.push_back(sh);
        }
    }
    std::sort(cands.begin(), cands.end());
    cands.erase(std::unique(cands.begin(), cands.end(), [](double a, double b) { return std::fabs(a - b) <= 1e-12; }), cands.end());

    int lo = 0, hi = (int)cands.size() - 1;
    int64_t best_nodes = U[n - 1];
    best_l = {0}; best_r = {n - 1};
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        int64_t nd = dp_min_nodes_cpp(n, U, M, cands[mid], tmp_l, tmp_r);
        if (nd <= C_max) {
            best_nodes = nd;
            best_l.swap(tmp_l);
            best_r.swap(tmp_r);
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    double actual_min = 1.0;
    *n_segs = (int32_t)best_l.size();
    for (int i = 0; i < *n_segs; ++i) {
        seg_l[i] = best_l[i]; seg_r[i] = best_r[i];
        double sh = (double)M[(size_t)best_l[i] * n + best_r[i]] /
                    (double)std::max<int64_t>(1, U[(size_t)best_l[i] * n + best_r[i]]);
        if (sh < actual_min) actual_min = sh;
    }
    *s_star_out = actual_min;
    *total_nodes_out = best_nodes;
    *solver_ms_out = std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;
}

// Branch-inclusive Lagrangian 1-D DP: grp_term[i] = sum_{v in G_i} w_v * |C_v|^(-alpha)
void espalier_solve_weighted_dp_grp(int n, const int64_t* U, const double* grp_term,
                                int64_t C_max, double alpha, int iters,
                                int32_t* seg_l, int32_t* seg_r, int32_t* n_segs,
                                double* exp_cost_out, int64_t* total_nodes_out, double* lam_out, double* solver_ms_out) {
    auto t0 = Clock::now();
    std::vector<double> pref(n + 1, 0.0);
    for (int i = 0; i < n; ++i) pref[i + 1] = pref[i] + grp_term[i];
    std::vector<double> cost((size_t)n * n, 0.0);
    for (int l = 0; l < n; ++l) {
        for (int r = l; r < n; ++r) {
            double u = (double)std::max<int64_t>(1, U[(size_t)l * n + r]);
            cost[(size_t)l * n + r] = std::pow(u, alpha) * (pref[r + 1] - pref[l]);
        }
    }
    std::vector<int32_t> best_l, best_r, tmp_l, tmp_r;
    double c0 = 0.0; int64_t n0 = 0;
    dp_lagrangian_cpp(n, U, cost.data(), 0.0, c0, n0, best_l, best_r);
    if (n0 <= C_max) {
        *n_segs = (int32_t)best_l.size();
        for (int i = 0; i < *n_segs; ++i) { seg_l[i] = best_l[i]; seg_r[i] = best_r[i]; }
        *exp_cost_out = c0; *total_nodes_out = n0; *lam_out = 0.0;
        *solver_ms_out = std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;
        return;
    }
    double best_c = cost[n - 1], best_lam = 1e18;
    int64_t best_n = U[n - 1];
    best_l = {0}; best_r = {n - 1};
    double hi = 1e-6;
    for (int k = 0; k < 48; ++k) {
        double c_ = 0.0; int64_t n_ = 0;
        dp_lagrangian_cpp(n, U, cost.data(), hi, c_, n_, tmp_l, tmp_r);
        if (n_ <= C_max) {
            best_c = c_; best_n = n_; best_lam = hi;
            best_l.swap(tmp_l); best_r.swap(tmp_r);
            break;
        }
        hi *= 4.0;
    }
    double lo = 0.0;
    for (int it = 0; it < iters; ++it) {
        double mid = 0.5 * (lo + hi);
        double c_ = 0.0; int64_t n_ = 0;
        dp_lagrangian_cpp(n, U, cost.data(), mid, c_, n_, tmp_l, tmp_r);
        if (n_ <= C_max) {
            if (c_ < best_c || (c_ == best_c && n_ < best_n)) {
                best_c = c_; best_n = n_; best_lam = mid;
                best_l.swap(tmp_l); best_r.swap(tmp_r);
            }
            hi = mid;
        } else {
            lo = mid;
        }
    }
    *n_segs = (int32_t)best_l.size();
    for (int i = 0; i < *n_segs; ++i) { seg_l[i] = best_l[i]; seg_r[i] = best_r[i]; }
    *exp_cost_out = best_c; *total_nodes_out = best_n; *lam_out = best_lam;
    *solver_ms_out = std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;
}

void espalier_solve_weighted_dp(int n, const int64_t* U, const int64_t* sizes, const double* weights,
                            int64_t C_max, double alpha, int iters,
                            int32_t* seg_l, int32_t* seg_r, int32_t* n_segs,
                            double* exp_cost_out, int64_t* total_nodes_out, double* lam_out, double* solver_ms_out) {
    std::vector<double> grp_term(n);
    for (int i = 0; i < n; ++i) {
        grp_term[i] = weights[i] * std::pow((double)std::max<int64_t>(1, sizes[i]), -alpha);
    }
    espalier_solve_weighted_dp_grp(n, U, grp_term.data(), C_max, alpha, iters,
                               seg_l, seg_r, n_segs, exp_cost_out, total_nodes_out, lam_out, solver_ms_out);
}

// Faithful SIEVE GreedyRatio (PVLDB'25 Def. 4.7-4.8, Problem 1, §4.3 & §7.1):
// - Includes base union index I_inf = [0, n-1]
// - Uses min(gamma_bf * |C_v|, log(|U(h)|) * (|U(h)| / |C_v|)^cor_exp) in BOTH benefit & routing!
// - Evaluates ALL individual versions (spine + attached branches) in their spine slots
// - Charges each candidate span's incremental A_full byte cost span_bytes[l, r] against budget_bytes
void espalier_solve_sieve_greedy_v2(
    int n, const int64_t* U, const int64_t* span_bytes,
    int n_vers, const int32_t* ver_slot, const int64_t* ver_size, const double* ver_weight,
    int64_t budget_bytes, double cor_exp, double gamma_bf, int max_segs,
    int32_t* seg_l, int32_t* seg_r, int32_t* n_segs,
    uint8_t* use_bf_out,
    double* exp_cost_out, int64_t* total_nodes_out, int64_t* total_bytes_out, double* solver_ms_out) {
    auto t0 = Clock::now();
    // Group version indices by spine slot for fast span iteration
    std::vector<std::vector<int>> slot_vers((size_t)n);
    for (int v = 0; v < n_vers; ++v) {
        int s = ver_slot[v];
        if (s >= 0 && s < n) slot_vers[s].push_back(v);
    }

    std::vector<double> inv_sz_pow(n_vers);
    std::vector<double> bf_cost(n_vers);
    for (int v = 0; v < n_vers; ++v) {
        double sz = (double)std::max<int64_t>(1, ver_size[v]);
        inv_sz_pow[v] = std::pow(sz, -cor_exp);
        bf_cost[v] = gamma_bf * sz;
    }

    std::vector<double> span_fac((size_t)n * n, 0.0);
    for (int l = 0; l < n; ++l) {
        for (int r = l; r < n; ++r) {
            double u = (double)std::max<int64_t>(2, U[(size_t)l * n + r]);
            span_fac[(size_t)l * n + r] = std::log(u) * std::pow(u, cor_exp);
        }
    }

    std::vector<std::pair<int32_t, int32_t>> chosen;
    chosen.push_back({0, n - 1});  // Base index I_inf
    int64_t used_bytes = span_bytes[n - 1];
    int64_t used_nodes = U[n - 1];
    std::vector<uint8_t> picked((size_t)n * n, 0);
    picked[(size_t)0 * n + (n - 1)] = 1;

    std::vector<double> cur_cost(n_vers);
    std::vector<double> best_idx_cost(n_vers);
    double f_base = span_fac[n - 1];
    for (int v = 0; v < n_vers; ++v) {
        double ic = f_base * inv_sz_pow[v];
        best_idx_cost[v] = ic;
        cur_cost[v] = std::min(bf_cost[v], ic);
    }

    int cap_segs = max_segs > 0 ? max_segs : std::min(n * 2, 2048);
    while ((int)chosen.size() < cap_segs && used_bytes < budget_bytes) {
        int64_t rem_b = budget_bytes - used_bytes;
        int best_l = -1, best_r = -1;
        double best_ratio = 0.0;
        for (int l = 0; l < n; ++l) {
            for (int r = l; r < n; ++r) {
                size_t idx = (size_t)l * n + r;
                int64_t sb = span_bytes[idx];
                if (sb > rem_b) continue;
                if (picked[idx]) continue;
                double fac = span_fac[idx];
                double benefit = 0.0;
                for (int s = l; s <= r; ++s) {
                    for (int v : slot_vers[s]) {
                        double nc = std::min(bf_cost[v], fac * inv_sz_pow[v]);
                        if (nc < cur_cost[v]) benefit += ver_weight[v] * (cur_cost[v] - nc);
                    }
                }
                if (benefit > 1e-12) {
                    double ratio = benefit / (double)std::max<int64_t>(1, sb);
                    if (ratio > best_ratio) {
                        best_ratio = ratio;
                        best_l = l;
                        best_r = r;
                    }
                }
            }
        }
        if (best_l < 0) break;
        size_t bidx = (size_t)best_l * n + best_r;
        picked[bidx] = 1;
        chosen.push_back({best_l, best_r});
        used_bytes += span_bytes[bidx];
        used_nodes += U[bidx];
        double fac = span_fac[bidx];
        for (int s = best_l; s <= best_r; ++s) {
            for (int v : slot_vers[s]) {
                double ic = fac * inv_sz_pow[v];
                if (ic < best_idx_cost[v]) best_idx_cost[v] = ic;
                double nc = std::min(bf_cost[v], ic);
                if (nc < cur_cost[v]) cur_cost[v] = nc;
            }
        }
    }

    double tot_c = 0.0;
    for (int v = 0; v < n_vers; ++v) {
        tot_c += ver_weight[v] * cur_cost[v];
        if (use_bf_out) use_bf_out[v] = (bf_cost[v] <= best_idx_cost[v] + 1e-12) ? 1 : 0;
    }
    *n_segs = (int32_t)chosen.size();
    for (int i = 0; i < *n_segs; ++i) {
        seg_l[i] = chosen[i].first;
        seg_r[i] = chosen[i].second;
    }
    *exp_cost_out = tot_c;
    *total_nodes_out = used_nodes;
    if (total_bytes_out) *total_bytes_out = used_bytes;
    *solver_ms_out = std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;
}

// Faithful OrpheusDB (PVLDB'17 §4.2) LyreSplit without post-hoc refinement and without assuming monotonicity.
void espalier_solve_lyresplit_v2(
    int n, const int64_t* U,
    const int64_t* grp_nvers, const int64_t* grp_edges, const int64_t* adj_overlap,
    int64_t C_max,
    int32_t* seg_l, int32_t* seg_r, int32_t* n_segs,
    double* delta_out, double* checkout_cost_out, int64_t* total_nodes_out,
    double* solver_ms_out) {
    auto t0 = Clock::now();
    std::vector<int64_t> pref_v(n + 1, 0), pref_e(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        pref_v[i + 1] = pref_v[i] + grp_nvers[i];
        pref_e[i + 1] = pref_e[i] + grp_edges[i];
    }
    double total_v = (double)std::max<int64_t>(1, pref_v[n]);

    auto eval_delta = [&](double delta, std::vector<std::pair<int32_t, int32_t>>& parts, double& cc_out) -> int64_t {
        parts.clear();
        lyresplit_orpheus_recurse(n, U, pref_v.data(), pref_e.data(), adj_overlap, 0, n - 1, delta, parts);
        int64_t tot = 0;
        double cc = 0.0;
        for (auto& pr : parts) {
            int64_t R = U[(size_t)pr.first * n + pr.second];
            int64_t V = pref_v[pr.second + 1] - pref_v[pr.first];
            tot += R;
            cc += (double)V * (double)R;
        }
        cc_out = cc / total_v;
        return tot;
    };

    std::vector<std::pair<int32_t, int32_t>> best_parts = {{0, n - 1}};
    int64_t best_nodes = U[n - 1];
    double best_cc = (double)pref_v[n] * (double)U[n - 1] / total_v;
    double best_delta = 0.0;

    if (U[n - 1] <= C_max) {
        // Dense grid sweep over delta in (0, 1] + critical overlap ratios (does NOT assume monotonicity!)
        std::vector<double> deltas;
        deltas.reserve(300 + (size_t)n);
        for (int i = 1; i <= 200; ++i) deltas.push_back((double)i / 200.0);
        for (int i = 1; i <= 50; ++i) deltas.push_back(std::pow(10.0, -3.0 + 3.0 * (double)i / 50.0));
        // Include exact adjacent overlap ratios relative to root |R|
        double R0 = (double)std::max<int64_t>(1, U[n - 1]);
        for (int k = 0; k < n - 1; ++k) {
            double r = (double)adj_overlap[k] / R0;
            if (r > 0.0 && r <= 1.0) {
                deltas.push_back(r);
                deltas.push_back(std::min(1.0, r + 1e-6));
            }
        }
        std::sort(deltas.begin(), deltas.end());
        deltas.erase(std::unique(deltas.begin(), deltas.end(), [](double a, double b) { return std::fabs(a - b) < 1e-7; }), deltas.end());

        std::vector<std::pair<int32_t, int32_t>> tmp;
        for (double d : deltas) {
            double cc = 0.0;
            int64_t nd = eval_delta(d, tmp, cc);
            if (nd <= C_max) {
                if (cc < best_cc - 1e-9 || (std::fabs(cc - best_cc) <= 1e-9 && nd < best_nodes)) {
                    best_cc = cc;
                    best_nodes = nd;
                    best_delta = d;
                    best_parts.swap(tmp);
                }
            }
        }
    }

    *n_segs = (int32_t)best_parts.size();
    for (int i = 0; i < *n_segs; ++i) {
        seg_l[i] = best_parts[i].first;
        seg_r[i] = best_parts[i].second;
    }
    *delta_out = best_delta;
    *checkout_cost_out = best_cc;
    *total_nodes_out = best_nodes;
    *solver_ms_out = std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;
}

// Enumerate distinct LyreSplit partitions proposed by the delta sweep near C_max_hi,
// sorted by ascending checkout cost so the caller can retain the best MEASURED-FEASIBLE partition!
void espalier_solve_lyresplit_candidates(
    int n, const int64_t* U,
    const int64_t* grp_nvers, const int64_t* grp_edges, const int64_t* adj_overlap,
    int64_t C_max_hi, int max_cands,
    int32_t* flat_seg_l, int32_t* flat_seg_r, int32_t* cand_off,
    double* cand_deltas, double* cand_cc, int64_t* cand_nodes,
    int32_t* n_cands_out, double* solver_ms_out) {
    auto t0 = Clock::now();
    std::vector<int64_t> pref_v(n + 1, 0), pref_e(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        pref_v[i + 1] = pref_v[i] + grp_nvers[i];
        pref_e[i + 1] = pref_e[i] + grp_edges[i];
    }
    double total_v = (double)std::max<int64_t>(1, pref_v[n]);

    std::vector<double> deltas;
    deltas.reserve(300 + (size_t)n);
    for (int i = 1; i <= 200; ++i) deltas.push_back((double)i / 200.0);
    for (int i = 1; i <= 50; ++i) deltas.push_back(std::pow(10.0, -3.0 + 3.0 * (double)i / 50.0));
    double R0 = (double)std::max<int64_t>(1, U[n - 1]);
    for (int k = 0; k < n - 1; ++k) {
        double r = (double)adj_overlap[k] / R0;
        if (r > 0.0 && r <= 1.0) {
            deltas.push_back(r);
            deltas.push_back(std::min(1.0, r + 1e-6));
        }
    }
    std::sort(deltas.begin(), deltas.end());
    deltas.erase(std::unique(deltas.begin(), deltas.end(), [](double a, double b) { return std::fabs(a - b) < 1e-7; }), deltas.end());

    struct CandPart {
        std::vector<std::pair<int32_t, int32_t>> segs;
        double delta;
        double cc;
        int64_t nodes;
    };
    std::vector<CandPart> distinct;
    std::unordered_set<std::string> seen_keys;
    std::vector<std::pair<int32_t, int32_t>> tmp;

    auto add_cand = [&](double d, const std::vector<std::pair<int32_t, int32_t>>& parts) {
        int64_t tot = 0;
        double cc = 0.0;
        std::string key;
        key.reserve(parts.size() * 8);
        for (const auto& pr : parts) {
            int64_t R = U[(size_t)pr.first * n + pr.second];
            int64_t V = pref_v[pr.second + 1] - pref_v[pr.first];
            tot += R;
            cc += (double)V * (double)R;
            key.append(std::to_string(pr.first)).push_back(':');
            key.append(std::to_string(pr.second)).push_back(',');
        }
        cc /= total_v;
        if (tot <= C_max_hi && seen_keys.insert(key).second) {
            distinct.push_back({parts, d, cc, tot});
        }
    };

    add_cand(0.0, {{0, n - 1}});
    for (double d : deltas) {
        tmp.clear();
        lyresplit_orpheus_recurse(n, U, pref_v.data(), pref_e.data(), adj_overlap, 0, n - 1, d, tmp);
        add_cand(d, tmp);
    }

    std::sort(distinct.begin(), distinct.end(), [](const CandPart& a, const CandPart& b) {
        if (std::fabs(a.cc - b.cc) > 1e-9) return a.cc < b.cc;
        return a.nodes < b.nodes;
    });

    int keep = std::min((int)distinct.size(), max_cands);
    int32_t pos = 0;
    for (int i = 0; i < keep; ++i) {
        cand_off[i] = pos;
        cand_deltas[i] = distinct[i].delta;
        cand_cc[i] = distinct[i].cc;
        cand_nodes[i] = distinct[i].nodes;
        for (const auto& pr : distinct[i].segs) {
            flat_seg_l[pos] = pr.first;
            flat_seg_r[pos] = pr.second;
            ++pos;
        }
    }
    cand_off[keep] = pos;
    *n_cands_out = keep;
    *solver_ms_out = std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;
}

// ----------------------------------------------------------------------------
// Real C++ ServingSeg Lifecycle Ops & Atomic Shadow Publication
// ----------------------------------------------------------------------------
void* espalier_serving_create(void* gp, void* vp, const int32_t* ver_to_slot, int n_vers_total) {
    auto* ss = new ServingSeg();
    ss->gp = static_cast<Graph*>(gp);
    ss->vis = static_cast<SegmentVis*>(vp);
    if (ver_to_slot && n_vers_total > 0) {
        ss->ver_to_slot.assign(ver_to_slot, ver_to_slot + n_vers_total);
        ss->ver_ef.assign((size_t)n_vers_total, -1);
        ss->ver_alive.assign((size_t)n_vers_total, 0);
        bool is_packed = (ss->vis && ss->vis->mode == 3);
        for (int i = 0; i < n_vers_total; ++i) {
            int32_t sl = ver_to_slot[i];
            if (is_packed) {
                ss->ver_alive[i] = (sl != SERVING_INVALID_SLOT) ? 1 : 0;
            } else {
                ss->ver_alive[i] = (sl >= 0) ? 1 : 0;
            }
        }
    }
    return ss;
}

void espalier_serving_free(void* p) {
    delete static_cast<ServingSeg*>(p);
}

void* espalier_serving_graph(void* p) { return static_cast<ServingSeg*>(p)->gp; }
void* espalier_serving_vis(void* p) { return static_cast<ServingSeg*>(p)->vis; }

int64_t espalier_serving_meta_bytes(void* p) {
    if (!p) return 0;
    auto* ss = static_cast<ServingSeg*>(p);
    std::shared_lock<std::shared_mutex> lk(ss->rw_mtx);
    return ss->meta_allocated_bytes();
}

int espalier_serving_is_ver_alive(void* p, int32_t vid) {
    auto* ss = static_cast<ServingSeg*>(p);
    std::shared_lock<std::shared_mutex> lk(ss->rw_mtx);
    if (vid < 0 || vid >= (int32_t)ss->ver_alive.size()) return 0;
    return ss->ver_alive[vid] ? 1 : 0;
}

int32_t espalier_serving_get_ver_slot(void* p, int32_t vid) {
    auto* ss = static_cast<ServingSeg*>(p);
    std::shared_lock<std::shared_mutex> lk(ss->rw_mtx);
    if (vid < 0 || vid >= (int32_t)ss->ver_alive.size() || !ss->ver_alive[vid]) {
        return (ss->vis && ss->vis->mode == 3) ? SERVING_INVALID_SLOT : -1;
    }
    return ss->ver_to_slot[vid];
}

int32_t espalier_serving_get_ver_ef(void* p, int32_t vid) {
    auto* ss = static_cast<ServingSeg*>(p);
    std::shared_lock<std::shared_mutex> lk(ss->rw_mtx);
    if (vid < 0 || vid >= (int32_t)ss->ver_ef.size()) return -1;
    return ss->ver_ef[vid];
}

void espalier_serving_set_ver_ef(void* p, int32_t vid, int32_t ef) {
    auto* ss = static_cast<ServingSeg*>(p);
    std::unique_lock<std::shared_mutex> lk(ss->rw_mtx);
    if (vid >= 0) {
        if (vid >= (int32_t)ss->ver_ef.size()) ss->ver_ef.resize((size_t)vid + 1, -1);
        if (ss->ver_ef[vid] != ef) {
            ss->ver_ef[vid] = ef;
            ++ss->write_epoch;
        }
    }
}

// Serving entry point by stable version ID: uses atomic (gp, vis, ver_to_slot, ver_alive, ver_ef) under shared_lock!
// Supports ALL visibility modes (unfiltered, dense, AND twotier16 with negative branch slots).
// Returns 0 if served, -1 if vid is deleted/invalid (filling oi=-1, ndist=0).
int espalier_serving_search_vid(void* p, const float* X, int32_t vid,
                            const float* Q, int nq, int ef_override, int k, int threads,
                            int32_t* oi, float* od, uint64_t* ndist, double* qsecs) {
    auto* ss = static_cast<ServingSeg*>(p);
    std::shared_lock<std::shared_mutex> lk(ss->rw_mtx);
    if (!ss->gp || !ss->vis || vid < 0 || vid >= (int32_t)ss->ver_alive.size() || !ss->ver_alive[vid]) {
        for (int i = 0; i < nq * k; ++i) { oi[i] = -1; od[i] = 1e30f; }
        for (int i = 0; i < nq; ++i) { ndist[i] = 0; qsecs[i] = 0.0; }
        return -1;
    }
    int32_t slot = ss->ver_to_slot[vid];
    int ef = ef_override;
    if (ef <= 0) {
        ef = (vid < (int32_t)ss->ver_ef.size() && ss->ver_ef[vid] > 0) ? ss->ver_ef[vid] : 64;
    }
    espalier_vis_search_slot(ss->gp, ss->vis, X, slot, Q, nq, ef, k, threads, oi, od, ndist, qsecs);
    return 0;
}

// Export exact visible global IDs for stable `vid` (sorted ascending); returns count (or -1 if deleted/invalid).
// Supports mode 1 (unfiltered), mode 2 (dense), AND mode 3 (twotier16 incl. negative branch slots)!
int espalier_serving_get_visible_gids(void* p, int32_t vid, int32_t* out_gids, int max_out) {
    auto* ss = static_cast<ServingSeg*>(p);
    std::shared_lock<std::shared_mutex> lk(ss->rw_mtx);
    if (!ss->gp || !ss->vis || vid < 0 || vid >= (int32_t)ss->ver_alive.size() || !ss->ver_alive[vid]) return -1;
    int32_t slot = ss->ver_to_slot[vid];
    const Graph& g = *ss->gp;
    const SegmentVis& sv = *ss->vis;
    std::vector<int32_t> vis_gids;
    if (sv.mode == 1) {
        vis_gids = g.gid;
    } else if (sv.mode == 2 && slot >= 0 && slot < sv.n_versions) {
        const uint64_t* bm = sv.dense_bits.data() + (size_t)slot * sv.words;
        for (int u = 0; u < g.n; ++u) {
            if ((bm[u >> 6] >> (u & 63)) & 1ULL) vis_gids.push_back(g.gid[u]);
        }
    } else if (sv.mode == 3) {
        std::vector<uint8_t> u8((size_t)g.n, 0);
        if (espalier_vis_fill_u8_filter(ss->vis, slot, u8.data(), g.n) != 0) return -1;
        for (int u = 0; u < g.n; ++u) {
            if (u8[u]) vis_gids.push_back(g.gid[u]);
        }
    }
    std::sort(vis_gids.begin(), vis_gids.end());
    int cnt = (int)vis_gids.size();
    if (out_gids && max_out > 0) {
        int cp = std::min(cnt, max_out);
        if (cp > 0) std::memcpy(out_gids, vis_gids.data(), (size_t)cp * sizeof(int32_t));
    }
    return cnt;
}

// Whole-op branch_create on ServingSeg: copies REAL parent bitmap from parent_vid (NO all-ones bitmap!)
void espalier_serving_op_branch_create(void* p, int32_t branch_id, int32_t parent_vid,
                                   double* secs_out) {
    auto t0 = Clock::now();
    auto* ss = static_cast<ServingSeg*>(p);
    std::unique_lock<std::shared_mutex> lk(ss->rw_mtx);
    ss->write_epoch++;
    int32_t parent_slot = (parent_vid >= 0 && parent_vid < (int32_t)ss->ver_alive.size() && ss->ver_alive[parent_vid])
                              ? ss->ver_to_slot[parent_vid] : -1;
    int32_t new_slot = ss->vis->n_versions;
    if (ss->vis->mode == 2 && parent_slot >= 0 && parent_slot < ss->vis->n_versions) {
        int w = ss->vis->words;
        size_t old_sz = ss->vis->dense_bits.size();
        ss->vis->dense_bits.resize(old_sz + (size_t)w, 0ULL);
        std::memcpy(ss->vis->dense_bits.data() + old_sz,
                    ss->vis->dense_bits.data() + (size_t)parent_slot * w,
                    (size_t)w * sizeof(uint64_t));
        uint8_t ne = (parent_slot < (int)ss->vis->slot_nonempty.size()) ? ss->vis->slot_nonempty[parent_slot] : 1;
        ss->vis->slot_nonempty.push_back(ne);
        ss->vis->n_versions += 1;
        ss->vis->n_spine += 1;
    }
    if (branch_id >= (int32_t)ss->ver_to_slot.size()) {
        ss->ver_to_slot.resize((size_t)branch_id + 1, SERVING_INVALID_SLOT);
        ss->ver_alive.resize((size_t)branch_id + 1, 0);
    }
    if (branch_id >= (int32_t)ss->ver_ef.size()) {
        ss->ver_ef.resize((size_t)branch_id + 1, -1);
    }
    ss->ver_to_slot[branch_id] = new_slot;
    ss->ver_alive[branch_id] = 1;
    {
        std::unique_lock<std::shared_mutex> rlk(ss->reg.mtx);
        BranchRec rec;
        rec.branch_id = branch_id;
        rec.parent_vid = parent_vid;
        rec.parent_slot = parent_slot;
        rec.slot = new_slot;
        ss->reg.branches[branch_id] = std::move(rec);
    }
    *secs_out = std::chrono::duration<double>(Clock::now() - t0).count();
}

// Register a branch's real changes (delta relative to its parent) before merge
void espalier_serving_branch_set_delta(void* p, int32_t branch_id,
                                   const int32_t* add_gids, int nadd,
                                   const int32_t* del_gids, int ndel) {
    auto* ss = static_cast<ServingSeg*>(p);
    std::unique_lock<std::shared_mutex> rlk(ss->reg.mtx);
    auto& rec = ss->reg.branches[branch_id];
    rec.branch_id = branch_id;
    rec.add_gids.assign(add_gids && nadd > 0 ? add_gids : nullptr,
                        add_gids && nadd > 0 ? add_gids + nadd : nullptr);
    rec.rem_gids.assign(del_gids && ndel > 0 ? del_gids : nullptr,
                        del_gids && ndel > 0 ? del_gids + ndel : nullptr);
}

// Whole-op commit on ServingSeg: inherits REAL parent_vid bitmap, handles rebirths already in union,
// inserts only novel IDs into HNSW, clears del_gids in new_vid bitmap ONLY (preserving earlier versions!)
void espalier_serving_op_commit(void* p, const float* X, int32_t parent_vid, int32_t new_vid,
                            const int32_t* del_gids, int ndel,
                            const int32_t* add_gids, int nadd,
                            int M, int efC, int threads,
                            double* secs_out, uint64_t* dist_out) {
    auto t0 = Clock::now();
    auto* ss = static_cast<ServingSeg*>(p);
    std::unique_lock<std::shared_mutex> lk(ss->rw_mtx);
    ss->write_epoch++;
    int old_n = ss->gp->n;

    // Build gid -> local_id map to distinguish rebirths (already in union) from novel insertions
    std::unordered_map<int32_t, int32_t> g2l;
    g2l.reserve((size_t)old_n * 2 + 16);
    for (int u = 0; u < old_n; ++u) g2l[ss->gp->gid[u]] = u;

    std::vector<int32_t> novel_add;
    std::vector<int32_t> rebirth_lids;
    novel_add.reserve((size_t)std::max(0, nadd));
    for (int i = 0; i < nadd; ++i) {
        int32_t g = add_gids[i];
        auto it = g2l.find(g);
        if (it != g2l.end()) {
            rebirth_lids.push_back(it->second);
            ss->gp->deleted[it->second] = 0;
        } else {
            novel_add.push_back(g);
        }
    }

    double ins_s = 0.0;
    uint64_t dc = 0;
    if (!novel_add.empty()) {
        espalier_graph_insert_points(ss->gp, X, nullptr, 0, novel_add.data(), (int)novel_add.size(),
                                 M, efC, threads, &ins_s, &dc);
    }
    int new_n = ss->gp->n;
    int new_words = (new_n + 63) / 64;

    if (ss->vis->mode == 2) {
        int old_v = ss->vis->n_versions;
        int old_w = ss->vis->words;
        int32_t parent_slot = (parent_vid >= 0 && parent_vid < (int32_t)ss->ver_to_slot.size())
                                  ? ss->ver_to_slot[parent_vid] : -1;
        std::vector<uint64_t> new_bits((size_t)(old_v + 1) * (size_t)new_words, 0ULL);
        for (int v = 0; v < old_v; ++v) {
            std::memcpy(new_bits.data() + (size_t)v * new_words,
                        ss->vis->dense_bits.data() + (size_t)v * old_w,
                        (size_t)old_w * sizeof(uint64_t));
        }
        uint64_t* dst = new_bits.data() + (size_t)old_v * new_words;
        if (parent_slot >= 0 && parent_slot < old_v) {
            std::memcpy(dst, new_bits.data() + (size_t)parent_slot * new_words, (size_t)old_w * sizeof(uint64_t));
        }
        // Apply deletions to new_vid bitmap ONLY (older versions keep their historical visibility!)
        for (int i = 0; i < ndel; ++i) {
            auto it = g2l.find(del_gids[i]);
            if (it != g2l.end()) {
                int32_t u = it->second;
                dst[u >> 6] &= ~(1ULL << (u & 63));
            }
        }
        // Apply rebirths already in union
        for (int32_t u : rebirth_lids) {
            dst[u >> 6] |= (1ULL << (u & 63));
        }
        // Apply newly inserted local IDs
        for (int u = old_n; u < new_n; ++u) {
            dst[u >> 6] |= (1ULL << (u & 63));
        }
        uint8_t ne = 0;
        for (int w = 0; w < new_words; ++w) if (dst[w]) { ne = 1; break; }
        ss->vis->dense_bits.swap(new_bits);
        ss->vis->n_nodes = new_n;
        ss->vis->words = new_words;
        ss->vis->n_versions = old_v + 1;
        ss->vis->n_spine = old_v + 1;
        ss->vis->slot_nonempty.push_back(ne);
        ss->vis->shrink_exact();
        if (new_vid >= (int32_t)ss->ver_to_slot.size()) {
            ss->ver_to_slot.resize((size_t)new_vid + 1, SERVING_INVALID_SLOT);
            ss->ver_alive.resize((size_t)new_vid + 1, 0);
        }
        if (new_vid >= (int32_t)ss->ver_ef.size()) ss->ver_ef.resize((size_t)new_vid + 1, -1);
        ss->ver_to_slot[new_vid] = old_v;
        ss->ver_alive[new_vid] = 1;
    }
    *secs_out = std::chrono::duration<double>(Clock::now() - t0).count();
    if (dist_out) *dist_out = dc;
}

// Whole-op merge on ServingSeg: applies registered branch's REAL changes (add_gids / rem_gids) onto target_vid,
// inserting distinct novel IDs into HNSW, publishing merged_vid's exact visibility, and preserving branch_id live state!
void espalier_serving_op_merge(void* p, int32_t branch_id, int32_t target_vid, int32_t merged_vid,
                           const float* X, int M, int efC, int threads,
                           double* secs_out, uint64_t* dist_out) {
    auto t0 = Clock::now();
    auto* ss = static_cast<ServingSeg*>(p);
    std::unique_lock<std::shared_mutex> lk(ss->rw_mtx);
    ss->write_epoch++;

    std::vector<int32_t> br_add, br_rem;
    {
        std::shared_lock<std::shared_mutex> rlk(ss->reg.mtx);
        auto it = ss->reg.branches.find(branch_id);
        if (it != ss->reg.branches.end()) {
            br_add = it->second.add_gids;
            br_rem = it->second.rem_gids;
        }
    }

    int old_n = ss->gp->n;
    std::unordered_map<int32_t, int32_t> g2l;
    g2l.reserve((size_t)old_n * 2 + 16);
    for (int u = 0; u < old_n; ++u) g2l[ss->gp->gid[u]] = u;

    std::vector<int32_t> novel_add;
    std::vector<int32_t> existing_add_lids;
    novel_add.reserve(br_add.size());
    for (int32_t g : br_add) {
        auto it = g2l.find(g);
        if (it != g2l.end()) {
            existing_add_lids.push_back(it->second);
            ss->gp->deleted[it->second] = 0;
        } else {
            novel_add.push_back(g);
        }
    }

    double ins_s = 0.0;
    uint64_t dc = 0;
    if (!novel_add.empty()) {
        espalier_graph_insert_points(ss->gp, X, nullptr, 0, novel_add.data(), (int)novel_add.size(),
                                 M, efC, threads, &ins_s, &dc);
    }
    int new_n = ss->gp->n;
    int new_words = (new_n + 63) / 64;
    if (ss->vis->mode == 2) {
        int old_v = ss->vis->n_versions;
        int old_w = ss->vis->words;
        int32_t target_slot = (target_vid >= 0 && target_vid < (int32_t)ss->ver_to_slot.size())
                                  ? ss->ver_to_slot[target_vid] : -1;
        std::vector<uint64_t> new_bits((size_t)(old_v + 1) * (size_t)new_words, 0ULL);
        for (int v = 0; v < old_v; ++v) {
            std::memcpy(new_bits.data() + (size_t)v * new_words,
                        ss->vis->dense_bits.data() + (size_t)v * old_w,
                        (size_t)old_w * sizeof(uint64_t));
        }
        uint64_t* dst = new_bits.data() + (size_t)old_v * new_words;
        if (target_slot >= 0 && target_slot < old_v) {
            std::memcpy(dst, new_bits.data() + (size_t)target_slot * new_words, (size_t)old_w * sizeof(uint64_t));
        }
        for (int32_t g : br_rem) {
            auto it = g2l.find(g);
            if (it != g2l.end()) dst[it->second >> 6] &= ~(1ULL << (it->second & 63));
        }
        for (int32_t u : existing_add_lids) dst[u >> 6] |= (1ULL << (u & 63));
        for (int u = old_n; u < new_n; ++u) dst[u >> 6] |= (1ULL << (u & 63));
        uint8_t ne = 0;
        for (int w = 0; w < new_words; ++w) if (dst[w]) { ne = 1; break; }
        ss->vis->dense_bits.swap(new_bits);
        ss->vis->n_nodes = new_n;
        ss->vis->words = new_words;
        ss->vis->n_versions = old_v + 1;
        ss->vis->n_spine = old_v + 1;
        ss->vis->slot_nonempty.push_back(ne);
        ss->vis->shrink_exact();
        if (merged_vid >= (int32_t)ss->ver_to_slot.size()) {
            ss->ver_to_slot.resize((size_t)merged_vid + 1, SERVING_INVALID_SLOT);
            ss->ver_alive.resize((size_t)merged_vid + 1, 0);
        }
        if (merged_vid >= (int32_t)ss->ver_ef.size()) ss->ver_ef.resize((size_t)merged_vid + 1, -1);
        ss->ver_to_slot[merged_vid] = old_v;
        ss->ver_alive[merged_vid] = 1;
    }
    {
        std::unique_lock<std::shared_mutex> rlk(ss->reg.mtx);
        auto it = ss->reg.branches.find(branch_id);
        if (it != ss->reg.branches.end()) it->second.merged = true;
    }
    *secs_out = std::chrono::duration<double>(Clock::now() - t0).count();
    if (dist_out) *dist_out = dc;
}

// Whole-op delete_branch on ServingSeg: invalidate routing + zero visibility + mark registry deleted
void espalier_serving_op_delete_branch(void* p, int32_t branch_id, double* secs_out) {
    auto t0 = Clock::now();
    auto* ss = static_cast<ServingSeg*>(p);
    std::unique_lock<std::shared_mutex> lk(ss->rw_mtx);
    ss->write_epoch++;
    int32_t slot = SERVING_INVALID_SLOT;
    bool was_alive = false;
    if (branch_id >= 0 && branch_id < (int32_t)ss->ver_alive.size()) {
        was_alive = (ss->ver_alive[branch_id] != 0);
        slot = ss->ver_to_slot[branch_id];
        ss->ver_to_slot[branch_id] = SERVING_INVALID_SLOT;
        ss->ver_alive[branch_id] = 0;
    }
    if (branch_id >= 0 && branch_id < (int32_t)ss->ver_ef.size()) {
        ss->ver_ef[branch_id] = -1;
    }
    if (was_alive && slot >= 0 && ss->vis->mode == 2 && slot < ss->vis->n_versions) {
        std::memset(ss->vis->dense_bits.data() + (size_t)slot * ss->vis->words, 0,
                    (size_t)ss->vis->words * sizeof(uint64_t));
        if (slot < (int)ss->vis->slot_nonempty.size()) ss->vis->slot_nonempty[slot] = 0;
    }
    {
        std::unique_lock<std::shared_mutex> rlk(ss->reg.mtx);
        auto it = ss->reg.branches.find(branch_id);
        if (it != ss->reg.branches.end()) {
            it->second.deleted = true;
            it->second.add_gids.clear();
            it->second.rem_gids.clear();
        }
    }
    *secs_out = std::chrono::duration<double>(Clock::now() - t0).count();
}

void espalier_calibrate_shadow_ef_ascending(void* gp, const float* X, const uint64_t* f,
                                        const float* Q_cal, const int32_t* gt_gids, int nq_cal, int k,
                                        double target_recall, int threads,
                                        int* ef_out, double* recall_out, double* cal_ms_out);

static void calibrate_shadow_ef_from_floor(void* gp, const float* X, const uint64_t* f,
                                           const float* Q_cal, const int32_t* gt_gids, int nq_cal, int k,
                                           double target_recall, int threads, int ef_floor,
                                           int* ef_out, double* recall_out, double* cal_ms_out, int fine_step = 0);

static void calibrate_shadow_ef_iso(void* gp, const float* X, const uint64_t* f,
                                    const float* Q_cal, const int32_t* gt_gids, int nq_cal, int k,
                                    double target_recall, int threads,
                                    int* ef_out, double* recall_out, double* cal_ms_out);

// Fine step of the equal-recall rule between two coarse grid points (Python mirror: common.iso_fine_step).
int espalier_iso_fine_step(int ef_lo) {
    if (ef_lo <= 0) return 8;
    return std::max(8, 8 * ((ef_lo + 255) / 256));
}

// Half of the proportional increase in the live share goes to search
// breadth. Round once, to a multiple of eight. This applies only to the
// new graph, while readers continue to use the previous serving values.
int espalier_gc_share_floor(int ef, int before, int after) {
    if (ef <= 0 || after <= 0) return 0;
    if (ef >= 8192) return 8192;
    int64_t numer = int64_t(ef) * (int64_t(std::max(before, after)) + after);
    int64_t denom = int64_t(16) * after;
    return int(std::min<int64_t>(8192, 8 * ((numer + denom - 1) / denom)));
}

// The caller can read the completed background build's counter without
// keeping the construction index alive or adding fields to the serving state.
static thread_local uint64_t last_gc_build_distances = 0;
uint64_t espalier_gc_last_build_distances() { return last_gc_build_distances; }

// Whole-op delete_history with REAL async shadow rebuild + gid-mapped SegmentVis + Q_cal calibration + atomic swap!
//   - Extracts surviving versions directly from live ServingSeg (incl. post-commit & post-merge versions!)
//   - Builds shadow Graph* in std::thread while concurrent reader serves queries on OLD ServingSeg
//   - Maps surviving version masks using shadow_gp->gid (ACTUAL parallel-build local IDs, NOT sorted surv_gids!)
//   - Rebuilds ver_to_slot from stable version IDs & calibrates THIS exact shadow_gp on Q_cal (ascending grid)
//   - Atomically swaps (gp, vis, ver_to_slot, ver_ef) together under unique_lock!
// stage_secs_out[5] = [fg_s, bg_build_s, bg_convert_s, bg_meta_s, bg_cal_s]
// Extended async delete_history with packed-visibility (mode=3) support, single-writer epoch guard,
// and exact C++ pre/dual/post ServingSeg byte measurement.
// mem_bytes_out[9] (optional, nullable):
//   [0]=pre_gp_b, [1]=pre_vis_b, [2]=pre_meta_b,
//   [3]=dual_gp_b, [4]=dual_vis_b, [5]=dual_meta_b,
//   [6]=post_gp_b, [7]=post_vis_b, [8]=post_meta_b
// Returns 0 on successful swap, -2 if an intervening concurrent write aborted publication.
int espalier_serving_op_delete_history_async_policy(
    void* p, const int32_t* del_vids, int n_del,
    const float* X,
    const float* Q_reader, int nq_reader, int32_t reader_vid, int reader_ef,
    const int32_t* cal_vids, int n_cal,
    const float* cal_Q_flat, const int32_t* cal_gt_flat, const int32_t* cal_q_off,
    int cal_k, double cal_target,
    int M, int efC, int bg_threads,
    double* stage_secs_out, double* bg_total_secs_out, double* swap_secs_out,
    int* reader_q_done_out, int* surv_nodes_out,
    int32_t* cal_ef_out, double* cal_rec_out, double* cal_ms_out,
    int64_t* mem_bytes_out, int use_share_floor) {
    auto* ss = static_cast<ServingSeg*>(p);
    int dim = ss->gp->dim;

    int64_t pre_gp_b = 0, pre_vis_b = 0, pre_meta_b = 0;
    {
        std::shared_lock<std::shared_mutex> rlk(ss->rw_mtx);
        pre_gp_b = ss->gp ? (int64_t)l3_graph_bytes(ss->gp) : 0;
        pre_vis_b = ss->vis ? ss->vis->allocated_bytes() : 0;
        pre_meta_b = ss->meta_allocated_bytes();
    }

    // 1. Foreground tombstone (strictly timed; advances single-writer epoch)
    uint64_t snap_epoch = 0;
    auto tf0 = Clock::now();
    {
        std::unique_lock<std::shared_mutex> lk(ss->rw_mtx);
        ss->write_epoch++;
        snap_epoch = ss->write_epoch;
        for (int i = 0; i < n_del; ++i) {
            int32_t vid = del_vids[i];
            if (vid >= 0 && vid < (int32_t)ss->ver_alive.size()) {
                bool was_alive = (ss->ver_alive[vid] != 0);
                int32_t slot = ss->ver_to_slot[vid];
                ss->ver_to_slot[vid] = SERVING_INVALID_SLOT;
                ss->ver_alive[vid] = 0;
                if (vid < (int32_t)ss->ver_ef.size()) ss->ver_ef[vid] = -1;
                if (was_alive && slot >= 0 && ss->vis->mode == 2 && slot < ss->vis->n_versions) {
                    std::memset(ss->vis->dense_bits.data() + (size_t)slot * ss->vis->words, 0,
                                (size_t)ss->vis->words * sizeof(uint64_t));
                    if (slot < (int)ss->vis->slot_nonempty.size()) ss->vis->slot_nonempty[slot] = 0;
                }
            }
        }
    }
    double fg_s = std::chrono::duration<double>(Clock::now() - tf0).count();

    // 2. Real async background thread: snapshot surviving versions (ALL modes incl. twotier16!) -> build -> vis -> calibrate!
    std::atomic<bool> bg_done{false};
    Graph* shadow_gp = nullptr;
    SegmentVis* shadow_vis = nullptr;
    std::vector<int32_t> shadow_v2s;
    std::vector<uint8_t> shadow_valive;
    std::vector<int32_t> shadow_vef;
    double bg_build_s = 0.0, bg_conv_s = 0.0, bg_meta_s = 0.0, bg_cal_s = 0.0, bg_tot_s = 0.0;
    int n_surv_nodes = 0;
    uint64_t bg_distances = 0;

    std::thread bg_thread([&]() {
        auto tb0 = Clock::now();
        int before = 0;
        std::vector<int32_t> surv_vids;
        std::vector<std::vector<int32_t>> surv_ver_gids;
        std::vector<int32_t> surv_union;
        size_t total_v2s_sz = 0;
        {
            std::shared_lock<std::shared_mutex> rlk(ss->rw_mtx);
            total_v2s_sz = ss->ver_to_slot.size();
            shadow_vef.assign(total_v2s_sz, -1);
            const Graph& og = *ss->gp;
            before = og.n;
            const SegmentVis& osv = *ss->vis;
            std::vector<uint8_t> in_union((size_t)std::max(1, og.n), 0);
            std::vector<uint8_t> tmp_u8;
            if (osv.mode == 3) tmp_u8.resize((size_t)std::max(1, og.n), 0);
            for (int32_t vid = 0; vid < (int32_t)ss->ver_alive.size(); ++vid) {
                if (!ss->ver_alive[vid]) continue;
                int32_t slot = ss->ver_to_slot[vid];
                surv_vids.push_back(vid);
                if (vid < (int32_t)ss->ver_ef.size()) shadow_vef[vid] = ss->ver_ef[vid];
                std::vector<int32_t> vg;
                if (osv.mode == 1) {
                    vg = og.gid;
                    std::fill(in_union.begin(), in_union.begin() + og.n, 1);
                } else if (osv.mode == 2 && slot >= 0 && slot < osv.n_versions) {
                    const uint64_t* bm = osv.dense_bits.data() + (size_t)slot * osv.words;
                    for (int u = 0; u < og.n; ++u) {
                        if ((bm[u >> 6] >> (u & 63)) & 1ULL) {
                            vg.push_back(og.gid[u]);
                            in_union[u] = 1;
                        }
                    }
                } else if (osv.mode == 3) {
                    if (espalier_vis_fill_u8_filter(ss->vis, slot, tmp_u8.data(), og.n) == 0) {
                        for (int u = 0; u < og.n; ++u) {
                            if (tmp_u8[u]) {
                                vg.push_back(og.gid[u]);
                                in_union[u] = 1;
                            }
                        }
                    }
                }
                surv_ver_gids.push_back(std::move(vg));
            }
            for (int u = 0; u < og.n; ++u) {
                if (in_union[u]) surv_union.push_back(og.gid[u]);
            }
        }
        std::sort(surv_union.begin(), surv_union.end());
        surv_union.erase(std::unique(surv_union.begin(), surv_union.end()), surv_union.end());
        n_surv_nodes = (int)surv_union.size();

        // Build replacement graph
        double bsec = 0.0;
        void* ix = l3_hnsw_build(X, surv_union.data(), n_surv_nodes, dim, M, efC, bg_threads,
                                 std::max(n_surv_nodes, 16), &bsec);
        bg_build_s = bsec;
        bg_distances = l3_hnsw_last_dist_comps(ix);
        auto tc0 = Clock::now();
        shadow_gp = static_cast<Graph*>(l3_convert(ix));
        bg_conv_s = std::chrono::duration<double>(Clock::now() - tc0).count();
        l3_hnsw_free(ix);

        // Build SegmentVis masks from shadow_gp's ACTUAL gid map + rebuild ver_to_slot/ver_alive from stable vids!
        auto tm0 = Clock::now();
        int sn = shadow_gp->n;
        std::unordered_map<int32_t, int32_t> g2l;
        g2l.reserve((size_t)sn * 2 + 16);
        for (int u = 0; u < sn; ++u) g2l[shadow_gp->gid[u]] = u;

        int n_sv = (int)surv_vids.size();
        int new_words = (sn + 63) / 64;
        std::vector<uint64_t> bits((size_t)std::max(1, n_sv) * (size_t)std::max(1, new_words), 0ULL);
        std::vector<uint8_t> ne((size_t)std::max(1, n_sv), 0);
        shadow_v2s.assign(total_v2s_sz, SERVING_INVALID_SLOT);
        shadow_valive.assign(total_v2s_sz, 0);
        for (int si = 0; si < n_sv; ++si) {
            int32_t vid = surv_vids[si];
            shadow_v2s[vid] = si;
            shadow_valive[vid] = 1;
            uint64_t* dst = bits.data() + (size_t)si * new_words;
            bool any = false;
            for (int32_t g : surv_ver_gids[si]) {
                auto it = g2l.find(g);
                if (it != g2l.end()) {
                    int32_t lid = it->second;
                    dst[lid >> 6] |= (1ULL << (lid & 63));
                    any = true;
                }
            }
            ne[si] = any ? 1 : 0;
        }
        shadow_v2s.shrink_to_fit();
        shadow_valive.shrink_to_fit();
        shadow_vef.shrink_to_fit();
        shadow_vis = static_cast<SegmentVis*>(
            espalier_vis_create_dense(sn, n_sv, new_words, bits.data(), ne.data()));
        bg_meta_s = std::chrono::duration<double>(Clock::now() - tm0).count();

        // Calibrate THIS exact replacement graph on Q_cal before publication
        auto tcal0 = Clock::now();
        if (n_cal > 0 && cal_vids && cal_Q_flat && cal_gt_flat && cal_q_off) {
            for (int c = 0; c < n_cal; ++c) {
                int32_t cvid = cal_vids[c];
                int32_t cslot = (cvid >= 0 && cvid < (int32_t)shadow_valive.size() && shadow_valive[cvid])
                                    ? shadow_v2s[cvid] : -1;
                int32_t q0 = cal_q_off[c], q1 = cal_q_off[c + 1];
                int nqc = q1 - q0;
                if (cslot < 0 || nqc <= 0) {
                    if (cal_ef_out) cal_ef_out[c] = -1;
                    if (cal_rec_out) cal_rec_out[c] = 0.0;
                    if (cal_ms_out) cal_ms_out[c] = 0.0;
                    continue;
                }
                const uint64_t* bm = shadow_vis->dense_bits.data() + (size_t)cslot * shadow_vis->words;
                int ef_c = 16;
                double rec_c = 0.0, cms_c = 0.0;
                const int previous = shadow_vef[cvid];
                if (use_share_floor == 2) {
                    // Equal-recall rule: no floor from the serving graph.
                    calibrate_shadow_ef_iso(
                        shadow_gp, X, bm,
                        cal_Q_flat + (size_t)q0 * dim,
                        cal_gt_flat + (size_t)q0 * cal_k,
                        nqc, cal_k, cal_target, bg_threads,
                        &ef_c, &rec_c, &cms_c);
                } else {
                const int floor = use_share_floor
                    ? espalier_gc_share_floor(previous, before, n_surv_nodes) : previous;
                const int step = (use_share_floor && previous > 0)
                    ? 8 * ((std::min(previous, 8192) + 127) / 128) : 0;
                calibrate_shadow_ef_from_floor(
                    shadow_gp, X, bm,
                    cal_Q_flat + (size_t)q0 * dim,
                    cal_gt_flat + (size_t)q0 * cal_k,
                    nqc, cal_k, cal_target, bg_threads, floor,
                    &ef_c, &rec_c, &cms_c, step);
                }
                shadow_vef[cvid] = ef_c;
                if (cal_ef_out) cal_ef_out[c] = ef_c;
                if (cal_rec_out) cal_rec_out[c] = rec_c;
                if (cal_ms_out) cal_ms_out[c] = cms_c;
            }
        }
        bg_cal_s = std::chrono::duration<double>(Clock::now() - tcal0).count();
        bg_tot_s = std::chrono::duration<double>(Clock::now() - tb0).count();
        bg_done.store(true, std::memory_order_release);
    });

    // Concurrent foreground reader executing real queries against the OLD ServingSeg while shadow builds & calibrates
    int q_done = 0;
    if (Q_reader && nq_reader > 0 && reader_vid >= 0) {
        std::vector<uint32_t> vis((size_t)std::max(1, ss->gp->n), 0);
        uint32_t st = 0;
        std::vector<uint32_t> dm;
        std::vector<uint8_t> dv;
        uint32_t dst = 0;
        int32_t oi[10];
        float od[10];
        int qi = 0;
        while (!bg_done.load(std::memory_order_acquire)) {
            std::shared_lock<std::shared_mutex> rlk(ss->rw_mtx);
            bool alive = (reader_vid < (int32_t)ss->ver_alive.size() && ss->ver_alive[reader_vid] != 0);
            if (alive) {
                int32_t rslot = ss->ver_to_slot[reader_vid];
                uint64_t cnt = 0;
                search_seg_vis_one(*ss->gp, *ss->vis, rslot, X, Q_reader + (size_t)qi * dim,
                                   reader_ef, 10, vis, st, dm, dv, dst, oi, od, cnt);
                ++q_done;
                qi = (qi + 1) % nq_reader;
            }
        }
    }
    bg_thread.join();
    last_gc_build_distances = bg_distances;

    // 3. Single-writer epoch check + exact dual-residency measurement + atomic swap under unique_lock!
    Graph* old_gp = nullptr;
    SegmentVis* old_vis = nullptr;
    int swap_rc = 0;
    int64_t dual_gp_b = 0, dual_vis_b = 0, dual_meta_b = 0;
    int64_t post_gp_b = 0, post_vis_b = 0, post_meta_b = 0;
    auto ts0 = Clock::now();
    {
        std::unique_lock<std::shared_mutex> lk(ss->rw_mtx);
        int64_t cur_gp_b = ss->gp ? (int64_t)l3_graph_bytes(ss->gp) : 0;
        int64_t cur_vis_b = ss->vis ? ss->vis->allocated_bytes() : 0;
        int64_t cur_meta_b = ss->meta_allocated_bytes();
        int64_t sh_gp_b = shadow_gp ? (int64_t)l3_graph_bytes(shadow_gp) : 0;
        int64_t sh_vis_b = shadow_vis ? shadow_vis->allocated_bytes() : 0;
        int64_t sh_meta_b = (int64_t)shadow_v2s.capacity() * (int64_t)sizeof(int32_t)
                          + (int64_t)shadow_valive.capacity() * (int64_t)sizeof(uint8_t)
                          + (int64_t)shadow_vef.capacity() * (int64_t)sizeof(int32_t);
        dual_gp_b = cur_gp_b + sh_gp_b;
        dual_vis_b = cur_vis_b + sh_vis_b;
        dual_meta_b = cur_meta_b + sh_meta_b;
        if (ss->write_epoch != snap_epoch) {
            // Intervening write detected! Abort swap cleanly rather than silently losing concurrent writes.
            swap_rc = -2;
        } else {
            old_gp = ss->gp;
            old_vis = ss->vis;
            ss->gp = shadow_gp;
            ss->vis = shadow_vis;
            ss->ver_to_slot.swap(shadow_v2s);
            ss->ver_alive.swap(shadow_valive);
            ss->ver_ef.swap(shadow_vef);
            ss->write_epoch++;
            shadow_gp = nullptr;
            shadow_vis = nullptr;
        }
        post_gp_b = ss->gp ? (int64_t)l3_graph_bytes(ss->gp) : 0;
        post_vis_b = ss->vis ? ss->vis->allocated_bytes() : 0;
        post_meta_b = ss->meta_allocated_bytes();
    }
    double sw_s = std::chrono::duration<double>(Clock::now() - ts0).count();
    delete old_gp;
    delete old_vis;
    delete shadow_gp;
    delete shadow_vis;

    if (stage_secs_out) {
        stage_secs_out[0] = fg_s;
        stage_secs_out[1] = bg_build_s;
        stage_secs_out[2] = bg_conv_s;
        stage_secs_out[3] = bg_meta_s;
        stage_secs_out[4] = bg_cal_s;
    }
    if (bg_total_secs_out) *bg_total_secs_out = bg_tot_s;
    if (swap_secs_out) *swap_secs_out = sw_s;
    if (reader_q_done_out) *reader_q_done_out = q_done;
    if (surv_nodes_out) *surv_nodes_out = n_surv_nodes;
    if (mem_bytes_out) {
        mem_bytes_out[0] = pre_gp_b;
        mem_bytes_out[1] = pre_vis_b;
        mem_bytes_out[2] = pre_meta_b;
        mem_bytes_out[3] = dual_gp_b;
        mem_bytes_out[4] = dual_vis_b;
        mem_bytes_out[5] = dual_meta_b;
        mem_bytes_out[6] = post_gp_b;
        mem_bytes_out[7] = post_vis_b;
        mem_bytes_out[8] = post_meta_b;
    }
    return swap_rc;
}

// Preserve the public signature and original calibration of existing clients.
int espalier_serving_op_delete_history_async_ex(
    void* p, const int32_t* del_vids, int n_del,
    const float* X,
    const float* Q_reader, int nq_reader, int32_t reader_vid, int reader_ef,
    const int32_t* cal_vids, int n_cal,
    const float* cal_Q_flat, const int32_t* cal_gt_flat, const int32_t* cal_q_off,
    int cal_k, double cal_target,
    int M, int efC, int bg_threads,
    double* stage_secs_out, double* bg_total_secs_out, double* swap_secs_out,
    int* reader_q_done_out, int* surv_nodes_out,
    int32_t* cal_ef_out, double* cal_rec_out, double* cal_ms_out,
    int64_t* mem_bytes_out) {
    return espalier_serving_op_delete_history_async_policy(
        p, del_vids, n_del, X, Q_reader, nq_reader, reader_vid, reader_ef,
        cal_vids, n_cal, cal_Q_flat, cal_gt_flat, cal_q_off, cal_k, cal_target,
        M, efC, bg_threads, stage_secs_out, bg_total_secs_out, swap_secs_out,
        reader_q_done_out, surv_nodes_out, cal_ef_out, cal_rec_out, cal_ms_out,
        mem_bytes_out, 0);
}

void espalier_serving_op_delete_history_async(
    void* p, const int32_t* del_vids, int n_del,
    const float* X,
    const float* Q_reader, int nq_reader, int32_t reader_vid, int reader_ef,
    const int32_t* cal_vids, int n_cal,
    const float* cal_Q_flat, const int32_t* cal_gt_flat, const int32_t* cal_q_off,
    int cal_k, double cal_target,
    int M, int efC, int bg_threads,
    double* stage_secs_out, double* bg_total_secs_out, double* swap_secs_out,
    int* reader_q_done_out, int* surv_nodes_out,
    int32_t* cal_ef_out, double* cal_rec_out, double* cal_ms_out) {
    (void)espalier_serving_op_delete_history_async_ex(
        p, del_vids, n_del, X, Q_reader, nq_reader, reader_vid, reader_ef,
        cal_vids, n_cal, cal_Q_flat, cal_gt_flat, cal_q_off, cal_k, cal_target,
        M, efC, bg_threads, stage_secs_out, bg_total_secs_out, swap_secs_out,
        reader_q_done_out, surv_nodes_out, cal_ef_out, cal_rec_out, cal_ms_out,
        nullptr);
}

// Measure allocated bytes of BranchRegistry for online state accounting
int64_t espalier_branch_reg_bytes(void* reg) {
    if (!reg) return 0;
    auto* R = static_cast<BranchRegistry*>(reg);
    std::shared_lock<std::shared_mutex> lk(R->mtx);
    int64_t b = (int64_t)sizeof(BranchRegistry)
              + (int64_t)R->branches.bucket_count() * (int64_t)sizeof(void*)
              + (int64_t)R->branches.size() * (int64_t)(sizeof(int32_t) + sizeof(BranchRec) + 2 * sizeof(void*));
    for (const auto& kv : R->branches) {
        b += (int64_t)kv.second.add_gids.capacity() * (int64_t)sizeof(int32_t);
        b += (int64_t)kv.second.rem_gids.capacity() * (int64_t)sizeof(int32_t);
    }
    return b;
}

// Keep standalone branch registry helpers for LiveOnlineManager & backward compatibility
void* espalier_branch_reg_create() { return new BranchRegistry(); }
void espalier_branch_reg_free(void* reg) { delete static_cast<BranchRegistry*>(reg); }
int espalier_branch_reg_size(void* reg) {
    auto* R = static_cast<BranchRegistry*>(reg);
    std::shared_lock<std::shared_mutex> lk(R->mtx);
    int alive = 0;
    for (const auto& kv : R->branches) if (!kv.second.deleted) ++alive;
    return alive;
}
void espalier_op_branch_create(void* reg, int32_t branch_id, int32_t parent_id, int32_t seg_id, double* secs_out) {
    auto t0 = Clock::now();
    auto* R = static_cast<BranchRegistry*>(reg);
    std::unique_lock<std::shared_mutex> lk(R->mtx);
    BranchRec rec;
    rec.branch_id = branch_id;
    rec.parent_slot = parent_id;
    rec.slot = seg_id;
    R->branches[branch_id] = std::move(rec);
    *secs_out = std::chrono::duration<double>(Clock::now() - t0).count();
}
void espalier_op_delete_branch(void* reg, int32_t branch_id, uint64_t* bm, int n_words, double* secs_out) {
    auto t0 = Clock::now();
    if (reg) {
        auto* R = static_cast<BranchRegistry*>(reg);
        std::unique_lock<std::shared_mutex> lk(R->mtx);
        auto it = R->branches.find(branch_id);
        if (it != R->branches.end()) {
            it->second.deleted = true;
            it->second.add_gids.clear();
            it->second.rem_gids.clear();
        }
    }
    if (bm && n_words > 0) std::memset(bm, 0, (size_t)n_words * sizeof(uint64_t));
    *secs_out = std::chrono::duration<double>(Clock::now() - t0).count();
}
void espalier_op_delete_history(uint64_t** bms, int n_bms, int n_words, double* secs_out) {
    auto t0 = Clock::now();
    for (int i = 0; i < n_bms; ++i) {
        if (bms[i]) std::memset(bms[i], 0, (size_t)n_words * sizeof(uint64_t));
    }
    *secs_out = std::chrono::duration<double>(Clock::now() - t0).count();
}

// ----------------------------------------------------------------------------
// 32-Thread Mixed-Version Query Stream Dispatcher (R5 Throughput)
// - Uses unified C++ SegmentVis directly
// - Allocates & warms worker scratch BEFORE starting timer (barrier before t0!)
// - Allocates dmark/dval ONLY if any segment actually uses branch deltas
// - Reports actual OpenMP worker thread count
// ----------------------------------------------------------------------------
void espalier_run_mixed_stream_v2(
    void** graphs, void** vis_ptrs, int n_graphs, const float* X, int dim,
    const float* Q_pool, int n_stream,
    const int32_t* q_vec_idx, const int32_t* q_seg_idx, const int32_t* q_slot, const int32_t* q_ef,
    int k, int threads,
    int32_t* oi, float* od, uint64_t* ndist, double* wall_secs_out, int* actual_threads_out) {
    int max_n = 1;
    bool any_delta = false;
    for (int s = 0; s < n_graphs; ++s) {
        if (graphs[s]) max_n = std::max(max_n, static_cast<Graph*>(graphs[s])->n);
        if (vis_ptrs[s] && static_cast<SegmentVis*>(vis_ptrs[s])->has_branch_deltas()) any_delta = true;
    }

    Clock::time_point t0, t1;
    int real_threads = 1;
    omp_set_num_threads(threads);
#pragma omp parallel
    {
        // Allocate and prefault worker scratch BEFORE timer barrier
        std::vector<uint32_t> vis((size_t)max_n, 0);
        uint32_t st = 0;
        std::vector<uint32_t> dmark(any_delta ? (size_t)max_n : 0, 0);
        std::vector<uint8_t> dval(any_delta ? (size_t)max_n : 0, 0);
        uint32_t dstamp = 0;
#pragma omp barrier
#pragma omp master
        {
            real_threads = omp_get_num_threads();
            t0 = Clock::now();
        }
#pragma omp barrier
#pragma omp for schedule(dynamic, 16)
        for (int i = 0; i < n_stream; ++i) {
            int s = q_seg_idx[i];
            const Graph& g = *static_cast<Graph*>(graphs[s]);
            const SegmentVis& sv = *static_cast<SegmentVis*>(vis_ptrs[s]);
            const float* q = Q_pool + (size_t)q_vec_idx[i] * dim;
            uint64_t cnt = 0;
            search_seg_vis_one(g, sv, q_slot[i], X, q, q_ef[i], k,
                               vis, st, dmark, dval, dstamp,
                               oi + (size_t)i * k, od + (size_t)i * k, cnt);
            ndist[i] = cnt;
        }
#pragma omp barrier
#pragma omp master
        {
            t1 = Clock::now();
        }
    }
    *wall_secs_out = std::chrono::duration<double>(t1 - t0).count();
    if (actual_threads_out) *actual_threads_out = real_threads;
}

// 32-Thread Mixed-Version Stream for A6birth using unified SegmentVis (skips empty epochs, warmed scratch)
void espalier_run_mixed_stream_a6_v2(
    void** ep_graphs, void** ep_vis, int n_epochs, const float* X, int dim,
    const float* Q_pool, int n_stream,
    const int32_t* q_vec_idx, const int32_t* q_emax, const int32_t* q_ef,
    const int32_t* q_ep_slots,  // flattened [n_stream * n_epochs], -1 if not present/empty
    int k, int threads,
    int32_t* oi, float* od, uint64_t* ndist, double* wall_secs_out, int* actual_threads_out) {
    int max_n = 1;
    bool any_delta = false;
    for (int e = 0; e < n_epochs; ++e) {
        if (ep_graphs[e]) max_n = std::max(max_n, static_cast<Graph*>(ep_graphs[e])->n);
        if (ep_vis[e] && static_cast<SegmentVis*>(ep_vis[e])->has_branch_deltas()) any_delta = true;
    }
    Clock::time_point t0, t1;
    int real_threads = 1;
    omp_set_num_threads(threads);
#pragma omp parallel
    {
        std::vector<uint32_t> vis((size_t)max_n, 0);
        uint32_t st = 0;
        std::vector<uint32_t> dmark(any_delta ? (size_t)max_n : 0, 0);
        std::vector<uint8_t> dval(any_delta ? (size_t)max_n : 0, 0);
        uint32_t dstamp = 0;
        std::vector<int32_t> tmp_i((size_t)k);
        std::vector<float> tmp_d((size_t)k);
        std::vector<P> merged;
        merged.reserve((size_t)std::max(1, n_epochs) * k);
#pragma omp barrier
#pragma omp master
        {
            real_threads = omp_get_num_threads();
            t0 = Clock::now();
        }
#pragma omp barrier
#pragma omp for schedule(dynamic, 16)
        for (int i = 0; i < n_stream; ++i) {
            const float* q = Q_pool + (size_t)q_vec_idx[i] * dim;
            int emax = q_emax[i];
            int ef = q_ef[i];
            uint64_t cnt_tot = 0;
            merged.clear();
            for (int e = 0; e <= emax; ++e) {
                if (!ep_graphs[e] || !ep_vis[e]) continue;
                int32_t slot = q_ep_slots[(size_t)i * n_epochs + e];
                if (slot == std::numeric_limits<int32_t>::min()) continue;
                const SegmentVis& sv = *static_cast<SegmentVis*>(ep_vis[e]);
                if (!sv.is_slot_nonempty(slot)) continue;  // skip proven-empty epochs!
                uint64_t cnt = 0;
                search_seg_vis_one(*static_cast<Graph*>(ep_graphs[e]), sv, slot, X, q, ef, k,
                                   vis, st, dmark, dval, dstamp, tmp_i.data(), tmp_d.data(), cnt);
                cnt_tot += cnt;
                for (int j = 0; j < k; ++j) {
                    if (tmp_i[j] >= 0) merged.push_back({tmp_d[j], tmp_i[j]});
                }
            }
            std::sort(merged.begin(), merged.end(), [](const P& a, const P& b) {
                if (a.first != b.first) return a.first < b.first;
                return a.second < b.second;
            });
            int c = std::min(k, (int)merged.size());
            for (int j = 0; j < c; ++j) { oi[(size_t)i * k + j] = merged[j].second; od[(size_t)i * k + j] = merged[j].first; }
            for (int j = c; j < k; ++j) { oi[(size_t)i * k + j] = -1; od[(size_t)i * k + j] = 1e30f; }
            ndist[i] = cnt_tot;
        }
#pragma omp barrier
#pragma omp master
        {
            t1 = Clock::now();
        }
    }
    *wall_secs_out = std::chrono::duration<double>(t1 - t0).count();
    if (actual_threads_out) *actual_threads_out = real_threads;
}

// ----------------------------------------------------------------------------
// Packed uint16_t Two-Tier Batch Search & Per-Query Branch-Switch Microbench
// ----------------------------------------------------------------------------
void espalier_run_twotier16(void* gp, const float* X,
                        uint16_t ver16,
                        const uint16_t* b16, const uint16_t* d16,
                        const int32_t* ov_off, const uint16_t* ov_b, const uint16_t* ov_d,
                        const int32_t* ov_ext_idx,
                        const int32_t* add_lids, int nadd,
                        const int32_t* rem_lids, int nrem,
                        const float* Q, int nq, int ef, int k, int threads,
                        int32_t* oi, float* od, uint64_t* ndist, double* qsecs) {
    auto* g = static_cast<Graph*>(gp);
    int dim = g->dim;
    bool has_delta = (nadd > 0 || nrem > 0);
    omp_set_num_threads(threads);
#pragma omp parallel
    {
        std::vector<uint32_t> vis(g->n, 0);
        uint32_t st = 0;
        std::vector<uint32_t> dmark;
        std::vector<uint8_t> dval;
        uint32_t dstamp = 1;
        if (has_delta) {
            dmark.assign(g->n, 0);
            dval.assign(g->n, 0);
            for (int j = 0; j < nadd; ++j) { dmark[add_lids[j]] = dstamp; dval[add_lids[j]] = 1; }
            for (int j = 0; j < nrem; ++j) { dmark[rem_lids[j]] = dstamp; dval[rem_lids[j]] = 0; }
        }
        const uint32_t* dm_ptr = has_delta ? dmark.data() : nullptr;
        const uint8_t* dv_ptr = has_delta ? dval.data() : nullptr;
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < nq; ++i) {
            uint64_t cnt = 0;
            auto t0 = Clock::now();
            s_inline_twotier16(*g, X, ver16, b16, d16, ov_off, ov_b, ov_d, ov_ext_idx,
                               dm_ptr, dv_ptr, dstamp, Q + (size_t)i * dim, ef, k,
                               vis, st, oi + (size_t)i * k, od + (size_t)i * k, cnt);
            qsecs[i] = std::chrono::duration<double>(Clock::now() - t0).count();
            ndist[i] = cnt;
        }
    }
}

void espalier_run_twotier16_perq_switch(void* gp, const float* X,
                                    uint16_t ver16,
                                    const uint16_t* b16, const uint16_t* d16,
                                    const int32_t* ov_off, const uint16_t* ov_b, const uint16_t* ov_d,
                                    const int32_t* ov_ext_idx,
                                    const int32_t* add_lids, int nadd,
                                    const int32_t* rem_lids, int nrem,
                                    const float* Q, int nq, int ef, int k, int threads,
                                    int32_t* oi, float* od, uint64_t* ndist, double* qsecs) {
    auto* g = static_cast<Graph*>(gp);
    int dim = g->dim;
    omp_set_num_threads(threads);
#pragma omp parallel
    {
        std::vector<uint32_t> vis(g->n, 0);
        uint32_t st = 0;
        std::vector<uint32_t> dmark(g->n, 0);
        std::vector<uint8_t> dval(g->n, 0);
        uint32_t dstamp = 0;
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < nq; ++i) {
            uint64_t cnt = 0;
            auto t0 = Clock::now();
            stamp_next(dmark, dstamp);
            for (int j = 0; j < nadd; ++j) { dmark[add_lids[j]] = dstamp; dval[add_lids[j]] = 1; }
            for (int j = 0; j < nrem; ++j) { dmark[rem_lids[j]] = dstamp; dval[rem_lids[j]] = 0; }
            s_inline_twotier16(*g, X, ver16, b16, d16, ov_off, ov_b, ov_d, ov_ext_idx,
                               dmark.data(), dval.data(), dstamp, Q + (size_t)i * dim, ef, k,
                               vis, st, oi + (size_t)i * k, od + (size_t)i * k, cnt);
            qsecs[i] = std::chrono::duration<double>(Clock::now() - t0).count();
            ndist[i] = cnt;
        }
    }
}

void espalier_run_exact_subset(const float* X, int dim, const int32_t* gids, int ng,
                           const float* Q, int nq, int k, int threads,
                           int32_t* oi, float* od, uint64_t* ndist, double* qsecs) {
    omp_set_num_threads(threads);
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < nq; ++i) {
        uint64_t cnt = 0;
        auto t0 = Clock::now();
        const float* q = Q + (size_t)i * dim;
        MaxQ top;
        float lb = 1e30f;
        for (int j = 0; j < ng; ++j) {
            if (j + 4 < ng) __builtin_prefetch(X + (size_t)gids[j + 4] * dim, 0, 1);
            float d = l2_sq(q, X + (size_t)gids[j] * dim, dim, cnt);
            if ((int)top.size() < k || d < lb) {
                top.push({d, gids[j]});
                if ((int)top.size() > k) top.pop();
                if ((int)top.size() >= k) lb = top.top().first;
            }
        }
        std::vector<P> r;
        while (!top.empty()) { r.push_back(top.top()); top.pop(); }
        std::sort(r.begin(), r.end(), [](const P& a, const P& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        int c = std::min(k, (int)r.size());
        for (int j = 0; j < c; ++j) { oi[(size_t)i * k + j] = r[j].second; od[(size_t)i * k + j] = r[j].first; }
        for (int j = c; j < k; ++j) { oi[(size_t)i * k + j] = -1; od[(size_t)i * k + j] = 1e30f; }
        qsecs[i] = std::chrono::duration<double>(Clock::now() - t0).count();
        ndist[i] = cnt;
    }
}

// ----------------------------------------------------------------------------
// Shadow ef calibration:
//   - espalier_calibrate_shadow_ef_ascending: registered common ascending R_EF_GRID
//   - espalier_calibrate_shadow_ef: share-hinted diagnostic only
// ----------------------------------------------------------------------------
static double eval_ef_dense_recall(const Graph& g, const float* X, const uint64_t* f,
                                   const float* Q_cal, const int32_t* gt_gids, int nq_cal, int k,
                                   int ef, int threads) {
    int dim = g.dim;
    std::vector<int32_t> oi((size_t)nq_cal * k, -1);
    std::vector<float> od((size_t)nq_cal * k, 1e30f);
    omp_set_num_threads(threads);
#pragma omp parallel
    {
        std::vector<uint32_t> vis((size_t)std::max(1, g.n), 0);
        uint32_t st = 0;
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < nq_cal; ++i) {
            uint64_t cnt = 0;
            s_inline(g, X, f, Q_cal + (size_t)i * dim, ef, k, vis, st,
                     oi.data() + (size_t)i * k, od.data() + (size_t)i * k, cnt);
        }
    }
    int64_t hits = 0, denom = 0;
    for (int i = 0; i < nq_cal; ++i) {
        const int32_t* gt = gt_gids + (size_t)i * k;
        const int32_t* res = oi.data() + (size_t)i * k;
        int valid_gt = 0;
        for (int b = 0; b < k; ++b) if (gt[b] >= 0) ++valid_gt;
        denom += valid_gt;
        for (int a = 0; a < k; ++a) {
            int32_t id = res[a];
            if (id < 0) continue;
            for (int b = 0; b < k; ++b) {
                if (gt[b] == id) { ++hits; break; }
            }
        }
    }
    return (double)hits / (double)std::max<int64_t>(1, denom);
}

static void calibrate_shadow_ef_from_floor(void* gp, const float* X, const uint64_t* f,
                                           const float* Q_cal, const int32_t* gt_gids, int nq_cal, int k,
                                           double target_recall, int threads, int ef_floor,
                                           int* ef_out, double* recall_out, double* cal_ms_out, int fine_step) {
    auto t0 = Clock::now();
    const Graph& g = *static_cast<Graph*>(gp);
    static const int GRID[] = {
        16, 24, 32, 48, 64, 96, 128, 192, 256, 384,
        512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192
    };
    const int first_ef = std::max(GRID[0], ef_floor);
    int best_ef = first_ef;
    double best_r = eval_ef_dense_recall(g, X, f, Q_cal, gt_gids, nq_cal, k, best_ef, threads);
    for (int ef : GRID) {
        if (best_r >= target_recall) break;
        if (ef <= first_ef) continue;
        // Fill only the gap to the next coarse point. Never inspect Q_test.
        if (fine_step > 0) {
            for (int e = first_ef + fine_step; e < ef; e += fine_step) {
                double r = eval_ef_dense_recall(g, X, f, Q_cal, gt_gids, nq_cal, k, e, threads);
                if (r > best_r) { best_r = r; best_ef = e; }
                if (best_r >= target_recall) break;
            }
            if (best_r >= target_recall) break;
            fine_step = 0;
        }
        double r = eval_ef_dense_recall(g, X, f, Q_cal, gt_gids, nq_cal, k, ef, threads);
        if (r > best_r) { best_r = r; best_ef = ef; }
    }
    *ef_out = best_ef;
    *recall_out = best_r;
    *cal_ms_out = std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;
}

// Equal-recall rule: first coarse grid point reaching the target; if it is not the first grid point,
// rescan upward from the previous grid point in espalier_iso_fine_step steps and take the first ef reaching the
// target, else the coarse point. Uses Q_cal only. A miss returns the best ef seen with its recall.
static void calibrate_shadow_ef_iso(void* gp, const float* X, const uint64_t* f,
                                    const float* Q_cal, const int32_t* gt_gids, int nq_cal, int k,
                                    double target_recall, int threads,
                                    int* ef_out, double* recall_out, double* cal_ms_out) {
    auto t0 = Clock::now();
    const Graph& g = *static_cast<Graph*>(gp);
    static const int GRID[] = {
        16, 24, 32, 48, 64, 96, 128, 192, 256, 384,
        512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192
    };
    constexpr int NG = (int)(sizeof(GRID) / sizeof(GRID[0]));
    int best_ef = GRID[0];
    double best_r = -1.0;
    int hit = -1;
    double hit_r = 0.0;
    for (int i = 0; i < NG; ++i) {
        double r = eval_ef_dense_recall(g, X, f, Q_cal, gt_gids, nq_cal, k, GRID[i], threads);
        if (r > best_r) { best_r = r; best_ef = GRID[i]; }
        if (r >= target_recall) { hit = i; hit_r = r; break; }
    }
    if (hit > 0) {
        const int lo = GRID[hit - 1], hi = GRID[hit];
        const int step = espalier_iso_fine_step(lo);
        best_ef = hi; best_r = hit_r;
        for (int e = lo + step; e < hi; e += step) {
            double r = eval_ef_dense_recall(g, X, f, Q_cal, gt_gids, nq_cal, k, e, threads);
            if (r >= target_recall) { best_ef = e; best_r = r; break; }
        }
    } else if (hit == 0) {
        best_ef = GRID[0]; best_r = hit_r;
    }
    *ef_out = best_ef;
    *recall_out = best_r;
    *cal_ms_out = std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;
}

void espalier_calibrate_shadow_ef_ascending(void* gp, const float* X, const uint64_t* f,
                                        const float* Q_cal, const int32_t* gt_gids, int nq_cal, int k,
                                        double target_recall, int threads,
                                        int* ef_out, double* recall_out, double* cal_ms_out) {
    calibrate_shadow_ef_from_floor(gp, X, f, Q_cal, gt_gids, nq_cal, k, target_recall, threads, 0,
                                   ef_out, recall_out, cal_ms_out);
}

void espalier_calibrate_shadow_ef(void* gp, const float* X, const uint64_t* f,
                              const float* Q_cal, const int32_t* gt_gids, int nq_cal, int k,
                              int ef_old, double share_old, double share_new, double target_recall,
                              int threads, int* ef_out, double* recall_out, double* cal_ms_out) {
    auto t0 = Clock::now();
    const Graph& g = *static_cast<Graph*>(gp);
    static const int GRID[] = {
        16, 24, 32, 48, 64, 96, 128, 192, 256, 384,
        512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192
    };
    constexpr int NG = (int)(sizeof(GRID) / sizeof(GRID[0]));
    double ratio = std::max(1.0, share_new / std::max(1e-6, share_old));
    int ef_hint = std::max(16, (int)std::llround((double)std::max(16, ef_old) * std::pow(ratio, 0.85)));
    int idx = 0;
    while (idx + 1 < NG && GRID[idx] < ef_hint) ++idx;
    double r_cur = eval_ef_dense_recall(g, X, f, Q_cal, gt_gids, nq_cal, k, GRID[idx], threads);
    int best_idx = idx;
    double best_r = r_cur;
    if (r_cur >= target_recall) {
        while (idx > 0) {
            double r_prev = eval_ef_dense_recall(g, X, f, Q_cal, gt_gids, nq_cal, k, GRID[idx - 1], threads);
            if (r_prev >= target_recall) { --idx; best_idx = idx; best_r = r_prev; }
            else break;
        }
    } else {
        while (idx + 1 < NG && best_r < target_recall) {
            ++idx;
            double r_nxt = eval_ef_dense_recall(g, X, f, Q_cal, gt_gids, nq_cal, k, GRID[idx], threads);
            if (r_nxt > best_r) { best_r = r_nxt; best_idx = idx; }
            if (r_nxt >= target_recall) { best_r = r_nxt; best_idx = idx; break; }
        }
    }
    *ef_out = GRID[best_idx];
    *recall_out = best_r;
    *cal_ms_out = std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;
}

// ----------------------------------------------------------------------------
// Real AVX-512 SQ8 Quantized Search (for R6 — deterministic tie-break by gid!)
// ----------------------------------------------------------------------------
void espalier_run_sq8_dense(void* gp, const uint8_t* X8, const uint64_t* f,
                        const uint8_t* Q8, int nq, int ef, int k, int threads,
                        int32_t* oi, float* od, uint64_t* ndist, double* qsecs) {
    auto* g = static_cast<Graph*>(gp);
    int dim = g->dim;
    omp_set_num_threads(threads);
#pragma omp parallel
    {
        std::vector<uint32_t> vis((size_t)std::max(1, g->n), 0);
        uint32_t st = 0;
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < nq; ++i) {
            uint64_t cnt = 0;
            auto t0 = Clock::now();
            s_inline_sq8(*g, X8, f, Q8 + (size_t)i * dim, ef, k, vis, st,
                         oi + (size_t)i * k, od + (size_t)i * k, cnt);
            qsecs[i] = std::chrono::duration<double>(Clock::now() - t0).count();
            ndist[i] = cnt;
        }
    }
}

void espalier_run_sq8_exact(const uint8_t* X8, int dim, const int32_t* gids, int ng,
                        const uint8_t* Q8, int nq, int k, int threads,
                        int32_t* oi, float* od, uint64_t* ndist, double* qsecs) {
    omp_set_num_threads(threads);
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < nq; ++i) {
        uint64_t cnt = 0;
        auto t0 = Clock::now();
        const uint8_t* q8 = Q8 + (size_t)i * dim;
        // Deterministic max-heap breaking distance ties by keeping smaller gid
        auto cmp = [](const P& a, const P& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        };
        std::priority_queue<P, std::vector<P>, decltype(cmp)> top(cmp);
        for (int j = 0; j < ng; ++j) {
            if (j + 4 < ng) __builtin_prefetch(X8 + (size_t)gids[j + 4] * dim, 0, 1);
            float d = l2_sq_sq8(q8, X8 + (size_t)gids[j] * dim, dim, cnt);
            P cand{d, gids[j]};
            if ((int)top.size() < k || cmp(cand, top.top())) {
                top.push(cand);
                if ((int)top.size() > k) top.pop();
            }
        }
        std::vector<P> r;
        while (!top.empty()) { r.push_back(top.top()); top.pop(); }
        std::sort(r.begin(), r.end(), cmp);
        int c = std::min(k, (int)r.size());
        for (int j = 0; j < c; ++j) { oi[(size_t)i * k + j] = r[j].second; od[(size_t)i * k + j] = r[j].first; }
        for (int j = c; j < k; ++j) { oi[(size_t)i * k + j] = -1; od[(size_t)i * k + j] = 1e30f; }
        qsecs[i] = std::chrono::duration<double>(Clock::now() - t0).count();
        ndist[i] = cnt;
    }
}

// Isolated edge-drop GC: calls l3b_gc(mode=0) so tombstones, upper-level pruning, and dead-enterpoint
// replacement are IDENTICAL to in-place repair (l3b_gc mode=1)
void espalier_edge_drop_gc(void* gp, const float* X, const uint8_t* dead, int threads, double* secs_out) {
    auto t0 = Clock::now();
    long long out[3] = {0, 0, 0};
    l3b_gc(gp, X, dead, 0, threads, out);
    *secs_out = std::chrono::duration<double>(Clock::now() - t0).count();
}

void espalier_tombstone_bitmaps(uint64_t** bms, int n_bms, int n_words, double* ms_out) {
    auto t0 = Clock::now();
    for (int i = 0; i < n_bms; ++i) {
        if (bms[i]) std::memset(bms[i], 0, (size_t)n_words * sizeof(uint64_t));
    }
    *ms_out = std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;
}

}  // extern "C"
