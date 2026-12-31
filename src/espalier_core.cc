// Espalier core: visibility structures, routing, layout programs, lifecycle operations and reclamation.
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
// Visibility structure of a segment, and the routing table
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

    // Per-slot non-empty bit (1 byte per slot)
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

// Segment and slot of every version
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
// Search with the interval encoding: 4 bytes per node, plus sorted deltas for branch versions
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

struct TopCmpGid {
    const int32_t* gid;
    // Max-heap comparator: returns true if a is BETTER than b (smaller dist, or equal dist & smaller gid),
    // so the WORST element stays at top.top().
    bool operator()(const P& a, const P& b) const {
        if (a.first != b.first) return a.first < b.first;
        return gid[a.second] < gid[b.second];
    }
};

using MaxQGid = std::priority_queue<P, std::vector<P>, TopCmpGid>;

// ============================================================================
// Helpers of the layout programs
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
// Branch registry, and a segment for concurrent readers and one writer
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

struct BranchRegistry {
    std::shared_mutex mtx;
    std::unordered_map<int32_t, BranchRec> branches;
};

struct ServingSeg {
    std::shared_mutex rw_mtx;
    Graph* gp = nullptr;
    SegmentVis* vis = nullptr;
    BranchRegistry reg;
    std::vector<int32_t> ver_to_slot;  // version id -> slot
    std::vector<uint8_t> ver_alive;    // version id -> 1 if live
    std::vector<int32_t> ver_ef;       // version id -> calibrated ef, or -1
    uint64_t write_epoch = 0;          // counts writes, so that compaction notices a concurrent one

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

// Writes the visibility of one slot as one byte per node.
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

// Routing table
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

// ----------------------------------------------------------------------------
// Layout programs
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

// Weighted layout, a one-dimensional dynamic program with a Lagrangian on the node count: grp_term[i] = sum_{v in G_i} w_v * |C_v|^(-alpha)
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

// ----------------------------------------------------------------------------
// Lifecycle operations of a concurrent segment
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

int32_t espalier_serving_get_ver_ef(void* p, int32_t vid) {
    auto* ss = static_cast<ServingSeg*>(p);
    std::shared_lock<std::shared_mutex> lk(ss->rw_mtx);
    if (vid < 0 || vid >= (int32_t)ss->ver_ef.size()) return -1;
    return ss->ver_ef[vid];
}

// Searches a version by its stable id under the shared lock.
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

// Writes the sorted vector ids that version `vid` holds. Returns their number, or -1 if the version is not live.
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

// Creates a branch version by copying the bitmap of its parent.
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

// Adds a version that holds the vectors of its parent without del_gids and with add_gids.
// Only vectors that the graph does not hold yet are inserted. Earlier versions keep their visibility.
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

    // Build gid -> local_id map to find the added vectors that the graph already holds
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
        // Deletions change the bitmap of the new version only
        for (int i = 0; i < ndel; ++i) {
            auto it = g2l.find(del_gids[i]);
            if (it != g2l.end()) {
                int32_t u = it->second;
                dst[u >> 6] &= ~(1ULL << (u & 63));
            }
        }
        // Added vectors that the graph already held
        for (int32_t u : rebirth_lids) {
            dst[u >> 6] |= (1ULL << (u & 63));
        }
        // Newly inserted nodes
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

// Deletes a version: it is no longer found, and its bitmap is cleared.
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

static void calibrate_shadow_ef(void* gp, const float* X, const uint64_t* f,
                                    const float* Q_cal, const int32_t* gt_gids, int nq_cal, int k,
                                    double target_recall, int threads,
                                    int* ef_out, double* recall_out);

// Step of the ef calibration between two coarse grid points.
int espalier_iso_fine_step(int ef_lo) {
    if (ef_lo <= 0) return 8;
    return std::max(8, 8 * ((ef_lo + 255) / 256));
}


// Deletes versions and compacts the segment by shadow rebuilding.
//   1. The versions are tombstoned under the write lock.
//   2. A new graph over the surviving vectors, its visibility and the ef of the calibrated versions are prepared
//      without the write lock, so other threads keep searching the old graph.
//   3. The new structures are swapped in under the write lock, and the old ones are freed.
// Returns 0 after the swap, or -2 if another writer changed the segment meanwhile. The old graph then stays in place.
int espalier_serving_op_delete_history(
    void* p, const int32_t* del_vids, int n_del, const float* X,
    const int32_t* cal_vids, int n_cal,
    const float* cal_Q_flat, const int32_t* cal_gt_flat, const int32_t* cal_q_off,
    int cal_k, double cal_target, int M, int efC, int threads,
    int32_t* cal_ef_out, double* cal_rec_out) {
    auto* ss = static_cast<ServingSeg*>(p);
    const int dim = ss->gp->dim;

    uint64_t snap_epoch = 0;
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

    Graph* shadow_gp = nullptr;
    SegmentVis* shadow_vis = nullptr;
    std::vector<int32_t> shadow_v2s;
    std::vector<uint8_t> shadow_valive;
    std::vector<int32_t> shadow_vef;
    {
        std::vector<int32_t> surv_vids;
        std::vector<std::vector<int32_t>> surv_ver_gids;
        std::vector<int32_t> surv_union;
        size_t total_v2s_sz = 0;
        {
            std::shared_lock<std::shared_mutex> rlk(ss->rw_mtx);
            total_v2s_sz = ss->ver_to_slot.size();
            shadow_vef.assign(total_v2s_sz, -1);
            const Graph& og = *ss->gp;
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
        const int n_surv_nodes = (int)surv_union.size();

        // Build replacement graph
        double bsec = 0.0;
        void* ix = espalier_hnsw_build(X, surv_union.data(), n_surv_nodes, dim, M, efC, threads,
                                 std::max(n_surv_nodes, 16), &bsec);
        shadow_gp = static_cast<Graph*>(espalier_convert(ix));
        espalier_hnsw_free(ix);

        // Visibility over the node order of the new graph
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

        // Calibrate ef on the new graph before it is published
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
                    continue;
                }
                const uint64_t* bm = shadow_vis->dense_bits.data() + (size_t)cslot * shadow_vis->words;
                int ef_c = 16;
                double rec_c = 0.0;
                calibrate_shadow_ef(shadow_gp, X, bm, cal_Q_flat + (size_t)q0 * dim, cal_gt_flat + (size_t)q0 * cal_k,
                                    nqc, cal_k, cal_target, threads, &ef_c, &rec_c);
                shadow_vef[cvid] = ef_c;
                if (cal_ef_out) cal_ef_out[c] = ef_c;
                if (cal_rec_out) cal_rec_out[c] = rec_c;
            }
        }
    }

    Graph* old_gp = nullptr;
    SegmentVis* old_vis = nullptr;
    int swap_rc = 0;
    {
        std::unique_lock<std::shared_mutex> lk(ss->rw_mtx);
        if (ss->write_epoch != snap_epoch) {
            // Another writer changed the segment. Keep the old graph.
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
    }
    delete old_gp;
    delete old_vis;
    delete shadow_gp;
    delete shadow_vis;

    return swap_rc;
}

// Allocated bytes of the branch registry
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

// Branch registry of the online manager
void* espalier_branch_reg_create() { return new BranchRegistry(); }
void espalier_branch_reg_free(void* reg) { delete static_cast<BranchRegistry*>(reg); }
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
// Calibration of ef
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

// Smallest ef that reaches the target recall: first on a coarse grid, then in fine steps from the previous grid point.
// Without a hit, the ef with the best recall is returned.
static void calibrate_shadow_ef(void* gp, const float* X, const uint64_t* f,
                                    const float* Q_cal, const int32_t* gt_gids, int nq_cal, int k,
                                    double target_recall, int threads,
                                    int* ef_out, double* recall_out) {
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
}


// Union over all current slots. A branch removal cannot erase its parent's
// ownership. Any branch additions must be kept even without a spine interval.
int espalier_live_nodes(void* vp, uint8_t* out, int n) {
    const auto* sv = static_cast<const SegmentVis*>(vp);
    if (!sv || !out || n < 0 || n != sv->n_nodes) return -1;
    if (sv->mode == 0 || sv->mode == 1) {
        std::fill_n(out, n, static_cast<uint8_t>(sv->mode));
    } else if (sv->mode == 2) {
        if (sv->words != (n+63)/64 ||
            sv->dense_bits.size() != (size_t)sv->n_versions*sv->words) return -2;
        for (int w = 0; w < sv->words; ++w) {
            uint64_t mask = 0;
            for (int v = 0; v < sv->n_versions; ++v)
                mask |= sv->dense_bits[(size_t)v*sv->words+w];
            for (int b = 0; b < 64 && 64*w+b < n; ++b)
                out[64*w+b] = (mask >> b) & 1;
        }
    } else if (sv->mode == 3) {
        if (sv->b16.size() != (size_t)n) return -3;
        // 0xfffe means absent on the spine. 0xffff is a nonempty
        // multi-interval entry, including entries in the overflow table.
        for (int u = 0; u < n; ++u) out[u] = sv->b16[u] != 0xfffeu;
        for (int u : sv->br_add_lids) {
            if (u < 0 || u >= n) return -4;
            out[u] = 1;
        }
    } else {
        return -5;
    }
    return 0;
}

// The caller prepares visibility, the new route, and a stable old->new map.
// Never allocate a second graph. Resize only downwards, so even unused capacity
// remains charged by Graph::memory_parts. A subsequent insert shrinks as usual.
int espalier_reclaim_nodes(void* gp, const int32_t* map, int old_n, int new_n) {
    auto* g = static_cast<Graph*>(gp);
    if (!g || !map || old_n != g->n || new_n <= 0 || new_n >= old_n) return -1;
    int next = 0, highest = -1, entry = -1;
    // Complete all validation before the first write.
    for (int u = 0; u < old_n; ++u) {
        if (map[u] == -1) continue;
        if (map[u] != next++ || g->deleted[u]) return -2;
        if (g->levels[u] > highest) {
            highest = g->levels[u];
            entry = map[u];
        }
        if (new_n > 1) {
            bool has_edge = false;
            for (int j = 0; j < g->deg0[u]; ++j) {
                int v = g->adj0[(size_t)u*g->M0+j];
                if (map[v] >= 0) { has_edge = true; break; }
            }
            if (!has_edge) return 0;  // Defer to a later full rebuild.
        }
    }
    if (next != new_n) return -3;
    if (map[g->enterpoint] >= 0) entry = map[g->enterpoint];
    int lists = 0, edges = 0;
    for (int u = 0; u < old_n; ++u) {
        const int dst = map[u];
        if (dst < 0) continue;
        int degree = 0;
        for (int j = 0; j < g->deg0[u]; ++j) {
            int v = map[g->adj0[(size_t)u*g->M0+j]];
            if (v >= 0) g->adj0[(size_t)dst*g->M0+degree++] = v;
        }
        g->deg0[dst] = degree;
        g->gid[dst] = g->gid[u];
        g->deleted[dst] = 0;
        g->levels[dst] = g->levels[u];
        // Read both old range bounds first. All destinations are at or
        // behind their source in each of the three flat CSR arrays.
        const int l0 = g->upper_node_off[u], l1 = g->upper_node_off[u+1];
        g->upper_node_off[dst] = lists;
        for (int l = l0; l < l1; ++l) {
            const int a = g->upper_list_off[l], b = g->upper_list_off[l+1];
            g->upper_list_off[lists++] = edges;
            for (int k = a; k < b; ++k) {
                int v = map[g->upper_adj[k]];
                if (v >= 0) g->upper_adj[edges++] = v;
            }
        }
    }
    g->upper_node_off[new_n] = lists;
    g->upper_list_off[lists] = edges;
    g->upper_node_off.resize(new_n+1);
    g->upper_list_off.resize(lists+1);
    g->upper_adj.resize(edges);
    g->gid.resize(new_n);
    g->levels.resize(new_n);
    g->deleted.resize(new_n);
    g->deg0.resize(new_n);
    g->adj0.resize((size_t)new_n*g->M0);
    g->n = new_n;
    g->enterpoint = entry;
    g->max_level = highest;
    return 1;
}

// Checks offsets, entry point and link targets of a graph. Used by the tests.
int espalier_check_remap(void* gp) {
    auto* g = static_cast<Graph*>(gp);
    if (!g || g->n < 1 || g->enterpoint < 0 || g->enterpoint >= g->n ||
        g->levels[g->enterpoint] != g->max_level) return -1;
    if (g->upper_node_off.size() != (size_t)g->n+1 || g->upper_node_off[0] != 0 ||
        g->upper_list_off.size() != (size_t)g->upper_node_off.back()+1 ||
        g->upper_list_off[0] != 0 || (size_t)g->upper_list_off.back() != g->upper_adj.size()) return -2;
    for (int u = 0; u < g->n; ++u) {
        if (g->deg0[u] < 0 || g->deg0[u] > g->M0 || g->levels[u] > g->max_level ||
            g->upper_node_off[u+1]-g->upper_node_off[u] != g->levels[u]) return -3;
        for (int j = 0; j < g->deg0[u]; ++j) {
            int v = g->adj0[(size_t)u*g->M0+j];
            if (v < 0 || v >= g->n || v == u) return -4;
        }
        for (int l = g->upper_node_off[u]; l < g->upper_node_off[u+1]; ++l) {
            if (g->upper_list_off[l] > g->upper_list_off[l+1]) return -5;
            for (int j = g->upper_list_off[l]; j < g->upper_list_off[l+1]; ++j) {
                int v = g->upper_adj[j];
                if (v < 0 || v >= g->n || v == u || g->levels[v] <= l-g->upper_node_off[u]) return -6;
            }
        }
    }
    return 0;
}
}
