// Optional single-writer maintenance extension. All serving code is compiled
// from the same translation unit as the unextended library.
#include "espalier_core.cc"

static_assert(HNSWLIB_USE_PREFETCH == 0, "Use the checked construction settings");

extern "C" {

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
// remains charged by Graph::afull_parts. A subsequent insert shrinks as usual.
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

// Test helper checks CSR, entry point, and all edge targets after a remap.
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
