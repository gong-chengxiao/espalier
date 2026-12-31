"""Bindings of the native core (src/espalier_core.cc): graphs, search, memory accounting, layout programs, visibility."""
from __future__ import annotations
import ctypes
import os
from decimal import Decimal, ROUND_FLOOR
from typing import Dict, List, Optional, Tuple

import numpy as np

CORE_PATH = os.environ.get("ESPALIER_CORE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "espalier_core.so")

c_f = ctypes.POINTER(ctypes.c_float)
c_i32 = ctypes.POINTER(ctypes.c_int32)
c_i64 = ctypes.POINTER(ctypes.c_int64)
c_u8 = ctypes.POINTER(ctypes.c_uint8)
c_u16 = ctypes.POINTER(ctypes.c_uint16)
c_u64 = ctypes.POINTER(ctypes.c_uint64)
c_d = ctypes.POINTER(ctypes.c_double)
c_vp = ctypes.POINTER(ctypes.c_void_p)

_LIB = None


def lib():
    """The native library, loaded once with its signatures."""
    global _LIB
    if _LIB is None:
        if not os.path.exists(CORE_PATH):
            raise ImportError(f"{CORE_PATH} not found. Run build.sh first.")
        L = ctypes.CDLL(CORE_PATH)
        L.espalier_hnsw_build.argtypes = [c_f, c_i32, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, c_d]
        L.espalier_hnsw_build.restype = ctypes.c_void_p
        L.espalier_hnsw_last_dist_comps.argtypes = [ctypes.c_void_p]
        L.espalier_hnsw_last_dist_comps.restype = ctypes.c_uint64
        L.espalier_hnsw_free.argtypes = [ctypes.c_void_p]
        L.espalier_convert.argtypes = [ctypes.c_void_p]
        L.espalier_convert.restype = ctypes.c_void_p
        L.espalier_graph_insert_points.argtypes = [
            ctypes.c_void_p, c_f, c_i32, ctypes.c_int, c_i32, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_d, c_u64,
        ]
        L.espalier_graph_free.argtypes = [ctypes.c_void_p]
        L.espalier_graph_n.argtypes = [ctypes.c_void_p]
        L.espalier_graph_n.restype = ctypes.c_int
        L.espalier_graph_sizeof.argtypes = []
        L.espalier_graph_sizeof.restype = ctypes.c_int
        L.espalier_graph_info.argtypes = [ctypes.c_void_p, c_i32, c_u8]
        L.espalier_graph_memory.argtypes = [ctypes.c_void_p, c_i64]
        L.espalier_account_memory.argtypes = [
            ctypes.c_int64, ctypes.c_int, ctypes.c_int,
            c_vp, ctypes.c_int, c_i64, ctypes.c_int64, ctypes.c_int64, c_i64,
        ]
        L.espalier_vis_create_unfiltered.argtypes = [ctypes.c_int]
        L.espalier_vis_create_unfiltered.restype = ctypes.c_void_p
        L.espalier_vis_create_dense.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u64, c_u8]
        L.espalier_vis_create_dense.restype = ctypes.c_void_p
        L.espalier_vis_create_twotier16.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_u16, c_u16, c_i32, ctypes.c_int, c_u16, c_u16, ctypes.c_int, c_i32, ctypes.c_int,
            c_u16, ctypes.c_int, c_i32, c_i32, ctypes.c_int, c_i32, c_i32, ctypes.c_int, c_u8,
        ]
        L.espalier_vis_create_twotier16.restype = ctypes.c_void_p
        L.espalier_vis_free.argtypes = [ctypes.c_void_p]
        L.espalier_vis_bytes.argtypes = [ctypes.c_void_p]
        L.espalier_vis_bytes.restype = ctypes.c_int64
        L.espalier_vis_sizeof.argtypes = []
        L.espalier_vis_sizeof.restype = ctypes.c_int
        L.espalier_vis_fill_u8_filter.argtypes = [ctypes.c_void_p, ctypes.c_int32, c_u8, ctypes.c_int]
        L.espalier_vis_fill_u8_filter.restype = ctypes.c_int
        L.espalier_routing_create.argtypes = [ctypes.c_int, c_i32, c_i32]
        L.espalier_routing_create.restype = ctypes.c_void_p
        L.espalier_routing_free.argtypes = [ctypes.c_void_p]
        L.espalier_routing_bytes.argtypes = [ctypes.c_void_p]
        L.espalier_routing_bytes.restype = ctypes.c_int64
        L.espalier_routing_sizeof.argtypes = []
        L.espalier_routing_sizeof.restype = ctypes.c_int
        L.espalier_routing_search_vid.argtypes = [
            c_vp, c_vp, ctypes.c_void_p, c_f, ctypes.c_int32,
            c_f, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_i32, c_f, c_u64, c_d,
        ]
        L.espalier_vis_search_slot.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, c_f, ctypes.c_int32,
            c_f, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_i32, c_f, c_u64, c_d,
        ]
        L.espalier_compute_union_matrix.argtypes = [ctypes.c_int, c_i64, c_i32, ctypes.c_int32, c_i64, c_i64, c_d]
        L.espalier_solve_minmax.argtypes = [ctypes.c_int, c_i64, c_i64, ctypes.c_int64, ctypes.c_int,
                                        c_i32, c_i32, c_i32, c_d, c_i64, c_d]
        L.espalier_solve_weighted_dp_grp.argtypes = [
            ctypes.c_int, c_i64, c_d, ctypes.c_int64, ctypes.c_double, ctypes.c_int,
            c_i32, c_i32, c_i32, c_d, c_i64, c_d, c_d,
        ]
        L.espalier_serving_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, c_i32, ctypes.c_int]
        L.espalier_serving_create.restype = ctypes.c_void_p
        L.espalier_serving_free.argtypes = [ctypes.c_void_p]
        L.espalier_serving_get_ver_ef.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        L.espalier_serving_get_ver_ef.restype = ctypes.c_int32
        L.espalier_serving_search_vid.argtypes = [
            ctypes.c_void_p, c_f, ctypes.c_int32, c_f, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, c_i32, c_f, c_u64, c_d,
        ]
        L.espalier_serving_search_vid.restype = ctypes.c_int
        L.espalier_serving_get_visible_gids.argtypes = [ctypes.c_void_p, ctypes.c_int32, c_i32, ctypes.c_int]
        L.espalier_serving_get_visible_gids.restype = ctypes.c_int
        L.espalier_serving_op_branch_create.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, c_d,
        ]
        L.espalier_serving_op_commit.argtypes = [
            ctypes.c_void_p, c_f, ctypes.c_int32, ctypes.c_int32, c_i32, ctypes.c_int, c_i32, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_d, c_u64,
        ]
        L.espalier_serving_op_delete_branch.argtypes = [ctypes.c_void_p, ctypes.c_int32, c_d]
        L.espalier_branch_reg_bytes.argtypes = [ctypes.c_void_p]
        L.espalier_branch_reg_bytes.restype = ctypes.c_int64
        L.espalier_branch_reg_create.argtypes = []
        L.espalier_branch_reg_create.restype = ctypes.c_void_p
        L.espalier_branch_reg_free.argtypes = [ctypes.c_void_p]
        L.espalier_op_branch_create.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_d]
        L.espalier_op_delete_branch.argtypes = [ctypes.c_void_p, ctypes.c_int32, c_u64, ctypes.c_int, c_d]
        L.espalier_run_exact_subset.argtypes = [c_f, ctypes.c_int, c_i32, ctypes.c_int, c_f, ctypes.c_int,
                                            ctypes.c_int, ctypes.c_int, c_i32, c_f, c_u64, c_d]
        L.espalier_live_nodes.argtypes = [ctypes.c_void_p, c_u8, ctypes.c_int]
        L.espalier_live_nodes.restype = ctypes.c_int
        L.espalier_reclaim_nodes.argtypes = [ctypes.c_void_p, c_i32, ctypes.c_int, ctypes.c_int]
        L.espalier_reclaim_nodes.restype = ctypes.c_int
        L.espalier_check_remap.argtypes = [ctypes.c_void_p]
        L.espalier_check_remap.restype = ctypes.c_int
        L.espalier_serving_op_delete_history.argtypes = [
            ctypes.c_void_p, c_i32, ctypes.c_int, c_f, c_i32, ctypes.c_int, c_f, c_i32, c_i32,
            ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i32, c_d,
        ]
        L.espalier_serving_op_delete_history.restype = ctypes.c_int
        _LIB = L
    return _LIB


# ---------------------------------------------------------------- graphs and search
def graph_ids(gp: int) -> np.ndarray:
    """Vector id of every node, in node order."""
    L = lib()
    n = int(L.espalier_graph_n(gp))
    gids, flags = np.empty(n, dtype=np.int32), np.empty(n, dtype=np.uint8)
    L.espalier_graph_info(gp, gids.ctypes.data_as(c_i32), flags.ctypes.data_as(c_u8))
    return gids


def build_graph(X: np.ndarray, ids: np.ndarray, M: int = 16, ef_construction: int = 128, threads: int = 1):
    """Build an HNSW graph over the rows `ids` of X. Returns its handle and the vector id of every node.

    The graph refers to X by row and stores no vector.
    """
    L = lib()
    ids = np.ascontiguousarray(ids, dtype=np.int32)
    secs = ctypes.c_double()
    builder = L.espalier_hnsw_build(X.ctypes.data_as(c_f), ids.ctypes.data_as(c_i32), len(ids), int(X.shape[1]),
                                    M, ef_construction, threads, max(len(ids), 16), ctypes.byref(secs))
    gp = L.espalier_convert(builder)
    L.espalier_hnsw_free(builder)
    return gp, graph_ids(gp)


def _results(nq: int, k: int):
    return (np.empty((nq, k), dtype=np.int32), np.empty((nq, k), dtype=np.float32),
            np.empty(nq, dtype=np.uint64), np.empty(nq, dtype=np.float64))


def search_exact(X: np.ndarray, ids: np.ndarray, Q: np.ndarray, k: int, threads: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Exact k nearest neighbors of each query among the rows `ids` of X, as (ids, squared distances)."""
    ids = np.ascontiguousarray(ids, dtype=np.int32)
    oi, od, nd, qs = _results(len(Q), k)
    lib().espalier_run_exact_subset(
        X.ctypes.data_as(c_f), int(X.shape[1]), ids.ctypes.data_as(c_i32), len(ids), Q.ctypes.data_as(c_f), len(Q), k, threads,
        oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f), nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d))
    return oi, od


def search_routed(segs: List[dict], table: dict, X: np.ndarray, version: str, Q: np.ndarray, k: int, ef: int,
                  threads: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Route `version` to its segment and search that graph once per query.

    Returns ids, squared distances and the number of distance computations. Missing results have id -1.
    """
    oi, od, nd, qs = _results(len(Q), k)
    graphs = (ctypes.c_void_p * len(segs))(*[s["gp"] for s in segs])
    vis = (ctypes.c_void_p * len(segs))(*[s["meta"]["vis_ptr"] for s in segs])
    lib().espalier_routing_search_vid(
        graphs, vis, table["rt_ptr"], X.ctypes.data_as(c_f), table["ver_to_vid"][version], Q.ctypes.data_as(c_f), len(Q),
        int(ef), int(k), int(threads), oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f), nd.ctypes.data_as(c_u64),
        qs.ctypes.data_as(c_d))
    return oi, od, nd


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    """Mean recall of `found` against `truth`. Entries of -1 are padding on both sides."""
    hits = total = 0
    for a, b in zip(found, truth):
        want = {int(x) for x in b if x >= 0}
        hits += len(want & {int(x) for x in a if x >= 0})
        total += len(want)
    return hits / max(1, total)


# ---------------------------------------------------------------- memory accounting, in allocated bytes
def scale_bytes(factor: float, n_bytes: int) -> int:
    """floor(factor * n_bytes) in decimal arithmetic."""
    return int((Decimal(f"{factor:.6f}") * Decimal(int(n_bytes))).to_integral_value(rounding=ROUND_FLOOR))


def account_memory(n_vectors: int, dim: int, elem_bytes: int, graphs: List[Optional[int]], vis_bytes: List[int],
                   routing_bytes: int = 0, extra_state_bytes: int = 0) -> dict:
    """Bytes of the vectors, graphs, visibility structures and routing table, and their total."""
    n = len(graphs)
    assert len(vis_bytes) == n
    handles = (ctypes.c_void_p * max(1, n))(*[gp or 0 for gp in graphs])
    vis = np.asarray(vis_bytes if n else [0], dtype=np.int64)
    out = np.zeros(8, dtype=np.int64)
    lib().espalier_account_memory(int(n_vectors), int(dim), int(elem_bytes), handles if n else None, n,
                                  vis.ctypes.data_as(c_i64) if n else None, int(routing_bytes), int(extra_state_bytes),
                                  out.ctypes.data_as(c_i64))
    names = ("vectors_bytes", "level0_bytes", "upper_bytes", "node_meta_bytes", "fixed_bytes", "visibility_bytes",
             "routing_bytes", "total_bytes")
    parts = dict(zip(names, map(int, out)))
    parts["graph_bytes"] = int(out[1:5].sum())
    return parts


def graph_memory(gp: int) -> int:
    """Allocated bytes of one graph."""
    out = np.zeros(4, dtype=np.int64)
    lib().espalier_graph_memory(gp, out.ctypes.data_as(c_i64))
    return int(out.sum())


# ---------------------------------------------------------------- routing table
def build_routing_table(versions: List[str], ver_to_seg: Dict[str, int], metas: List[dict]) -> dict:
    """Flat native table that maps each version to its segment and its slot there."""
    L = lib()
    n = len(versions)
    segs = np.asarray([ver_to_seg[v] for v in versions], dtype=np.int32)
    slots = np.asarray([metas[s]["slot_map"][v] for v, s in zip(versions, segs)], dtype=np.int32)
    ptr = int(L.espalier_routing_create(n, segs.ctypes.data_as(c_i32), slots.ctypes.data_as(c_i32)))
    return dict(rt_ptr=ptr, ver_to_vid={v: i for i, v in enumerate(versions)}, routing_bytes=int(L.espalier_routing_bytes(ptr)))


def free_routing_table(table: Optional[dict]):
    if table and table.get("rt_ptr"):
        lib().espalier_routing_free(table["rt_ptr"])
        table["rt_ptr"] = 0


# ---------------------------------------------------------------- layout programs
def union_matrix(sets: List[np.ndarray]) -> np.ndarray:
    """U[l, r] is the size of the union of sets l..r, for all ranges."""
    n = len(sets)
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in sets])]).astype(np.int64)
    flat = np.concatenate(sets).astype(np.int32, copy=False) if offsets[-1] else np.zeros(1, dtype=np.int32)
    U, smallest = np.zeros((n, n), dtype=np.int64), np.zeros((n, n), dtype=np.int64)
    ms = ctypes.c_double()
    lib().espalier_compute_union_matrix(n, offsets.ctypes.data_as(c_i64), flat.ctypes.data_as(c_i32), int(flat.max()),
                                        U.ctypes.data_as(c_i64), smallest.ctypes.data_as(c_i64), ctypes.byref(ms))
    return U


def solve_minmax(U: np.ndarray, smallest: np.ndarray, max_nodes: int, iters: int = 18) -> dict:
    """Ranges that maximize the smallest share of any version with at most `max_nodes` graph nodes in total.

    smallest[l, r] is the size of the smallest version in the range l..r.
    """
    n = len(U)
    U, smallest = np.ascontiguousarray(U, dtype=np.int64), np.ascontiguousarray(smallest, dtype=np.int64)
    lo, hi = np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32)
    count, share, nodes, ms = ctypes.c_int32(), ctypes.c_double(), ctypes.c_int64(), ctypes.c_double()
    lib().espalier_solve_minmax(n, U.ctypes.data_as(c_i64), smallest.ctypes.data_as(c_i64), int(max_nodes), int(iters),
                                lo.ctypes.data_as(c_i32), hi.ctypes.data_as(c_i32), ctypes.byref(count),
                                ctypes.byref(share), ctypes.byref(nodes), ctypes.byref(ms))
    return dict(ranges=[(int(a), int(b)) for a, b in zip(lo[:count.value], hi)], nodes=int(nodes.value),
                share=float(share.value))


def solve_weighted(U: np.ndarray, terms: np.ndarray, max_nodes: int, alpha: float = 0.85, iters: int = 28) -> dict:
    """Ranges that minimize the expected search cost with at most `max_nodes` graph nodes in total.

    terms[i] is the sum of weight / size ** alpha over the versions of group i.
    """
    n = len(U)
    U, terms = np.ascontiguousarray(U, dtype=np.int64), np.ascontiguousarray(terms, dtype=np.float64)
    lo, hi = np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32)
    count, cost, nodes = ctypes.c_int32(), ctypes.c_double(), ctypes.c_int64()
    lam, ms = ctypes.c_double(), ctypes.c_double()
    lib().espalier_solve_weighted_dp_grp(n, U.ctypes.data_as(c_i64), terms.ctypes.data_as(c_d), int(max_nodes), float(alpha),
                                         int(iters), lo.ctypes.data_as(c_i32), hi.ctypes.data_as(c_i32), ctypes.byref(count),
                                         ctypes.byref(cost), ctypes.byref(nodes), ctypes.byref(lam), ctypes.byref(ms))
    return dict(ranges=[(int(a), int(b)) for a, b in zip(lo[:count.value], hi)], nodes=int(nodes.value),
                cost=float(cost.value))


# ---------------------------------------------------------------- visibility structures
def free_meta(meta: Optional[dict]):
    if meta and meta.get("vis_ptr"):
        lib().espalier_vis_free(meta["vis_ptr"])
        meta["vis_ptr"] = 0


def visible_nodes(meta: dict, version: str, n: int) -> np.ndarray:
    """Boolean mask of the graph nodes that `version` holds."""
    mask = np.zeros(n, dtype=np.uint8)
    if lib().espalier_vis_fill_u8_filter(meta["vis_ptr"], meta["slot_map"][version], mask.ctypes.data_as(c_u8), n):
        raise RuntimeError("Invalid visibility slot")
    return mask.view(np.bool_)


def build_visibility(spine: List[str], branches: Dict[str, List[str]], vers: Dict[str, np.ndarray], node_ids: np.ndarray,
                     force_mode: Optional[str] = None) -> dict:
    """Visibility structure of a segment whose graph has the vector ids `node_ids`, in node order.

    A segment with one version that covers the graph needs no filter. Up to 64 versions use one bitmap per version. Beyond that,
    the structure stores 4 bytes per node, the interval of spine versions that hold it (nodes with several intervals go to an
    overflow table), and per branch version the nodes that differ from its spine version. The smaller of the two encodings wins.
    slot_map gives the slot of each version. Branch slots of the interval encoding are negative.
    """
    L = lib()
    n = len(node_ids)
    L_sp = len(spine)
    all_vers = [v for sv in spine for v in branches.get(sv, [])]
    all_vers = list(spine) + all_vers
    n_vers = len(all_vers)
    if n == 0 or n_vers == 0:
        raise ValueError("A segment needs at least one version and one vector")
    max_id = int(node_ids.max())
    if max_id <= 10_000_000:
        lut = np.full(max_id + 1, -1, dtype=np.int32)
        lut[node_ids] = np.arange(n, dtype=np.int32)

        def _locate(ids):
            lids = lut[ids[ids <= max_id]]
            return lids[lids >= 0]
    else:
        order_ = np.argsort(node_ids).astype(np.int32)
        sorted_ids = node_ids[order_]

        def _locate(ids):
            pos = np.minimum(np.searchsorted(sorted_ids, ids), n - 1)
            return order_[pos[sorted_ids[pos] == ids]]
    lid_cache: Dict[str, np.ndarray] = {}

    def _nodes_of(v: str) -> np.ndarray:
        got = lid_cache.get(v)
        if got is not None:
            return got
        lids = _locate(np.asarray(vers[v], dtype=np.int32))
        lid_cache[v] = lids
        return lids

    if n_vers == 1 and force_mode is None:
        v0 = all_vers[0]
        lids0 = _nodes_of(v0)
        if len(lids0) == n or len(np.unique(lids0)) == n:
            vp = int(L.espalier_vis_create_unfiltered(n))
            return dict(mode="unfiltered", vis_ptr=vp, slot_map={v0: 0}, total_meta_bytes=int(L.espalier_vis_bytes(vp)))

    mode = force_mode or ("dense" if n_vers <= 64 else "twotier16")
    words = (n + 63) // 64
    dense_bytes = int(L.espalier_vis_sizeof()) + n_vers * words * 8 + n_vers

    def _build_dense():
        smap: Dict[str, int] = {}
        nonempty = np.zeros(n_vers, dtype=np.uint8)
        rows = np.zeros((n_vers, words * 64), dtype=np.bool_)
        for slot_i, v in enumerate(all_vers):
            smap[v] = slot_i
            lids = _nodes_of(v)
            if len(lids):
                rows[slot_i, lids] = True
                nonempty[slot_i] = 1
        # Node u is bit u % 64 of word u // 64.
        bits = np.ascontiguousarray(np.packbits(rows, axis=1, bitorder="little")).view(np.uint64)
        vp = int(L.espalier_vis_create_dense(
            n, n_vers, words,
            bits.ctypes.data_as(c_u64), nonempty.ctypes.data_as(c_u8),
        ))
        return dict(mode="dense", vis_ptr=vp, slot_map=smap, total_meta_bytes=int(L.espalier_vis_bytes(vp)))

    if mode == "dense":
        return _build_dense()

    assert L_sp < 65534, "A segment holds at most 65533 spine versions"
    # Maximal runs [s, e) of consecutive spine indices containing each node, recorded when they close.
    open_start = np.full(n, -1, dtype=np.int32)
    active_mask = np.zeros(n, dtype=np.bool_)
    cur_mask = np.zeros(n, dtype=np.bool_)
    rec_u: List[np.ndarray] = []
    rec_s: List[np.ndarray] = []
    rec_e: List[np.ndarray] = []
    slot_map: Dict[str, int] = {}
    nonempty_list: List[int] = []
    for idx, sv in enumerate(spine):
        slot_map[sv] = idx
        lids = _nodes_of(sv)
        nonempty_list.append(1 if len(lids) > 0 else 0)
        if idx == 0:
            active_mask[lids] = True
            open_start[lids] = 0
        else:
            cur_mask.fill(False)
            cur_mask[lids] = True
            closed = np.flatnonzero(active_mask & ~cur_mask)
            opened = np.flatnonzero(~active_mask & cur_mask)
            if len(closed):
                rec_u.append(closed)
                rec_s.append(open_start[closed].copy())
                rec_e.append(np.full(len(closed), idx, dtype=np.int32))
                open_start[closed] = -1
            if len(opened):
                open_start[opened] = idx
            active_mask[:] = cur_mask
    still_open = np.flatnonzero(open_start >= 0)
    if len(still_open):
        rec_u.append(still_open)
        rec_s.append(open_start[still_open].copy())
        rec_e.append(np.full(len(still_open), L_sp, dtype=np.int32))
    if rec_u:
        iv_u = np.concatenate(rec_u).astype(np.int64)
        iv_s = np.concatenate(rec_s).astype(np.int64)
        iv_e = np.concatenate(rec_e).astype(np.int64)
        order = np.lexsort((iv_s, iv_u))  # by node, then by start
        iv_u, iv_s, iv_e = iv_u[order], iv_s[order], iv_e[order]
    else:
        iv_u = iv_s = iv_e = np.empty(0, dtype=np.int64)
    cnt = np.bincount(iv_u, minlength=n) if len(iv_u) else np.zeros(n, dtype=np.int64)

    b16 = np.full(n, 0xFFFE, dtype=np.uint16)
    d16 = np.zeros(n, dtype=np.uint16)
    single_sel = (cnt[iv_u] == 1) if len(iv_u) else np.zeros(0, dtype=np.bool_)
    b16[iv_u[single_sel]] = iv_s[single_sel].astype(np.uint16)
    d16[iv_u[single_sel]] = iv_e[single_sel].astype(np.uint16)
    multi_nodes = np.flatnonzero(cnt > 1)
    n_multi = len(multi_nodes)
    ov_ext = np.zeros(1, dtype=np.int32)
    if n_multi:
        ov_idx = np.arange(n_multi, dtype=np.int64)
        b16[multi_nodes] = 0xFFFF
        low = ov_idx < 0xFFFF
        d16[multi_nodes[low]] = ov_idx[low].astype(np.uint16)
        if not bool(low.all()):
            ov_ext = np.zeros(n, dtype=np.int32)
            d16[multi_nodes[~low]] = 0xFFFF
            ov_ext[multi_nodes[~low]] = ov_idx[~low].astype(np.int32)
        multi_sel = ~single_sel
        ov_b_vals = iv_s[multi_sel]
        ov_d_vals = iv_e[multi_sel]
        ov_off_a = np.concatenate([[0], np.cumsum(cnt[multi_nodes])]).astype(np.int32)
    else:
        ov_b_vals = ov_d_vals = np.empty(0, dtype=np.int64)
        ov_off_a = np.zeros(1, dtype=np.int32)
    n_ov = int(len(ov_b_vals))
    ov_b_a = ov_b_vals.astype(np.uint16) if n_ov else np.zeros(1, dtype=np.uint16)
    ov_d_a = ov_d_vals.astype(np.uint16) if n_ov else np.zeros(1, dtype=np.uint16)

    br_base: List[int] = []
    add_parts: List[np.ndarray] = []
    rem_parts: List[np.ndarray] = []
    br_add_off = [0]
    br_rem_off = [0]
    base_mask = np.zeros(n, dtype=np.bool_)
    bmask = np.zeros(n, dtype=np.bool_)
    br_idx = 0
    for idx, sv in enumerate(spine):
        bvs = branches.get(sv, [])
        if not bvs:
            continue
        base_mask.fill(False)
        base_mask[_nodes_of(sv)] = True
        for bv in bvs:
            blids = _nodes_of(bv)
            bmask.fill(False)
            bmask[blids] = True
            adds = np.flatnonzero(bmask & ~base_mask).astype(np.int32)
            rems = np.flatnonzero(base_mask & ~bmask).astype(np.int32)
            slot_map[bv] = -(br_idx + 1)
            br_idx += 1
            br_base.append(idx)
            add_parts.append(adds)
            br_add_off.append(br_add_off[-1] + len(adds))
            rem_parts.append(rems)
            br_rem_off.append(br_rem_off[-1] + len(rems))
            nonempty_list.append(1 if len(blids) > 0 else 0)

    n_br = len(br_base)
    n_add = br_add_off[-1]
    n_rem = br_rem_off[-1]
    br_base_a = np.asarray(br_base if br_base else [0], dtype=np.uint16)
    br_add_off_a = np.asarray(br_add_off, dtype=np.int32)
    br_add_flat_a = np.concatenate(add_parts).astype(np.int32) if n_add else np.zeros(1, dtype=np.int32)
    br_rem_off_a = np.asarray(br_rem_off, dtype=np.int32)
    br_rem_flat_a = np.concatenate(rem_parts).astype(np.int32) if n_rem else np.zeros(1, dtype=np.int32)
    nonempty_a = np.asarray(nonempty_list, dtype=np.uint8)

    vp = int(L.espalier_vis_create_twotier16(
        n, L_sp, n_vers,
        b16.ctypes.data_as(c_u16), d16.ctypes.data_as(c_u16),
        ov_off_a.ctypes.data_as(c_i32), len(ov_off_a),
        ov_b_a.ctypes.data_as(c_u16) if n_ov else None,
        ov_d_a.ctypes.data_as(c_u16) if n_ov else None, n_ov,
        ov_ext.ctypes.data_as(c_i32), len(ov_ext),
        br_base_a.ctypes.data_as(c_u16) if n_br else None, n_br,
        br_add_off_a.ctypes.data_as(c_i32) if n_br else None,
        br_add_flat_a.ctypes.data_as(c_i32) if n_add else None, n_add,
        br_rem_off_a.ctypes.data_as(c_i32) if n_br else None,
        br_rem_flat_a.ctypes.data_as(c_i32) if n_rem else None, n_rem,
        nonempty_a.ctypes.data_as(c_u8),
    ))
    alloc_b = int(L.espalier_vis_bytes(vp))
    if force_mode is None and alloc_b > dense_bytes:
        L.espalier_vis_free(vp)
        return _build_dense()
    return dict(mode="twotier16", vis_ptr=vp, slot_map=slot_map, total_meta_bytes=alloc_b)
