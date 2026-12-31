#!/usr/bin/env python3
"""Python interface of the Espalier core.

Wraps espalier_core.so:
  - Single authoritative A_full accounting using C++ allocated capacities (espalier_account_afull_ext)
  - Packed, enumerable C++ SegmentVis (zero retained Python bitmap dicts/tuples; exact C++ allocated bytes)
  - Native incremental HNSW insertion onto Graph* (espalier_graph_insert_points; zero duplicate vector copy)
  - Native C++ multi-segment / multi-epoch batch search (espalier_run_multi_seg_batch; skips empty epochs)
  - Binary Graph save/load (espalier_graph_save, espalier_graph_load) for paired U_k timing
  - Branch-inclusive union/min matrices + T1 Min-Max & WDP solvers
  - Other partitioning algorithms: SIEVE GreedyRatio (PVLDB'25) & OrpheusDB LyreSplit (PVLDB'17 §4.2)
  - Real C++ ServingSeg lifecycle ops (branch_create, commit, merge, delete_branch, async delete_history)
  - 32-thread mixed-version query-stream dispatcher (pre-warmed scratch outside timer, real thread count)
  - Ascending-grid shadow ef calibration + isolated edge-drop GC + corpus-only SQ8 quantization
"""
from __future__ import annotations
import ctypes
import sys
import math
import os
from typing import Dict, List, Optional, Tuple
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))

c_f = ctypes.POINTER(ctypes.c_float)
c_i8 = ctypes.POINTER(ctypes.c_int8)
c_i32 = ctypes.POINTER(ctypes.c_int32)
c_i64 = ctypes.POINTER(ctypes.c_int64)
c_u8 = ctypes.POINTER(ctypes.c_uint8)
c_u16 = ctypes.POINTER(ctypes.c_uint16)
c_u64 = ctypes.POINTER(ctypes.c_uint64)
c_d = ctypes.POINTER(ctypes.c_double)
c_vp = ctypes.POINTER(ctypes.c_void_p)
c_u64p = ctypes.POINTER(c_u64)

_LIB = None

SQ8_QUANTIZER_STATE_BYTES = 16  # float64 vmin + float64 scale persisted with SQ8 index


# The optional native maintenance variant has its own binary and provenance.
RECLAIM_DIR = os.environ.get("ESPALIER_RECLAIM_DIR")
CORE_PATH = (os.path.join(RECLAIM_DIR, "espalier_reclaim_core.so") if RECLAIM_DIR
             else os.path.join(DIR, "espalier_core.so"))


def lib():
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(CORE_PATH)
        if RECLAIM_DIR:
            L.espalier_live_nodes.argtypes = [ctypes.c_void_p, c_u8, ctypes.c_int]
            L.espalier_live_nodes.restype = ctypes.c_int
            L.espalier_reclaim_nodes.argtypes = [ctypes.c_void_p, c_i32, ctypes.c_int, ctypes.c_int]
            L.espalier_reclaim_nodes.restype = ctypes.c_int
            L.espalier_check_remap.argtypes = [ctypes.c_void_p]
            L.espalier_check_remap.restype = ctypes.c_int
        # Build / convert / graph lifecycle
        L.l3_hnsw_build.argtypes = [c_f, c_i32, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, c_d]
        L.l3_hnsw_build.restype = ctypes.c_void_p
        L.l3_hnsw_last_dist_comps.argtypes = [ctypes.c_void_p]
        L.l3_hnsw_last_dist_comps.restype = ctypes.c_uint64
        L.l3_hnsw_count.argtypes = [ctypes.c_void_p]
        L.l3_hnsw_count.restype = ctypes.c_int
        L.l3_hnsw_capacity.argtypes = [ctypes.c_void_p]
        L.l3_hnsw_capacity.restype = ctypes.c_int
        L.l3_hnsw_resize.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.l3_hnsw_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.l3_hnsw_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, c_d]
        L.l3_hnsw_load.restype = ctypes.c_void_p
        L.l3_hnsw_free.argtypes = [ctypes.c_void_p]
        L.l3_hnsw_fork_apply.argtypes = [ctypes.c_void_p, c_f, ctypes.c_int, c_i32, ctypes.c_int,
                                         c_i32, ctypes.c_int, ctypes.c_int, c_d, c_d]
        L.l3_convert.argtypes = [ctypes.c_void_p]
        L.l3_convert.restype = ctypes.c_void_p
        L.espalier_graph_insert_points.argtypes = [
            ctypes.c_void_p, c_f, c_i32, ctypes.c_int, c_i32, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_d, c_u64,
        ]
        L.l3_graph_free.argtypes = [ctypes.c_void_p]
        L.l3_graph_bytes.argtypes = [ctypes.c_void_p]
        L.l3_graph_bytes.restype = ctypes.c_longlong
        L.l3_graph_n.argtypes = [ctypes.c_void_p]
        L.l3_graph_n.restype = ctypes.c_int
        L.l3_graph_sizeof.argtypes = []
        L.l3_graph_sizeof.restype = ctypes.c_int
        L.l3_graph_enterpoint.argtypes = [ctypes.c_void_p]
        L.l3_graph_enterpoint.restype = ctypes.c_int32
        L.l3_graph_info.argtypes = [ctypes.c_void_p, c_i32, c_u8]
        L.l3b_graph_copy.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong)]
        L.l3b_graph_copy.restype = ctypes.c_void_p

        # Authoritative A_full accounting + Graph save/load
        L.espalier_graph_struct_counts.argtypes = [ctypes.c_void_p, c_i64]
        L.espalier_graph_afull_parts.argtypes = [ctypes.c_void_p, c_i64]
        L.espalier_account_afull.argtypes = [
            ctypes.c_int64, ctypes.c_int, ctypes.c_int,
            c_vp, ctypes.c_int, c_i64, c_i64,
        ]
        L.espalier_account_afull_ext.argtypes = [
            ctypes.c_int64, ctypes.c_int, ctypes.c_int,
            c_vp, ctypes.c_int, c_i64, ctypes.c_int64, ctypes.c_int64, c_i64,
        ]
        L.espalier_graph_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.espalier_graph_save.restype = ctypes.c_int
        L.espalier_graph_load.argtypes = [ctypes.c_char_p]
        L.espalier_graph_load.restype = ctypes.c_void_p

        # Packed C++ SegmentVis API
        L.espalier_vis_create_empty.argtypes = []
        L.espalier_vis_create_empty.restype = ctypes.c_void_p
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
        L.espalier_vis_sha256.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.espalier_vis_fill_u8_filter.argtypes = [ctypes.c_void_p, ctypes.c_int32, c_u8, ctypes.c_int]
        L.espalier_vis_fill_u8_filter.restype = ctypes.c_int

        # Materialized flat C++ RoutingTable API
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
        L.espalier_routing_search_sq8_vid.argtypes = [
            c_vp, c_vp, ctypes.c_void_p, c_u8, ctypes.c_int32,
            c_u8, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_i32, c_f, c_u64, c_d,
        ]
        L.espalier_vis_search_slot.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, c_f, ctypes.c_int32,
            c_f, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_i32, c_f, c_u64, c_d,
        ]
        L.espalier_vis_search_sq8_slot.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, c_u8, ctypes.c_int32,
            c_u8, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_i32, c_f, c_u64, c_d,
        ]
        L.espalier_run_multi_seg_batch.argtypes = [
            c_vp, c_vp, c_i32, ctypes.c_int, c_f, ctypes.c_int, c_f, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i32, c_f, c_u64, c_d,
        ]

        # Search & GC
        L.l3_run.argtypes = [ctypes.c_int, ctypes.c_void_p, c_f, c_u64, c_f, ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.c_int, c_i32, c_f, c_u64, c_d, c_i32, c_i32, c_i32, ctypes.c_int]
        L.l3b_gc.argtypes = [ctypes.c_void_p, c_f, c_u8, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_longlong)]
        L.l3hs_native_search.argtypes = [ctypes.c_void_p, c_f, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                         ctypes.c_int, c_i32, c_f, c_d]

        # Solvers (T1 + faithful R2 ablations)
        L.espalier_compute_union_matrix.argtypes = [ctypes.c_int, c_i64, c_i32, ctypes.c_int32, c_i64, c_i64, c_d]
        L.espalier_solve_minmax.argtypes = [ctypes.c_int, c_i64, c_i64, ctypes.c_int64, ctypes.c_int,
                                        c_i32, c_i32, c_i32, c_d, c_i64, c_d]
        L.espalier_solve_weighted_dp.argtypes = [ctypes.c_int, c_i64, c_i64, c_d, ctypes.c_int64, ctypes.c_double,
                                             ctypes.c_int, c_i32, c_i32, c_i32, c_d, c_i64, c_d, c_d]
        L.espalier_solve_weighted_dp_grp.argtypes = [
            ctypes.c_int, c_i64, c_d, ctypes.c_int64, ctypes.c_double, ctypes.c_int,
            c_i32, c_i32, c_i32, c_d, c_i64, c_d, c_d,
        ]
        L.espalier_solve_sieve_greedy_v2.argtypes = [
            ctypes.c_int, c_i64, c_i64,
            ctypes.c_int, c_i32, c_i64, c_d,
            ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            c_i32, c_i32, c_i32, c_u8, c_d, c_i64, c_i64, c_d,
        ]
        L.espalier_solve_lyresplit_v2.argtypes = [
            ctypes.c_int, c_i64, c_i64, c_i64, c_i64, ctypes.c_int64,
            c_i32, c_i32, c_i32, c_d, c_d, c_i64, c_d,
        ]
        L.espalier_solve_lyresplit_candidates.argtypes = [
            ctypes.c_int, c_i64, c_i64, c_i64, c_i64, ctypes.c_int64, ctypes.c_int,
            c_i32, c_i32, c_i32, c_d, c_d, c_i64, c_i32, c_d,
        ]

        # Real C++ ServingSeg Lifecycle Ops (R4)
        L.espalier_serving_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, c_i32, ctypes.c_int]
        L.espalier_serving_create.restype = ctypes.c_void_p
        L.espalier_serving_free.argtypes = [ctypes.c_void_p]
        L.espalier_serving_graph.argtypes = [ctypes.c_void_p]
        L.espalier_serving_graph.restype = ctypes.c_void_p
        L.espalier_serving_vis.argtypes = [ctypes.c_void_p]
        L.espalier_serving_vis.restype = ctypes.c_void_p
        L.espalier_serving_meta_bytes.argtypes = [ctypes.c_void_p]
        L.espalier_serving_meta_bytes.restype = ctypes.c_int64
        L.espalier_serving_is_ver_alive.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        L.espalier_serving_is_ver_alive.restype = ctypes.c_int
        L.espalier_serving_get_ver_slot.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        L.espalier_serving_get_ver_slot.restype = ctypes.c_int32
        L.espalier_serving_get_ver_ef.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        L.espalier_serving_get_ver_ef.restype = ctypes.c_int32
        L.espalier_serving_set_ver_ef.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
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
        L.espalier_serving_branch_set_delta.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, c_i32, ctypes.c_int, c_i32, ctypes.c_int,
        ]
        L.espalier_serving_op_commit.argtypes = [
            ctypes.c_void_p, c_f, ctypes.c_int32, ctypes.c_int32, c_i32, ctypes.c_int, c_i32, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_d, c_u64,
        ]
        L.espalier_serving_op_merge.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_f,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_d, c_u64,
        ]
        L.espalier_serving_op_delete_branch.argtypes = [ctypes.c_void_p, ctypes.c_int32, c_d]
        L.espalier_serving_op_delete_history_async.argtypes = [
            ctypes.c_void_p, c_i32, ctypes.c_int, c_f,
            c_f, ctypes.c_int, ctypes.c_int32, ctypes.c_int,
            c_i32, ctypes.c_int, c_f, c_i32, c_i32, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_d, c_d, c_d, c_i32, c_i32, c_i32, c_d, c_d,
        ]
        L.espalier_serving_op_delete_history_async_ex.argtypes = [
            ctypes.c_void_p, c_i32, ctypes.c_int, c_f,
            c_f, ctypes.c_int, ctypes.c_int32, ctypes.c_int,
            c_i32, ctypes.c_int, c_f, c_i32, c_i32, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_d, c_d, c_d, c_i32, c_i32, c_i32, c_d, c_d,
            c_i64,
        ]
        L.espalier_serving_op_delete_history_async_ex.restype = ctypes.c_int
        if hasattr(L, "espalier_serving_op_delete_history_async_policy"):
            L.espalier_serving_op_delete_history_async_policy.argtypes = (
                L.espalier_serving_op_delete_history_async_ex.argtypes + [ctypes.c_int])
            L.espalier_serving_op_delete_history_async_policy.restype = ctypes.c_int
            L.espalier_gc_share_floor.argtypes = [ctypes.c_int] * 3
            L.espalier_gc_share_floor.restype = ctypes.c_int
        if hasattr(L, "espalier_iso_fine_step"):
            L.espalier_iso_fine_step.argtypes = [ctypes.c_int]
            L.espalier_iso_fine_step.restype = ctypes.c_int
        if hasattr(L, "espalier_gc_last_build_distances"):
            L.espalier_gc_last_build_distances.argtypes = []
            L.espalier_gc_last_build_distances.restype = ctypes.c_uint64
        L.espalier_branch_reg_bytes.argtypes = [ctypes.c_void_p]
        L.espalier_branch_reg_bytes.restype = ctypes.c_int64

        L.espalier_branch_reg_create.argtypes = []
        L.espalier_branch_reg_create.restype = ctypes.c_void_p
        L.espalier_branch_reg_free.argtypes = [ctypes.c_void_p]
        L.espalier_branch_reg_size.argtypes = [ctypes.c_void_p]
        L.espalier_branch_reg_size.restype = ctypes.c_int
        L.espalier_op_branch_create.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_d]
        L.espalier_op_delete_branch.argtypes = [ctypes.c_void_p, ctypes.c_int32, c_u64, ctypes.c_int, c_d]
        L.espalier_op_delete_history.argtypes = [c_u64p, ctypes.c_int, ctypes.c_int, c_d]

        # 32-thread mixed-version query streams (R5 v2)
        L.espalier_run_mixed_stream_v2.argtypes = [
            c_vp, c_vp, ctypes.c_int, c_f, ctypes.c_int, c_f, ctypes.c_int,
            c_i32, c_i32, c_i32, c_i32,
            ctypes.c_int, ctypes.c_int, c_i32, c_f, c_u64, c_d, c_i32,
        ]
        L.espalier_run_mixed_stream_a6_v2.argtypes = [
            c_vp, c_vp, ctypes.c_int, c_f, ctypes.c_int, c_f, ctypes.c_int,
            c_i32, c_i32, c_i32, c_i32,
            ctypes.c_int, ctypes.c_int, c_i32, c_f, c_u64, c_d, c_i32,
        ]

        # Two-tier, exact subset, shadow ef calibration, SQ8, edge-drop
        L.espalier_run_twotier16.argtypes = [
            ctypes.c_void_p, c_f, ctypes.c_uint16, c_u16, c_u16, c_i32, c_u16, c_u16, c_i32,
            c_i32, ctypes.c_int, c_i32, ctypes.c_int, c_f, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, c_i32, c_f, c_u64, c_d,
        ]
        L.espalier_run_twotier16_perq_switch.argtypes = L.espalier_run_twotier16.argtypes
        L.espalier_run_exact_subset.argtypes = [c_f, ctypes.c_int, c_i32, ctypes.c_int, c_f, ctypes.c_int,
                                            ctypes.c_int, ctypes.c_int, c_i32, c_f, c_u64, c_d]
        L.espalier_calibrate_shadow_ef_ascending.argtypes = [
            ctypes.c_void_p, c_f, c_u64, c_f, c_i32, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_int, c_i32, c_d, c_d,
        ]
        L.espalier_calibrate_shadow_ef.argtypes = [
            ctypes.c_void_p, c_f, c_u64, c_f, c_i32, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            c_i32, c_d, c_d,
        ]
        L.espalier_run_sq8_dense.argtypes = [
            ctypes.c_void_p, c_u8, c_u64, c_u8, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_i32, c_f, c_u64, c_d,
        ]
        L.espalier_run_sq8_exact.argtypes = [
            c_u8, ctypes.c_int, c_i32, ctypes.c_int, c_u8, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_i32, c_f, c_u64, c_d,
        ]
        L.espalier_edge_drop_gc.argtypes = [ctypes.c_void_p, c_f, c_u8, ctypes.c_int, c_d]
        L.espalier_tombstone_bitmaps.argtypes = [c_u64p, ctypes.c_int, ctypes.c_int, c_d]
        _LIB = L
    return _LIB




# ----------------------------------------------------------------------------
# Single Authoritative A_full Accounting Wrapper (Allocated Capacities + C++ Vis + Routing)
# ----------------------------------------------------------------------------
def routing_table_bytes(n_total_versions: int, multi_version: bool = True) -> int:
    """Exact flat C++ RoutingTable allocated bytes: sizeof(RoutingTable) + ver_to_seg[V]*4 + ver_to_slot[V]*4."""
    if not multi_version or n_total_versions <= 1:
        return 0
    return int(lib().espalier_routing_sizeof()) + int(n_total_versions) * 8


def build_routing_table_cpp(all_versions: List[str], ver_to_seg: Dict[str, int],
                            seg_metas: List[dict]) -> dict:
    """Materialize a real flat C++ RoutingTable* actually used for serving and drop slot_map dicts."""
    L = lib()
    n_v = len(all_versions)
    segs = np.full(n_v, -1, dtype=np.int32)
    slots = np.full(n_v, -1, dtype=np.int32)
    ver_to_vid: Dict[str, int] = {}
    for vid, v in enumerate(all_versions):
        ver_to_vid[v] = vid
        if v in ver_to_seg:
            s = int(ver_to_seg[v])
            segs[vid] = s
            m = seg_metas[s]
            slots[vid] = int(m["slot_map"][v]) if m["mode"] not in ("empty", "unfiltered") else 0
    rtp = int(L.espalier_routing_create(n_v, segs.ctypes.data_as(c_i32), slots.ctypes.data_as(c_i32)))
    alloc_b = int(L.espalier_routing_bytes(ctypes.c_void_p(rtp)))
    return {
        "rt_ptr": rtp,
        "ver_to_vid": ver_to_vid,
        "n_versions": n_v,
        "routing_bytes": alloc_b,
    }


def free_routing_table(rt: Optional[dict]):
    if rt and rt.get("rt_ptr"):
        lib().espalier_routing_free(ctypes.c_void_p(rt["rt_ptr"]))
        rt["rt_ptr"] = 0


def account_afull_cpp(n_union_vecs: int, dim: int, elem_bytes: int,
                      graph_ptrs: List[Optional[int]],
                      vis_meta_bytes: List[int],
                      routing_bytes: int = 0,
                      extra_state_bytes: int = 0) -> dict:
    """Call C++ espalier_account_afull_ext and return full per-component allocated-byte breakdown."""
    L = lib()
    n_g = len(graph_ptrs)
    assert len(vis_meta_bytes) == n_g
    g_arr = (ctypes.c_void_p * max(1, n_g))()
    for i, gp in enumerate(graph_ptrs):
        g_arr[i] = ctypes.c_void_p(gp if gp is not None else 0)
    v_arr = np.asarray(vis_meta_bytes if n_g > 0 else [0], dtype=np.int64)
    out = np.zeros(8, dtype=np.int64)
    L.espalier_account_afull_ext(
        int(n_union_vecs), int(dim), int(elem_bytes),
        g_arr if n_g > 0 else None, int(n_g),
        v_arr.ctypes.data_as(c_i64) if n_g > 0 else None,
        int(routing_bytes), int(extra_state_bytes),
        out.ctypes.data_as(c_i64),
    )
    return {
        "vectors_bytes": int(out[0]),
        "level0_bytes": int(out[1]),
        "upper_bytes": int(out[2]),
        "node_meta_bytes": int(out[3]),
        "fixed_bytes": int(out[4]),
        "visibility_bytes": int(out[5]),
        "routing_bytes": int(out[6]),
        "graph_bytes": int(out[1] + out[2] + out[3] + out[4]),
        "total_bytes": int(out[7]),
    }


def graph_afull_parts_cpp(gp: int) -> dict:
    L = lib()
    out = np.zeros(4, dtype=np.int64)
    L.espalier_graph_afull_parts(ctypes.c_void_p(gp), out.ctypes.data_as(c_i64))
    return {
        "level0_bytes": int(out[0]),
        "upper_bytes": int(out[1]),
        "node_meta_bytes": int(out[2]),
        "fixed_bytes": int(out[3]),
        "graph_bytes": int(out.sum()),
    }


# ----------------------------------------------------------------------------
# Branch-Inclusive Matrices & C++ T1 / R2 Solvers
# ----------------------------------------------------------------------------
def compute_union_matrix_cpp(spine_sets: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, float]:
    L = lib()
    n = len(spine_sets)
    offsets = np.zeros(n + 1, dtype=np.int64)
    for i, s in enumerate(spine_sets):
        offsets[i + 1] = offsets[i] + len(s)
    flat = np.concatenate(spine_sets).astype(np.int32, copy=False) if offsets[-1] > 0 else np.zeros(1, dtype=np.int32)
    max_id = int(flat.max()) if len(flat) else 0
    U = np.zeros((n, n), dtype=np.int64)
    M = np.zeros((n, n), dtype=np.int64)
    ms = ctypes.c_double()
    L.espalier_compute_union_matrix(
        n, offsets.ctypes.data_as(c_i64), flat.ctypes.data_as(c_i32), max_id,
        U.ctypes.data_as(c_i64), M.ctypes.data_as(c_i64), ctypes.byref(ms),
    )
    return U, M, float(ms.value)


def compute_branch_inclusive_inputs(spine: List[str], branches_of: Dict[str, List[str]],
                                    vers: Dict[str, np.ndarray],
                                    weights_map: Optional[Dict[str, float]] = None) -> dict:
    """Compute branch-inclusive candidate span union matrix U[l, r], min-version-size matrix M[l, r],
    per-group version counts & edge sums, adjacent parent-child overlaps, and individual version arrays
    so ALL solvers optimize over the exact same branch-inclusive DAG population that gets built!"""
    n = len(spine)
    grp_union_sets: List[np.ndarray] = []
    grp_min_size = np.zeros(n, dtype=np.int64)
    grp_nvers = np.zeros(n, dtype=np.int64)
    grp_edges = np.zeros(n, dtype=np.int64)

    ver_names: List[str] = []
    ver_slot_list: List[int] = []
    ver_size_list: List[int] = []
    ver_weight_list: List[float] = []

    for i, sv in enumerate(spine):
        g_vers = [sv] + list(branches_of.get(sv, []))
        arrs = [vers[v] for v in g_vers]
        if len(arrs) == 1:
            u_i = np.ascontiguousarray(arrs[0], dtype=np.int32)
        else:
            u_i = np.unique(np.concatenate(arrs)).astype(np.int32)
        grp_union_sets.append(u_i)
        szs = [len(vers[v]) for v in g_vers]
        grp_min_size[i] = min(szs) if szs else 0
        grp_nvers[i] = len(g_vers)
        grp_edges[i] = sum(szs)
        for v, sz in zip(g_vers, szs):
            ver_names.append(v)
            ver_slot_list.append(i)
            ver_size_list.append(sz)
            if weights_map is None:
                ver_weight_list.append(1.0)
            else:
                ver_weight_list.append(float(weights_map.get(v, 0.0)))

    U_mat, _, u_ms = compute_union_matrix_cpp(grp_union_sets)
    # Build exact branch-inclusive M_mat[l, r] = min_{l <= i <= r} grp_min_size[i]
    M_mat = np.zeros((n, n), dtype=np.int64)
    for r in range(n):
        cur_min = int(grp_min_size[r])
        M_mat[r, r] = cur_min
        for l in range(r - 1, -1, -1):
            if grp_min_size[l] < cur_min:
                cur_min = int(grp_min_size[l])
            M_mat[l, r] = cur_min

    # Adjacent parent-child overlaps |U_grp[k] \cap U_grp[k+1]| for faithful OrpheusDB LyreSplit
    adj_overlap = np.zeros(max(1, n - 1), dtype=np.int64)
    for k in range(n - 1):
        # Since U_mat[k, k+1] = |U_grp[k] \cup U_grp[k+1]|, exact overlap is |A| + |B| - |A \cup B|!
        adj_overlap[k] = int(U_mat[k, k]) + int(U_mat[k + 1, k + 1]) - int(U_mat[k, k + 1])

    return {
        "U_mat": U_mat,
        "M_mat": M_mat,
        "u_ms": u_ms,
        "grp_union_sets": grp_union_sets,
        "grp_min_size": grp_min_size,
        "grp_nvers": grp_nvers,
        "grp_edges": grp_edges,
        "adj_overlap": adj_overlap,
        "ver_names": ver_names,
        "ver_slot": np.asarray(ver_slot_list, dtype=np.int32),
        "ver_size": np.asarray(ver_size_list, dtype=np.int64),
        "ver_weight": np.asarray(ver_weight_list, dtype=np.float64),
    }


def solve_minmax_cpp(U: np.ndarray, M: np.ndarray, C_max: int, iters: int = 18) -> dict:
    L = lib()
    n = U.shape[0]
    U_c = np.ascontiguousarray(U, dtype=np.int64)
    M_c = np.ascontiguousarray(M, dtype=np.int64)
    seg_l = np.zeros(n, dtype=np.int32)
    seg_r = np.zeros(n, dtype=np.int32)
    n_segs = ctypes.c_int32()
    s_star = ctypes.c_double()
    tot_n = ctypes.c_int64()
    ms = ctypes.c_double()
    L.espalier_solve_minmax(
        n, U_c.ctypes.data_as(c_i64), M_c.ctypes.data_as(c_i64), int(C_max), int(iters),
        seg_l.ctypes.data_as(c_i32), seg_r.ctypes.data_as(c_i32), ctypes.byref(n_segs),
        ctypes.byref(s_star), ctypes.byref(tot_n), ctypes.byref(ms),
    )
    segs = [(int(seg_l[i]), int(seg_r[i])) for i in range(n_segs.value)]
    return {"s_star": round(float(s_star.value), 6), "total_nodes": int(tot_n.value), "segs": segs, "solver_ms": float(ms.value)}


def solve_weighted_dp_cpp(U: np.ndarray, sizes: np.ndarray, weights: np.ndarray, C_max: int,
                          alpha: float = 0.85, iters: int = 24) -> dict:
    L = lib()
    n = U.shape[0]
    U_c = np.ascontiguousarray(U, dtype=np.int64)
    sz_c = np.ascontiguousarray(sizes, dtype=np.int64)
    wt_c = np.ascontiguousarray(weights, dtype=np.float64)
    seg_l = np.zeros(n, dtype=np.int32)
    seg_r = np.zeros(n, dtype=np.int32)
    n_segs = ctypes.c_int32()
    exp_c = ctypes.c_double()
    tot_n = ctypes.c_int64()
    lam = ctypes.c_double()
    ms = ctypes.c_double()
    L.espalier_solve_weighted_dp(
        n, U_c.ctypes.data_as(c_i64), sz_c.ctypes.data_as(c_i64), wt_c.ctypes.data_as(c_d),
        int(C_max), float(alpha), int(iters),
        seg_l.ctypes.data_as(c_i32), seg_r.ctypes.data_as(c_i32), ctypes.byref(n_segs),
        ctypes.byref(exp_c), ctypes.byref(tot_n), ctypes.byref(lam), ctypes.byref(ms),
    )
    segs = [(int(seg_l[i]), int(seg_r[i])) for i in range(n_segs.value)]
    return {
        "lambda": float(lam.value), "expected_cost": float(exp_c.value),
        "total_nodes": int(tot_n.value), "segs": segs, "solver_ms": float(ms.value),
    }


def solve_weighted_dp_grp_cpp(bi: dict, C_max: int, alpha: float = 0.85, iters: int = 28) -> dict:
    """Branch-inclusive Lagrangian 1-D DP over all spine+branch versions in `bi`."""
    L = lib()
    U_c = np.ascontiguousarray(bi["U_mat"], dtype=np.int64)
    n = U_c.shape[0]
    grp_term = np.zeros(n, dtype=np.float64)
    slots = bi["ver_slot"]
    szs = np.maximum(bi["ver_size"].astype(np.float64), 1.0)
    wts = bi["ver_weight"].astype(np.float64)
    terms = wts * np.power(szs, -alpha)
    np.add.at(grp_term, slots, terms)

    seg_l = np.zeros(n, dtype=np.int32)
    seg_r = np.zeros(n, dtype=np.int32)
    n_segs = ctypes.c_int32()
    exp_c = ctypes.c_double()
    tot_n = ctypes.c_int64()
    lam = ctypes.c_double()
    ms = ctypes.c_double()
    L.espalier_solve_weighted_dp_grp(
        n, U_c.ctypes.data_as(c_i64), grp_term.ctypes.data_as(c_d),
        int(C_max), float(alpha), int(iters),
        seg_l.ctypes.data_as(c_i32), seg_r.ctypes.data_as(c_i32), ctypes.byref(n_segs),
        ctypes.byref(exp_c), ctypes.byref(tot_n), ctypes.byref(lam), ctypes.byref(ms),
    )
    segs = [(int(seg_l[i]), int(seg_r[i])) for i in range(n_segs.value)]
    return {
        "lambda": float(lam.value), "expected_cost": float(exp_c.value),
        "total_nodes": int(tot_n.value), "segs": segs, "solver_ms": float(ms.value),
    }


def build_span_incremental_afull_bytes(U_mat: np.ndarray, grp_nvers: np.ndarray,
                                       graph_bytes_per_node: float) -> np.ndarray:
    """Compute estimated incremental A_full byte cost of adding candidate span [l, r]
    (graph bytes + sizeof(Graph) + adaptive visibility bytes)."""
    L = lib()
    sizeof_g = int(L.l3_graph_sizeof())
    sizeof_v = int(L.espalier_vis_sizeof())
    n = U_mat.shape[0]
    pref_v = np.concatenate(([0], np.cumsum(grp_nvers)))
    nv_mat = pref_v[1:][None, :] - pref_v[:-1][:, None]  # nv_mat[l, r] = sum_{i=l}^r grp_nvers[i]
    U_f = U_mat.astype(np.float64)
    graph_b = np.ceil(U_f * float(graph_bytes_per_node)) + sizeof_g
    # Adaptive visibility: 0 if nv <= 1, dense bitmaps if nv <= 64, packed twotier16 (~4B/node + overhead) if > 64
    words = (U_mat + 63) // 64
    vis_dense = sizeof_v + nv_mat * words * 8 + nv_mat
    vis_packed = sizeof_v + U_mat * 4 + np.maximum(0, nv_mat - (np.arange(n)[None, :] - np.arange(n)[:, None] + 1)) * 24 + nv_mat
    vis_b = np.where(nv_mat <= 1, 0, np.where(nv_mat <= 64, vis_dense, vis_packed))
    span_b = np.triu((graph_b + vis_b).astype(np.int64))
    return np.ascontiguousarray(span_b, dtype=np.int64)


def solve_sieve_greedy_v2_cpp(bi: dict, budget_graph_vis_bytes: int, graph_bytes_per_node: float,
                              cor_exp: float = 0.5, gamma_bf: Optional[float] = None,
                              max_segs: int = 256) -> dict:
    """Faithful SIEVE GreedyRatio solver (PVLDB'25 Def. 4.7-4.8, §4.3, §7.1):
    - Keeps base index I_inf = [0, n-1]
    - Uses min(gamma_bf * |C_v|, log(|U|) * (|U|/|C_v|)^cor_exp) in BOTH benefit & routing
    - Calibrates gamma_bf = ln(1000)/1000 per SIEVE §7.1 unless overridden
    - Charges each candidate span's incremental A_full bytes against budget_graph_vis_bytes."""
    L = lib()
    U_c = np.ascontiguousarray(bi["U_mat"], dtype=np.int64)
    n = U_c.shape[0]
    span_b = build_span_incremental_afull_bytes(U_c, bi["grp_nvers"], graph_bytes_per_node)
    ver_slot = np.ascontiguousarray(bi["ver_slot"], dtype=np.int32)
    ver_size = np.ascontiguousarray(bi["ver_size"], dtype=np.int64)
    ver_weight = np.ascontiguousarray(bi["ver_weight"], dtype=np.float64)
    n_vers = len(ver_slot)
    if gamma_bf is None:
        # SIEVE §7.1: gamma * 1000 = ln(1000) * (1000/1000)^cor -> gamma = ln(1000)/1000
        gamma_bf = math.log(1000.0) / 1000.0

    cap = max(max_segs, n + 4)
    seg_l = np.zeros(cap, dtype=np.int32)
    seg_r = np.zeros(cap, dtype=np.int32)
    n_segs = ctypes.c_int32()
    use_bf = np.zeros(n_vers, dtype=np.uint8)
    exp_c = ctypes.c_double()
    tot_n = ctypes.c_int64()
    tot_b = ctypes.c_int64()
    ms = ctypes.c_double()

    L.espalier_solve_sieve_greedy_v2(
        n, U_c.ctypes.data_as(c_i64), span_b.ctypes.data_as(c_i64),
        n_vers, ver_slot.ctypes.data_as(c_i32), ver_size.ctypes.data_as(c_i64), ver_weight.ctypes.data_as(c_d),
        int(budget_graph_vis_bytes), float(cor_exp), float(gamma_bf), int(cap),
        seg_l.ctypes.data_as(c_i32), seg_r.ctypes.data_as(c_i32), ctypes.byref(n_segs),
        use_bf.ctypes.data_as(c_u8),
        ctypes.byref(exp_c), ctypes.byref(tot_n), ctypes.byref(tot_b), ctypes.byref(ms),
    )
    segs = [(int(seg_l[i]), int(seg_r[i])) for i in range(n_segs.value)]
    bf_vers = {bi["ver_names"][i] for i in range(n_vers) if use_bf[i]}
    per_span_est_b = [int(span_b[l, r]) for l, r in segs]
    return {
        "cor_exp": float(cor_exp),
        "gamma_bf": round(float(gamma_bf), 8),
        "expected_cost": float(exp_c.value),
        "total_nodes": int(tot_n.value),
        "est_graph_vis_bytes": int(tot_b.value),
        "per_span_est_bytes": per_span_est_b,
        "segs": segs,
        "bf_versions": sorted(bf_vers),
        "n_bf_versions": len(bf_vers),
        "solver_ms": float(ms.value),
    }


def solve_lyresplit_v2_cpp(bi: dict, C_max: int) -> dict:
    """Faithful OrpheusDB / LyreSplit (PVLDB'17 §4.2) without post-hoc refinement and safe on non-monotone delta.
    Note: on DAGs (W1a, W2), applies OrpheusDB coherence/edge tests to atomic spine-plus-branch groups."""
    L = lib()
    U_c = np.ascontiguousarray(bi["U_mat"], dtype=np.int64)
    n = U_c.shape[0]
    grp_nv = np.ascontiguousarray(bi["grp_nvers"], dtype=np.int64)
    grp_ed = np.ascontiguousarray(bi["grp_edges"], dtype=np.int64)
    adj_ov = np.ascontiguousarray(bi["adj_overlap"], dtype=np.int64)
    seg_l = np.zeros(n, dtype=np.int32)
    seg_r = np.zeros(n, dtype=np.int32)
    n_segs = ctypes.c_int32()
    delta = ctypes.c_double()
    cc = ctypes.c_double()
    tot_n = ctypes.c_int64()
    ms = ctypes.c_double()
    L.espalier_solve_lyresplit_v2(
        n, U_c.ctypes.data_as(c_i64), grp_nv.ctypes.data_as(c_i64), grp_ed.ctypes.data_as(c_i64),
        adj_ov.ctypes.data_as(c_i64), int(C_max),
        seg_l.ctypes.data_as(c_i32), seg_r.ctypes.data_as(c_i32), ctypes.byref(n_segs),
        ctypes.byref(delta), ctypes.byref(cc), ctypes.byref(tot_n), ctypes.byref(ms),
    )
    segs = [(int(seg_l[i]), int(seg_r[i])) for i in range(n_segs.value)]
    return {
        "delta": round(float(delta.value), 6), "checkout_cost": float(cc.value),
        "total_nodes": int(tot_n.value), "segs": segs, "solver_ms": float(ms.value),
        "dag_adaptation": "atomic_spine_plus_branch_groups",
    }


def solve_lyresplit_candidates_cpp(bi: dict, C_max_hi: int, max_cands: int = 12) -> Tuple[List[dict], float]:
    """Return distinct LyreSplit partitions proposed by the delta sweep up to C_max_hi, sorted by checkout cost
    so R2 can retain the best MEASURED-FEASIBLE partition under exact A_full bytes."""
    L = lib()
    U_c = np.ascontiguousarray(bi["U_mat"], dtype=np.int64)
    n = U_c.shape[0]
    grp_nv = np.ascontiguousarray(bi["grp_nvers"], dtype=np.int64)
    grp_ed = np.ascontiguousarray(bi["grp_edges"], dtype=np.int64)
    adj_ov = np.ascontiguousarray(bi["adj_overlap"], dtype=np.int64)
    flat_l = np.zeros(max_cands * max(1, n), dtype=np.int32)
    flat_r = np.zeros(max_cands * max(1, n), dtype=np.int32)
    cand_off = np.zeros(max_cands + 1, dtype=np.int32)
    cand_d = np.zeros(max_cands, dtype=np.float64)
    cand_cc = np.zeros(max_cands, dtype=np.float64)
    cand_nd = np.zeros(max_cands, dtype=np.int64)
    n_cands = ctypes.c_int32()
    ms = ctypes.c_double()
    L.espalier_solve_lyresplit_candidates(
        n, U_c.ctypes.data_as(c_i64), grp_nv.ctypes.data_as(c_i64), grp_ed.ctypes.data_as(c_i64),
        adj_ov.ctypes.data_as(c_i64), int(C_max_hi), int(max_cands),
        flat_l.ctypes.data_as(c_i32), flat_r.ctypes.data_as(c_i32), cand_off.ctypes.data_as(c_i32),
        cand_d.ctypes.data_as(c_d), cand_cc.ctypes.data_as(c_d), cand_nd.ctypes.data_as(c_i64),
        ctypes.byref(n_cands), ctypes.byref(ms),
    )
    out = []
    for i in range(int(n_cands.value)):
        s, e = int(cand_off[i]), int(cand_off[i + 1])
        segs = [(int(flat_l[p]), int(flat_r[p])) for p in range(s, e)]
        out.append({
            "delta": round(float(cand_d[i]), 6),
            "checkout_cost": float(cand_cc[i]),
            "total_nodes": int(cand_nd[i]),
            "segs": segs,
            "solver_ms": float(ms.value),
            "dag_adaptation": "atomic_spine_plus_branch_groups",
        })
    return out, float(ms.value)


# ----------------------------------------------------------------------------
# Packed C++ Adaptive Visibility Metadata (Zero Retained Python Dicts of Arrays)
# ----------------------------------------------------------------------------
def vis_content_sha256(vis_ptr: int) -> str:
    """Exact cryptographic SHA-256 over ALL actual SegmentVis mask/interval/branch buffers."""
    buf = ctypes.create_string_buffer(65)
    lib().espalier_vis_sha256(ctypes.c_void_p(int(vis_ptr)), buf)
    return buf.value.decode("ascii")


def free_meta(meta: Optional[dict]):
    if meta and meta.get("vis_ptr"):
        lib().espalier_vis_free(ctypes.c_void_p(meta["vis_ptr"]))
        meta["vis_ptr"] = 0


def _build_adaptive_meta_reference(seg_spine_names: List[str],
                        seg_branches: Dict[str, List[str]],
                        vers: Dict[str, np.ndarray],
                        seg_gids: np.ndarray,
                        force_mode: Optional[str] = None) -> dict:
    """Reference (pre-12-10, per-node Python loops) implementation of build_adaptive_meta.
    Kept only for the bit-exact equivalence test (test_adaptive_meta_vectorized_equivalence).
    When force_mode is None and n_vers > 64, compares exact allocated bytes of twotier16 vs dense
    and keeps the smaller encoding so dense_upper_b is a provable upper bound."""
    L = lib()
    n = len(seg_gids)
    L_sp = len(seg_spine_names)
    all_vers = list(seg_spine_names)
    for sv in seg_spine_names:
        all_vers.extend(seg_branches.get(sv, []))
    n_vers = len(all_vers)

    if n_vers == 0:
        vp = int(L.espalier_vis_create_empty())
        return {
            "mode": "empty",
            "vis_ptr": vp,
            "vis_sha256": vis_content_sha256(vp),
            "slot_map": {},
            "n_nodes": n,
            "n_versions": 0,
            "total_meta_bytes": int(L.espalier_vis_bytes(ctypes.c_void_p(vp))),
            "dense_bitmap_bytes": 0,
        }

    max_g = int(seg_gids.max()) if n > 0 else -1
    min_g = int(seg_gids.min()) if n > 0 else 0
    if n > 0 and min_g >= 0 and max_g <= 10_000_000:
        gid_lut = np.full(max_g + 1, -1, dtype=np.int32)
        gid_lut[seg_gids] = np.arange(n, dtype=np.int32)
        def _map_lids(arr: np.ndarray) -> np.ndarray:
            if len(arr) == 0:
                return np.empty(0, dtype=np.int32)
            a = arr if arr.dtype == np.int32 else np.asarray(arr, dtype=np.int32)
            if int(a.min()) >= 0 and int(a.max()) <= max_g:
                lids = gid_lut[a]
            else:
                in_r = (a >= 0) & (a <= max_g)
                lids = gid_lut[a[in_r]]
            return lids[lids >= 0]
    else:
        gid_to_lid = {int(g): i for i, g in enumerate(seg_gids.tolist())}
        def _map_lids(arr: np.ndarray) -> np.ndarray:
            return np.fromiter((gid_to_lid[int(g)] for g in arr.tolist() if int(g) in gid_to_lid), dtype=np.int32)

    if n_vers == 1 and force_mode is None:
        v0 = all_vers[0]
        # Verify exact coverage: every graph node belongs to v0
        lids0 = _map_lids(vers[v0])
        if len(lids0) == n or len(np.unique(lids0)) == n:
            vp = int(L.espalier_vis_create_unfiltered(n))
            return {
                "mode": "unfiltered",
                "vis_ptr": vp,
                "vis_sha256": vis_content_sha256(vp),
                "slot_map": {v0: 0},
                "n_nodes": n,
                "n_versions": 1,
                "total_meta_bytes": int(L.espalier_vis_bytes(ctypes.c_void_p(vp))),
                "dense_bitmap_bytes": ((n + 63) // 64) * 8,
            }

    mode = force_mode or ("dense" if n_vers <= 64 else "twotier16")
    words = (n + 63) // 64
    dense_bytes = n_vers * words * 8
    sizeof_v = int(L.espalier_vis_sizeof())
    dense_alloc_exact = sizeof_v + dense_bytes + n_vers

    def _build_dense():
        bits = np.zeros((n_vers, words), dtype=np.uint64)
        nonempty = np.zeros(n_vers, dtype=np.uint8)
        smap: Dict[str, int] = {}
        for slot_i, v in enumerate(all_vers):
            smap[v] = slot_i
            lids = _map_lids(vers[v])
            if len(lids):
                np.bitwise_or.at(bits[slot_i], lids >> 6, np.uint64(1) << (lids & 63).astype(np.uint64))
                nonempty[slot_i] = 1
        vp_d = int(L.espalier_vis_create_dense(
            n, n_vers, words,
            bits.ctypes.data_as(c_u64), nonempty.ctypes.data_as(c_u8),
        ))
        alloc_d = int(L.espalier_vis_bytes(ctypes.c_void_p(vp_d)))
        sha_d = vis_content_sha256(vp_d)
        del bits, nonempty
        return {
            "mode": "dense",
            "vis_ptr": vp_d,
            "vis_sha256": sha_d,
            "slot_map": smap,
            "n_nodes": n,
            "n_versions": n_vers,
            "total_meta_bytes": alloc_d,
            "dense_bitmap_bytes": int(dense_bytes),
        }

    if mode == "dense":
        return _build_dense()

    # Packed uint16_t 4 B/node spine intervals + overflow CSR + flat CSR branch deltas inside C++ SegmentVis
    assert L_sp < 65534, "Spine segment exceeds uint16_t range"
    open_start = np.full(n, -1, dtype=np.int32)
    intervals: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    spine_lid_sets: Dict[str, set[int]] = {}
    active_mask = np.zeros(n, dtype=np.bool_)
    cur_mask = np.zeros(n, dtype=np.bool_)
    slot_map = {}
    nonempty_list: List[int] = []

    for idx, sv in enumerate(seg_spine_names):
        slot_map[sv] = idx
        lids = _map_lids(vers[sv])
        if seg_branches.get(sv):
            spine_lid_sets[sv] = set(lids.tolist())
        nonempty_list.append(1 if len(lids) > 0 else 0)
        if idx == 0:
            active_mask[lids] = True
            open_start[lids] = 0
        else:
            cur_mask.fill(False)
            cur_mask[lids] = True
            closed = np.flatnonzero(active_mask & ~cur_mask)
            opened = np.flatnonzero(~active_mask & cur_mask)
            for u in closed.tolist():
                intervals[u].append((int(open_start[u]), idx))
                open_start[u] = -1
            if len(opened):
                open_start[opened] = idx
            active_mask[:] = cur_mask
    still_open = np.flatnonzero(open_start >= 0)
    for u in still_open.tolist():
        intervals[u].append((int(open_start[u]), L_sp))

    b16 = np.full(n, 0xFFFE, dtype=np.uint16)
    d16 = np.zeros(n, dtype=np.uint16)
    ov_off = [0]
    ov_b: List[int] = []
    ov_d: List[int] = []
    ov_ext = np.zeros(1, dtype=np.int32)
    n_multi = 0
    for u in range(n):
        ivs = intervals[u]
        if len(ivs) == 1:
            b16[u] = ivs[0][0]
            d16[u] = ivs[0][1]
        elif len(ivs) > 1:
            idx = len(ov_off) - 1
            n_multi += 1
            b16[u] = 0xFFFF
            if idx < 0xFFFF:
                d16[u] = idx
            else:
                if len(ov_ext) == 1:
                    ov_ext = np.zeros(n, dtype=np.int32)
                d16[u] = 0xFFFF
                ov_ext[u] = idx
            for b_, d_ in ivs:
                ov_b.append(b_)
                ov_d.append(d_)
            ov_off.append(len(ov_b))

    ov_off_a = np.asarray(ov_off, dtype=np.int32)
    ov_b_a = np.asarray(ov_b if ov_b else [0], dtype=np.uint16)
    ov_d_a = np.asarray(ov_d if ov_d else [0], dtype=np.uint16)

    br_base: List[int] = []
    br_add_off = [0]
    br_add_flat: List[int] = []
    br_rem_off = [0]
    br_rem_flat: List[int] = []
    br_idx = 0
    for idx, sv in enumerate(seg_spine_names):
        bvs = seg_branches.get(sv, [])
        if not bvs:
            continue
        base_set = spine_lid_sets[sv]
        for bv in bvs:
            bset = set(_map_lids(vers[bv]).tolist())
            adds = sorted(bset - base_set)
            rems = sorted(base_set - bset)
            slot_map[bv] = -(br_idx + 1)
            br_idx += 1
            br_base.append(idx)
            br_add_flat.extend(adds)
            br_add_off.append(len(br_add_flat))
            br_rem_flat.extend(rems)
            br_rem_off.append(len(br_rem_flat))
            nonempty_list.append(1 if len(bset) > 0 else 0)

    n_br = len(br_base)
    br_base_a = np.asarray(br_base if br_base else [0], dtype=np.uint16)
    br_add_off_a = np.asarray(br_add_off, dtype=np.int32)
    br_add_flat_a = np.asarray(br_add_flat if br_add_flat else [0], dtype=np.int32)
    br_rem_off_a = np.asarray(br_rem_off, dtype=np.int32)
    br_rem_flat_a = np.asarray(br_rem_flat if br_rem_flat else [0], dtype=np.int32)
    nonempty_a = np.asarray(nonempty_list, dtype=np.uint8)

    vp = int(L.espalier_vis_create_twotier16(
        n, L_sp, n_vers,
        b16.ctypes.data_as(c_u16), d16.ctypes.data_as(c_u16),
        ov_off_a.ctypes.data_as(c_i32), len(ov_off_a),
        ov_b_a.ctypes.data_as(c_u16) if len(ov_b) else None,
        ov_d_a.ctypes.data_as(c_u16) if len(ov_d) else None, len(ov_b),
        ov_ext.ctypes.data_as(c_i32), len(ov_ext),
        br_base_a.ctypes.data_as(c_u16) if n_br else None, n_br,
        br_add_off_a.ctypes.data_as(c_i32) if n_br else None,
        br_add_flat_a.ctypes.data_as(c_i32) if len(br_add_flat) else None, len(br_add_flat),
        br_rem_off_a.ctypes.data_as(c_i32) if n_br else None,
        br_rem_flat_a.ctypes.data_as(c_i32) if len(br_rem_flat) else None, len(br_rem_flat),
        nonempty_a.ctypes.data_as(c_u8),
    ))
    alloc_b = int(L.espalier_vis_bytes(ctypes.c_void_p(vp)))
    # When force_mode is None, keep the strictly smaller encoding so dense is a true upper bound!
    if force_mode is None and alloc_b > dense_alloc_exact:
        L.espalier_vis_free(ctypes.c_void_p(vp))
        return _build_dense()
    return {
        "mode": "twotier16",
        "vis_ptr": vp,
        "vis_sha256": vis_content_sha256(vp),
        "slot_map": slot_map,
        "n_nodes": n,
        "n_spine": L_sp,
        "n_branches": n_br,
        "n_multi_interval_nodes": n_multi,
        "n_versions": n_vers,
        "total_meta_bytes": alloc_b,
        "dense_bitmap_bytes": int(dense_bytes),
    }


def build_adaptive_meta(seg_spine_names: List[str],
                        seg_branches: Dict[str, List[str]],
                        vers: Dict[str, np.ndarray],
                        seg_gids: np.ndarray,
                        force_mode: Optional[str] = None) -> dict:
    """Build packed C++ SegmentVis handle and return its exact C++ allocated_bytes() and vis_sha256.
    When force_mode is None and n_vers > 64, compares exact allocated bytes of twotier16 vs dense
    and keeps the smaller encoding so dense_upper_b is a provable upper bound.
    Vectorized (12-10): passes the same buffers to C++ as _build_adaptive_meta_reference, so the
    SegmentVis content (vis_sha256), allocated bytes, mode and slot_map are identical; the per-node
    Python interval lists and per-branch Python sets are replaced by numpy masks."""
    n = len(seg_gids)
    max_g = int(seg_gids.max()) if n > 0 else -1
    min_g = int(seg_gids.min()) if n > 0 else 0
    if n == 0 or min_g < 0 or max_g > 10_000_000 or sys.byteorder != "little":
        return _build_adaptive_meta_reference(seg_spine_names, seg_branches, vers, seg_gids, force_mode)
    L = lib()
    L_sp = len(seg_spine_names)
    all_vers = list(seg_spine_names)
    for sv in seg_spine_names:
        all_vers.extend(seg_branches.get(sv, []))
    n_vers = len(all_vers)
    if n_vers == 0:
        return _build_adaptive_meta_reference(seg_spine_names, seg_branches, vers, seg_gids, force_mode)

    gid_lut = np.full(max_g + 1, -1, dtype=np.int32)
    gid_lut[seg_gids] = np.arange(n, dtype=np.int32)
    lid_cache: Dict[str, np.ndarray] = {}

    def _map_lids(v: str) -> np.ndarray:
        got = lid_cache.get(v)
        if got is not None:
            return got
        arr = vers[v]
        if len(arr) == 0:
            lids = np.empty(0, dtype=np.int32)
        else:
            a = arr if arr.dtype == np.int32 else np.asarray(arr, dtype=np.int32)
            if int(a.min()) >= 0 and int(a.max()) <= max_g:
                lids = gid_lut[a]
            else:
                in_r = (a >= 0) & (a <= max_g)
                lids = gid_lut[a[in_r]]
            lids = lids[lids >= 0]
        lid_cache[v] = lids
        return lids

    if n_vers == 1 and force_mode is None:
        v0 = all_vers[0]
        lids0 = _map_lids(v0)
        if len(lids0) == n or len(np.unique(lids0)) == n:
            vp = int(L.espalier_vis_create_unfiltered(n))
            return {
                "mode": "unfiltered",
                "vis_ptr": vp,
                "vis_sha256": vis_content_sha256(vp),
                "slot_map": {v0: 0},
                "n_nodes": n,
                "n_versions": 1,
                "total_meta_bytes": int(L.espalier_vis_bytes(ctypes.c_void_p(vp))),
                "dense_bitmap_bytes": ((n + 63) // 64) * 8,
            }

    mode = force_mode or ("dense" if n_vers <= 64 else "twotier16")
    words = (n + 63) // 64
    dense_bytes = n_vers * words * 8
    sizeof_v = int(L.espalier_vis_sizeof())
    dense_alloc_exact = sizeof_v + dense_bytes + n_vers

    def _build_dense():
        smap: Dict[str, int] = {}
        nonempty = np.zeros(n_vers, dtype=np.uint8)
        rows = np.zeros((n_vers, words * 64), dtype=np.bool_)
        for slot_i, v in enumerate(all_vers):
            smap[v] = slot_i
            lids = _map_lids(v)
            if len(lids):
                rows[slot_i, lids] = True
                nonempty[slot_i] = 1
        # bit (lid & 63) of word (lid >> 6), as np.bitwise_or.at in the reference (little-endian uint64)
        bits = np.ascontiguousarray(np.packbits(rows, axis=1, bitorder="little")).view(np.uint64)
        del rows
        assert bits.shape == (n_vers, words)
        vp_d = int(L.espalier_vis_create_dense(
            n, n_vers, words,
            bits.ctypes.data_as(c_u64), nonempty.ctypes.data_as(c_u8),
        ))
        alloc_d = int(L.espalier_vis_bytes(ctypes.c_void_p(vp_d)))
        sha_d = vis_content_sha256(vp_d)
        del bits, nonempty
        return {
            "mode": "dense",
            "vis_ptr": vp_d,
            "vis_sha256": sha_d,
            "slot_map": smap,
            "n_nodes": n,
            "n_versions": n_vers,
            "total_meta_bytes": alloc_d,
            "dense_bitmap_bytes": int(dense_bytes),
        }

    if mode == "dense":
        return _build_dense()

    assert L_sp < 65534, "Spine segment exceeds uint16_t range"
    # Maximal runs [s, e) of consecutive spine indices containing each node, recorded when they close.
    open_start = np.full(n, -1, dtype=np.int32)
    active_mask = np.zeros(n, dtype=np.bool_)
    cur_mask = np.zeros(n, dtype=np.bool_)
    rec_u: List[np.ndarray] = []
    rec_s: List[np.ndarray] = []
    rec_e: List[np.ndarray] = []
    slot_map: Dict[str, int] = {}
    nonempty_list: List[int] = []
    for idx, sv in enumerate(seg_spine_names):
        slot_map[sv] = idx
        lids = _map_lids(sv)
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
        order = np.lexsort((iv_s, iv_u))  # node-major, then by start (= closing order per node)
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
    n_multi = int(len(multi_nodes))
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
    for idx, sv in enumerate(seg_spine_names):
        bvs = seg_branches.get(sv, [])
        if not bvs:
            continue
        base_mask.fill(False)
        base_mask[_map_lids(sv)] = True
        for bv in bvs:
            blids = _map_lids(bv)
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
    alloc_b = int(L.espalier_vis_bytes(ctypes.c_void_p(vp)))
    if force_mode is None and alloc_b > dense_alloc_exact:
        L.espalier_vis_free(ctypes.c_void_p(vp))
        return _build_dense()
    return {
        "mode": "twotier16",
        "vis_ptr": vp,
        "vis_sha256": vis_content_sha256(vp),
        "slot_map": slot_map,
        "n_nodes": n,
        "n_spine": L_sp,
        "n_branches": n_br,
        "n_multi_interval_nodes": n_multi,
        "n_versions": n_vers,
        "total_meta_bytes": alloc_b,
        "dense_bitmap_bytes": int(dense_bytes),
    }


# ----------------------------------------------------------------------------
# Corpus-Only SQ8 Quantizer (NEVER touches Q_cal or Q_test!)
# ----------------------------------------------------------------------------
def fit_sq8_corpus(X: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Fit global isotropic scalar min-max SQ8 parameters STRICTLY on corpus X."""
    vmin = float(X.min())
    vmax = float(X.max())
    scale = 255.0 / max(vmax - vmin, 1e-6)
    X8 = np.ascontiguousarray(np.clip(np.rint((X - vmin) * scale), 0, 255), dtype=np.uint8)
    return X8, vmin, scale


def transform_sq8(A: np.ndarray, vmin: float, scale: float) -> np.ndarray:
    """Transform queries/vectors using frozen corpus-only (vmin, scale) parameters."""
    return np.ascontiguousarray(np.clip(np.rint((A - vmin) * scale), 0, 255), dtype=np.uint8)
