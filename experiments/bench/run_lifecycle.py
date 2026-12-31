#!/usr/bin/env python3
"""Version operations, the online manager, merge policies, and compaction after a history deletion.

Subparts (--subpart ops|online|coalesce|gc):
  1. ops: Real C++ ServingSeg whole-op paths ONLY (every op timer wraps the C++ call ONLY):
     - branch_create: lock + BranchRegistry + SegmentVis slot allocation + routing publication
     - commit: real incremental HNSW delta insert + deletions (tombstones) + SegmentVis resize/publish
     - merge: 32-thread HNSW insert of strictly DISTINCT chunk IDs + SegmentVis publish + registry update
     - delete_branch: lock + routing invalidation + SegmentVis bitmap zeroing + registry tombstone
     - delete_history: foreground tombstone + real async std::thread shadow rebuild while concurrent
       foreground reader executes real queries against the old ServingSeg + atomic pointer swap!
     32 threads, 3 reps, reports median and max per op and delta size.
  2. online: Real Graph*-only LiveOnlineManager serving queries from its OWN live C++ segments:
     - Replays branches on BOTH W1a (pandas full DAG with rollout branches & deletions) and W2 (stable/Android)
     - Enforces exact integer A_full byte cap DURING ops as well as steady state (reports both peaks)
     - Online vs offline Espalier-WDP evaluated on the EXACT SAME active versions & active_union denominator
       with balanced paired timing (eval_live_versions_paired)
  3. coalesce: min_penalty / fifo / random at beta in {0.08, 0.12, 0.20} on django, W2 (with branches), W3
  4. gc: W2 31% deletion with the persisted Q_cal/Q_test split and common ascending R_EF_GRID:
     - Clones identical gp_pre via l3b_graph_copy for BOTH inplace (l3b_gc mode=1) and edge_drop (l3b_gc mode=0)
     - Calibrates shadow_calibrated with common ascending grid (espalier_calibrate_shadow_ef_ascending),
       reporting share-hinted espalier_calibrate_shadow_ef separately as shadow_hint_diagnostic
     - Runs real async shadow thread + atomic swap with full foreground & background stage breakdown
     - Balanced paired timing against pre_gc for every post-GC arm!
"""
from __future__ import annotations
import argparse
import ctypes
import gzip
import json
import os
import shutil
import sys
import tempfile
import time
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
if DIR not in sys.path:
    sys.path.insert(0, DIR)
SRC = os.path.join(os.path.dirname(DIR), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import espalier as B2
import espalier_solver as BS
import data_loader as DL
import common as RC

c_f, c_i32, c_u8, c_u64, c_d = B2.c_f, B2.c_i32, B2.c_u8, B2.c_u64, B2.c_d


# ----------------------------------------------------------------------------
# Pure C++-Only Whole-Op Timers (verified by AST unit test: ONLY the C++ call is timed)
# ----------------------------------------------------------------------------
def time_op_branch_create(L, ss, branch_id: int, parent_vid: int) -> float:
    secs = ctypes.c_double()
    L.espalier_serving_op_branch_create(ss, branch_id, parent_vid, ctypes.byref(secs))
    return float(secs.value)


def time_op_commit(L, ss, X: np.ndarray, parent_vid: int, new_vid: int,
                   del_gids: np.ndarray, add_gids: np.ndarray,
                   threads: int) -> tuple[float, int]:
    secs = ctypes.c_double()
    dc = ctypes.c_uint64()
    L.espalier_serving_op_commit(
        ss, X.ctypes.data_as(c_f), parent_vid, new_vid,
        del_gids.ctypes.data_as(c_i32) if len(del_gids) else None, len(del_gids),
        add_gids.ctypes.data_as(c_i32) if len(add_gids) else None, len(add_gids),
        16, 128, threads, ctypes.byref(secs), ctypes.byref(dc),
    )
    return float(secs.value), int(dc.value)


def time_op_merge(L, ss, branch_id: int, target_vid: int, merged_vid: int,
                  X: np.ndarray, threads: int) -> tuple[float, int]:
    secs = ctypes.c_double()
    dc = ctypes.c_uint64()
    L.espalier_serving_op_merge(
        ss, branch_id, target_vid, merged_vid, X.ctypes.data_as(c_f),
        16, 128, threads, ctypes.byref(secs), ctypes.byref(dc),
    )
    return float(secs.value), int(dc.value)


def time_op_delete_branch(L, ss, branch_id: int) -> float:
    secs = ctypes.c_double()
    L.espalier_serving_op_delete_branch(ss, branch_id, ctypes.byref(secs))
    return float(secs.value)


def time_op_delete_history(
    L, ss, del_vids: np.ndarray, X: np.ndarray,
    Q_reader: np.ndarray, reader_vid: int, reader_ef: int,
    bg_threads: int,
    cal_vids: np.ndarray | None = None,
    cal_Q_flat: np.ndarray | None = None,
    cal_gt_flat: np.ndarray | None = None,
    cal_q_off: np.ndarray | None = None,
    cal_k: int = 10, cal_target: float = 0.95,
    share_memory: np.ndarray | None = None,
    shadow_efc: int = 128,
    policy: int = 1,
):
    stage_s = np.zeros(5, dtype=np.float64)
    bg_s = ctypes.c_double()
    sw_s = ctypes.c_double()
    q_done = ctypes.c_int32()
    surv_n = ctypes.c_int32()
    n_cal = int(len(cal_vids)) if cal_vids is not None else 0
    cal_ef = np.zeros(max(1, n_cal), dtype=np.int32)
    cal_rec = np.zeros(max(1, n_cal), dtype=np.float64)
    cal_ms = np.zeros(max(1, n_cal), dtype=np.float64)
    args = (
        ss, del_vids.ctypes.data_as(c_i32), len(del_vids),
        X.ctypes.data_as(c_f),
        Q_reader.ctypes.data_as(c_f) if len(Q_reader) else None, len(Q_reader), reader_vid, reader_ef,
        cal_vids.ctypes.data_as(c_i32) if n_cal > 0 else None, n_cal,
        cal_Q_flat.ctypes.data_as(c_f) if n_cal > 0 else None,
        cal_gt_flat.ctypes.data_as(c_i32) if n_cal > 0 else None,
        cal_q_off.ctypes.data_as(c_i32) if n_cal > 0 else None,
        cal_k, cal_target,
        16, shadow_efc, bg_threads,
        stage_s.ctypes.data_as(c_d), ctypes.byref(bg_s), ctypes.byref(sw_s),
        ctypes.byref(q_done), ctypes.byref(surv_n),
        cal_ef.ctypes.data_as(c_i32), cal_rec.ctypes.data_as(c_d), cal_ms.ctypes.data_as(c_d),
    )
    if share_memory is None:
        L.espalier_serving_op_delete_history_async(*args)
    else:
        if (share_memory.dtype != np.int64 or share_memory.shape != (9,)
                or not share_memory.flags.c_contiguous or not share_memory.flags.writeable):
            raise ValueError("GC accounting needs nine writable contiguous int64 counters")
        rc = L.espalier_serving_op_delete_history_async_policy(
            *args, share_memory.ctypes.data_as(B2.c_i64), int(policy))
        if rc != 0:
            raise RuntimeError(f"GC publication aborted, epoch guard rc={rc}")
    return (
        float(stage_s[0]), float(bg_s.value), float(sw_s.value), int(q_done.value),
        int(surv_n.value), stage_s.tolist(), cal_ef[:n_cal].tolist(), cal_rec[:n_cal].tolist(), cal_ms[:n_cal].tolist(),
    )


def get_serving_visible_gids(L, ss, vid: int) -> np.ndarray | None:
    cnt = int(L.espalier_serving_get_visible_gids(ss, int(vid), None, 0))
    if cnt < 0:
        return None
    if cnt == 0:
        return np.empty(0, dtype=np.int32)
    buf = np.empty(cnt, dtype=np.int32)
    L.espalier_serving_get_visible_gids(ss, int(vid), buf.ctypes.data_as(c_i32), cnt)
    return buf


# ----------------------------------------------------------------------------
# Subpart 1: Real C++ Whole-Op ServingSeg Benchmark (32 threads, 3 reps)
# ----------------------------------------------------------------------------
def run_r4_ops(scope: dict, threads: int = 32) -> dict:
    L = B2.lib()
    X = np.ascontiguousarray(scope["X"], dtype=np.float32)
    Q = np.ascontiguousarray(scope["Q"], dtype=np.float32)
    vers, order = scope["vers"], scope["order"]
    dim = int(scope["dim"])
    if "spine" in scope and "branches_of" in scope:
        spine, branches_of = scope["spine"], scope["branches_of"]
    else:
        spine, branches_of, _ = BS.decompose_dag(scope["name"], order, vers)

    # Pick a realistic base window (up to 16 spine versions) + REAL next-version commit delta (incl. rebirths!)
    n_base_vers = min(16, max(2, len(spine) - 2))
    base_vers_names = spine[:n_base_vers]
    parent_v = base_vers_names[-1]
    next_v = spine[n_base_vers] if n_base_vers < len(spine) else spine[-1]
    base_gids = np.unique(np.concatenate([vers[v] for v in base_vers_names])).astype(np.int32)
    base_set = set(base_gids.tolist())
    parent_set = set(vers[parent_v].tolist())
    next_set = set(vers[next_v].tolist())

    # Real commit delta relative to parent_v (includes both novel IDs AND rebirths already in base_set!)
    commit_add_gids = np.array(sorted(next_set - parent_set), dtype=np.int32)
    commit_del_gids = np.array(sorted(parent_set - next_set), dtype=np.int32)
    commit_rebirths = sorted((next_set - parent_set) & base_set)
    commit_novel = sorted((next_set - parent_set) - base_set)

    # Major (R4 ops): Use the branch's TRUE parent (branches_of[parent_v]) if present,
    # or a SINGLE future endpoint diff (spine[end_idx] vs parent_v) as fallback — NEVER union multiple future snapshots!
    br_source_desc = ""
    br_add_set: set[int] = set()
    br_del_set: set[int] = set()
    src_branch_set: set[int] = set(parent_set)
    true_parent_branches = list(branches_of.get(parent_v, []))
    if true_parent_branches:
        best_bv = max(true_parent_branches, key=lambda b: len(set(vers[b].tolist()) ^ parent_set))
        bv_set = set(vers[best_bv].tolist())
        br_add_set = bv_set - parent_set
        br_del_set = parent_set - bv_set
        src_branch_set = set(bv_set)
        br_source_desc = f"real_true_parent_branch:{best_bv}@parent={parent_v}"
    if not (br_add_set - (base_set | next_set)):
        # Single endpoint diff: pick one future spine endpoint after next_v (diffed against parent_v)
        end_idx = min(len(spine) - 1, n_base_vers + 5)
        if end_idx > n_base_vers:
            end_v = spine[end_idx]
            end_set = set(vers[end_v].tolist())
            br_add_set = end_set - parent_set
            br_del_set = parent_set - end_set
            src_branch_set = set(end_set)
            br_source_desc = f"single_endpoint_diff:{end_v}_vs_{parent_v}"
    merge_add_gids = np.array(sorted(br_add_set), dtype=np.int32)
    merge_del_gids = np.array(sorted(br_del_set), dtype=np.int32)
    merge_distinct_novel = sorted(br_add_set - (base_set | next_set))
    # Independently derived changed branch view directly from source snapshot (not reconstructed from delta)
    expected_branch_set = set(src_branch_set)
    expected_merged_set = (next_set - (parent_set - src_branch_set)) | (src_branch_set - parent_set)

    n_del_vers = max(1, n_base_vers // 2)
    Q_reader = np.ascontiguousarray(Q[: min(64, len(Q))], dtype=np.float32)

    br_create_s, commit_s, merge_s, del_br_fg_s, del_br_repair_s = [], [], [], [], []
    del_hist_fg_s, del_hist_bg_s, del_hist_swap_s, del_hist_reader_q = [], [], [], []
    commit_dcs, merge_dcs, merge_growth_nodes_reps = [], [], []
    last_surv_nodes = 0
    exp_mg_arr = np.array(sorted(expected_merged_set), dtype=np.int32)
    exp_br_arr = np.array(sorted(expected_branch_set), dtype=np.int32)

    for rep in range(RC.REPS):
        ix, gp, g_gid, _, _, _ = RC.build_graph_cpp(X, base_gids, M=16, efC=128, threads=threads)
        L.l3_hnsw_free(ix)
        meta = B2.build_adaptive_meta(base_vers_names, {sv: [] for sv in base_vers_names}, vers, g_gid, force_mode="dense")
        v2slot = np.array([meta["slot_map"][sv] for sv in base_vers_names], dtype=np.int32)

        ss = L.espalier_serving_create(gp, ctypes.c_void_p(meta["vis_ptr"]), v2slot.ctypes.data_as(c_i32), len(v2slot))
        meta["vis_ptr"] = 0

        try:
            parent_vid = n_base_vers - 1
            branch_vid = n_base_vers
            commit_vid = n_base_vers + 1
            merged_vid = n_base_vers + 2

            # 1. branch_create from REAL parent_vid -> assert exact parent visible IDs!
            br_create_s.append(time_op_branch_create(L, ss, branch_vid, parent_vid))
            vis_br = get_serving_visible_gids(L, ss, branch_vid)
            assert vis_br is not None and np.array_equal(vis_br, vers[parent_v]), "branch_create visibility mismatch!"

            # Register the branch's pending delta on branch_vid WITHOUT pre-inserting
            # its novel IDs into the serving graph, so timed merge performs the actual HNSW insertions!
            L.espalier_serving_branch_set_delta(
                ss, branch_vid,
                merge_add_gids.ctypes.data_as(c_i32) if len(merge_add_gids) else None, len(merge_add_gids),
                merge_del_gids.ctypes.data_as(c_i32) if len(merge_del_gids) else None, len(merge_del_gids),
            )

            # 2. commit onto REAL parent_vid (handles rebirths + dels) -> assert exact visible IDs!
            cs, cdc = time_op_commit(L, ss, X, parent_vid, commit_vid, commit_del_gids, commit_add_gids, threads)
            commit_s.append(cs)
            commit_dcs.append(cdc)
            vis_cm = get_serving_visible_gids(L, ss, commit_vid)
            assert vis_cm is not None and np.array_equal(vis_cm, vers[next_v]), "commit visibility mismatch!"
            # Verify parent_vid and branch_vid visibility were NOT corrupted!
            vis_par = get_serving_visible_gids(L, ss, parent_vid)
            assert vis_par is not None and np.array_equal(vis_par, vers[parent_v]), "commit corrupted parent visibility!"
            vis_br_pre_merge = get_serving_visible_gids(L, ss, branch_vid)
            assert vis_br_pre_merge is not None and np.array_equal(vis_br_pre_merge, vers[parent_v]), "commit corrupted branch visibility!"

            # 3. pending-delta merge of branch_vid onto commit_vid -> MUST insert all distinct novel IDs!
            n_before_merge = int(L.l3_graph_n(L.espalier_serving_graph(ss)))
            ms, mdc = time_op_merge(L, ss, branch_vid, commit_vid, merged_vid, X, threads)
            n_after_merge = int(L.l3_graph_n(L.espalier_serving_graph(ss)))
            merge_growth = n_after_merge - n_before_merge
            assert merge_growth == len(merge_distinct_novel), (
                f"Timed merge graph growth mismatch: got {merge_growth} != expected {len(merge_distinct_novel)}"
            )
            if len(merge_distinct_novel) > 0:
                assert mdc > 0, (
                    f"Timed merge reported 0 distance computations despite {len(merge_distinct_novel)} novel inserts!"
                )
            merge_s.append(ms)
            merge_dcs.append(mdc)
            merge_growth_nodes_reps.append(merge_growth)
            vis_mg = get_serving_visible_gids(L, ss, merged_vid)
            assert vis_mg is not None and np.array_equal(vis_mg, exp_mg_arr), "merge visibility mismatch!"
            # Verify branch_vid base view is PRESERVED across pending-delta merge!
            vis_br_post_merge = get_serving_visible_gids(L, ss, branch_vid)
            assert vis_br_post_merge is not None and np.array_equal(vis_br_post_merge, vers[parent_v]), \
                "merge corrupted branch_vid base view!"

            # 4. delete_branch -> assert invalidated slot & empty visibility (while merged_vid stays live)!
            del_br_fg_s.append(time_op_delete_branch(L, ss, branch_vid))
            assert int(L.espalier_serving_is_ver_alive(ss, branch_vid)) == 0
            assert get_serving_visible_gids(L, ss, branch_vid) is None
            vis_mg_after_delbr = get_serving_visible_gids(L, ss, merged_vid)
            assert vis_mg_after_delbr is not None and np.array_equal(vis_mg_after_delbr, exp_mg_arr)

            # Separate optional 5% local in-place repair reference on a cloned graph
            gp_cur = L.espalier_serving_graph(ss)
            copy_bytes = ctypes.c_longlong()
            gp_clone = L.l3b_graph_copy(gp_cur, ctypes.byref(copy_bytes))
            n_cur = int(L.l3_graph_n(gp_clone))
            dead5 = np.zeros(n_cur, dtype=np.uint8)
            dead5[: max(1, int(0.05 * n_cur))] = 1
            gc_out = np.zeros(3, dtype=np.int64)
            t0 = time.perf_counter()
            L.l3b_gc(gp_clone, X.ctypes.data_as(c_f), dead5.ctypes.data_as(c_u8), 1, threads,
                     gc_out.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
            del_br_repair_s.append(time.perf_counter() - t0)
            L.l3_graph_free(gp_clone)

            # 5. delete_history: drops oldest half of base_vers while PRESERVING post-commit & post-merge!
            del_vids = np.arange(n_del_vers, dtype=np.int32)
            bg_threads = max(1, threads - 1)
            fg_s, bg_s, sw_s, q_done, surv_n, _, _, _, _ = time_op_delete_history(
                L, ss, del_vids, X, Q_reader, commit_vid, 64, bg_threads,
            )
            del_hist_fg_s.append(fg_s)
            del_hist_bg_s.append(bg_s)
            del_hist_swap_s.append(sw_s)
            del_hist_reader_q.append(q_done)
            last_surv_nodes = surv_n

            # Post-swap visibility assertions across deleted AND surviving (incl. commit_vid, merged_vid)!
            for dvid in del_vids.tolist() + [branch_vid]:
                assert int(L.espalier_serving_is_ver_alive(ss, dvid)) == 0, f"Deleted vid {dvid} still alive!"
                assert get_serving_visible_gids(L, ss, dvid) is None
            for svid in range(n_del_vers, n_base_vers):
                v_after = get_serving_visible_gids(L, ss, svid)
                assert v_after is not None and np.array_equal(v_after, vers[base_vers_names[svid]])
            v_cm_after = get_serving_visible_gids(L, ss, commit_vid)
            assert v_cm_after is not None and np.array_equal(v_cm_after, vers[next_v])
            v_mg_after = get_serving_visible_gids(L, ss, merged_vid)
            assert v_mg_after is not None and np.array_equal(v_mg_after, exp_mg_arr)
        finally:
            L.espalier_serving_free(ss)

    # Separate untimed fixture: materialize the changed branch_head_vid and verify that
    # independently derived changed-head visibility is preserved across commit, merge, delete_branch, and delete_history!
    ix_chk, gp_chk, g_gid_chk, _, _, _ = RC.build_graph_cpp(X, base_gids, M=16, efC=128, threads=threads)
    L.l3_hnsw_free(ix_chk)
    meta_chk = B2.build_adaptive_meta(base_vers_names, {sv: [] for sv in base_vers_names}, vers, g_gid_chk, force_mode="dense")
    v2slot_chk = np.array([meta_chk["slot_map"][sv] for sv in base_vers_names], dtype=np.int32)
    ss_chk = L.espalier_serving_create(gp_chk, ctypes.c_void_p(meta_chk["vis_ptr"]), v2slot_chk.ctypes.data_as(c_i32), len(v2slot_chk))
    meta_chk["vis_ptr"] = 0
    try:
        parent_vid = n_base_vers - 1
        branch_vid = n_base_vers
        commit_vid = n_base_vers + 1
        merged_vid = n_base_vers + 2
        branch_head_vid = n_base_vers + 3
        _ = time_op_branch_create(L, ss_chk, branch_vid, parent_vid)
        L.espalier_serving_branch_set_delta(
            ss_chk, branch_vid,
            merge_add_gids.ctypes.data_as(c_i32) if len(merge_add_gids) else None, len(merge_add_gids),
            merge_del_gids.ctypes.data_as(c_i32) if len(merge_del_gids) else None, len(merge_del_gids),
        )
        _, _ = time_op_commit(L, ss_chk, X, branch_vid, branch_head_vid, merge_del_gids, merge_add_gids, threads)
        vis_bh_pre = get_serving_visible_gids(L, ss_chk, branch_head_vid)
        assert vis_bh_pre is not None and np.array_equal(vis_bh_pre, exp_br_arr), \
            "Untimed fixture: changed branch_head view mismatch before merge!"
        _, _ = time_op_commit(L, ss_chk, X, parent_vid, commit_vid, commit_del_gids, commit_add_gids, threads)
        vis_bh_after_commit = get_serving_visible_gids(L, ss_chk, branch_head_vid)
        assert vis_bh_after_commit is not None and np.array_equal(vis_bh_after_commit, exp_br_arr), \
            "Untimed fixture: commit corrupted changed branch_head view!"
        _, _ = time_op_merge(L, ss_chk, branch_vid, commit_vid, merged_vid, X, threads)
        vis_mg_chk = get_serving_visible_gids(L, ss_chk, merged_vid)
        assert vis_mg_chk is not None and np.array_equal(vis_mg_chk, exp_mg_arr), \
            "Untimed fixture: merge visibility mismatch!"
        vis_br_post_chk = get_serving_visible_gids(L, ss_chk, branch_vid)
        assert vis_br_post_chk is not None and np.array_equal(vis_br_post_chk, vers[parent_v]), \
            "Untimed fixture: merge corrupted branch_vid base view!"
        vis_bh_post_merge = get_serving_visible_gids(L, ss_chk, branch_head_vid)
        assert vis_bh_post_merge is not None and np.array_equal(vis_bh_post_merge, exp_br_arr), \
            "Untimed fixture: merge corrupted independently derived changed branch_head view!"
        _ = time_op_delete_branch(L, ss_chk, branch_vid)
        vis_bh_after_delbr = get_serving_visible_gids(L, ss_chk, branch_head_vid)
        assert vis_bh_after_delbr is not None and np.array_equal(vis_bh_after_delbr, exp_br_arr), \
            "Untimed fixture: delete_branch corrupted changed branch_head view!"
        del_vids_chk = np.arange(n_del_vers, dtype=np.int32)
        _ = time_op_delete_history(
            L, ss_chk, del_vids_chk, X, Q_reader, commit_vid, 64, max(1, threads - 1),
        )
        vis_bh_after_dh = get_serving_visible_gids(L, ss_chk, branch_head_vid)
        assert vis_bh_after_dh is not None and np.array_equal(vis_bh_after_dh, exp_br_arr), \
            "Untimed fixture: delete_history corrupted changed branch_head view!"
    finally:
        L.espalier_serving_free(ss_chk)

    def stat(xs):
        return {
            "med_s": round(float(np.median(xs)), 6),
            "max_s": round(float(max(xs)), 6),
            "reps_s": [round(float(x), 6) for x in xs],
        }

    return {
        "scope": scope["name"], "dim": dim, "threads": threads,
        "concurrency_model": "single_writer_concurrent_readers",
        "single_writer_epoch_guard": True,
        "merge_op_semantics": "pending_delta_merge",
        "branch_live_state_preserved_through_merge": True,
        "branch_head_view_verified_before_and_after_merge": True,
        "changed_head_check_on_separate_untimed_fixture": True,
        "merge_graph_growth_verified": True,
        "merge_graph_growth_nodes": int(merge_growth_nodes_reps[0]) if merge_growth_nodes_reps else 0,
        "merge_graph_growth_reps": [int(x) for x in merge_growth_nodes_reps],
        "base_n": int(len(base_gids)),
        "base_n_vers": int(n_base_vers),
        "commit_n_adds": int(len(commit_add_gids)),
        "commit_n_novel_adds": int(len(commit_novel)),
        "commit_n_rebirth_adds": int(len(commit_rebirths)),
        "commit_n_dels": int(len(commit_del_gids)),
        "merge_delta_source": br_source_desc,
        "merge_n_branch_adds": int(len(merge_add_gids)),
        "merge_n_distinct_novel_adds": int(len(merge_distinct_novel)),
        "merge_n_branch_dels": int(len(merge_del_gids)),
        "delete_history_n_del_vers": int(n_del_vers),
        "delete_history_n_surv_nodes": int(last_surv_nodes),
        "post_op_visibility_assertions_passed": True,
        "branch_create": stat(br_create_s),
        "commit": dict(stat(commit_s), dist_comps_med=int(np.median(commit_dcs))),
        "merge": dict(stat(merge_s), dist_comps_med=int(np.median(merge_dcs))),
        "delete_branch_fg": stat(del_br_fg_s),
        "delete_branch_inplace_5pct_bg": stat(del_br_repair_s),
        "delete_history_fg": stat(del_hist_fg_s),
        "delete_history_shadow_async_bg": stat(del_hist_bg_s),
        "delete_history_atomic_swap": stat(del_hist_swap_s),
        "delete_history_concurrent_reader_queries_med": int(np.median(del_hist_reader_q)),
        "delete_history_concurrent_reader_queries_reps": [int(x) for x in del_hist_reader_q],
    }


# ----------------------------------------------------------------------------
# Subpart 2: True Online Stream (Graph*-Only LiveOnlineManager, Exact Byte Cap, Paired Timing)
# ----------------------------------------------------------------------------
def run_r4_online_stream(scope: dict, data_root: str, splits_dir: str,
                         beta: float = 0.20, threads: int = 32, max_steps: int = 0,
                         online_policy: str = "original") -> dict:
    L = B2.lib()
    X, vers, order = scope["X"], scope["vers"], scope["order"]
    if X.dtype != np.float32 or not X.flags["C_CONTIGUOUS"]:
        X = np.ascontiguousarray(X, dtype=np.float32)
        scope["X"] = X
    dim = int(scope["dim"])
    if "spine" in scope and "branches_of" in scope:
        spine, branches_of = scope["spine"], scope["branches_of"]
    else:
        spine, branches_of, _ = BS.decompose_dag(scope["name"], order, vers)

    if max_steps > 0 and max_steps < len(spine):
        spine = spine[:max_steps]
    n_sp = len(spine)

    # Measure empirical graph_bytes_per_node on spine[0] to seed LiveOnlineManager
    ix0, gp0, _, gparts0, _, _ = RC.build_graph_cpp(X, vers[spine[0]], threads=threads)
    L.l3_hnsw_free(ix0)
    L.l3_graph_free(gp0)
    gpn0 = gparts0["graph_bytes"] / max(1, len(vers[spine[0]]))
    s_cut = 0.72 if dim == 384 else 0.85

    mgr = RC.LiveOnlineManager(
        X, dim, beta=beta, s_cut=s_cut, alpha=0.85,
        coalesce_policy="min_penalty", threads=threads,
        graph_bytes_per_node_est=gpn0, online_policy=online_policy,
    )

    n_ck = min(6, max(1, n_sp - 1))
    ck_steps = sorted(set(np.linspace(max(1, n_sp // max(2, n_ck)), n_sp - 1, n_ck).round().astype(int).tolist()))
    is_w1a_dag = scope["name"].startswith("w1a_dag:")
    has_branches = is_w1a_dag or any(len(branches_of.get(sv, [])) > 0 for sv in spine)
    pending_delete_branches: list[tuple[int, str]] = []
    ck_rows = []

    gt_cache_root = RC.gt_cache_dir_R(data_root)

    premerge_events = []
    split_events = []
    if mgr.delta_enabled:
        mgr.split_observer = split_events.append
    if online_policy in ("premerge", "latency", "reclaim", "delta"):
        # Trace outside serving state. The manager never reads recorded outcomes.
        mgr.premerge_observer = lambda event: premerge_events.append(dict(step=step+1, **event))
    try:
        for step, sv in enumerate(spine):
            mgr.append_spine(sv, vers[sv])
            # Replay branches on BOTH W1a (rollouts + deletions) AND W2 (stable/Android branches)!
            if has_branches:
                brs = branches_of.get(sv, [])
                for bi, bv in enumerate(brs):
                    mgr.add_branch(bv, sv, vers[bv])
                    if is_w1a_dag and (bi % 4 != 0):
                        pending_delete_branches.append((step + 2, bv))
                if is_w1a_dag and pending_delete_branches:
                    still = []
                    for del_step, bv in pending_delete_branches:
                        if step >= del_step:
                            mgr.delete_branch(bv)
                        else:
                            still.append((del_step, bv))
                    pending_delete_branches = still

            if step in ck_steps:
                prefix_sp = spine[: step + 1]
                active_set = set(mgr.ver_to_seg.keys())
                eval_sp = DL.deterministic_stride(prefix_sp, min(6, len(prefix_sp)))
                active_brs = sorted([v for v in active_set if v not in set(prefix_sp)])
                eval_vs = eval_sp + (DL.deterministic_stride(active_brs, min(4, len(active_brs))) if active_brs else [])

                qsplits = RC.get_or_create_qsplits(splits_dir, scope, eval_vs)
                gts_full = RC.load_or_compute_gts(scope, eval_vs, gt_cache_root)

                # EXACT SAME active union denominator for online, offline, AND event gate
                prefix_u = mgr.active_union_array()
                # Canonical realization shared with the manager's decisions and peak samples
                u_ref, u_gbytes = mgr.canonical_union_denom(prefix_u)
                u_gpn = u_gbytes / max(1, len(prefix_u))
                cap_b = RC.budget_cap_bytes(1.0 + beta, u_ref)

                # 1. Online A_full over ACTUAL RETAINED vector population & ACTUAL serving state
                mgr.sync_all_for_query()
                ret_u = mgr.retained_union_array()
                on_af = mgr.current_afull()
                on_mem_ratio = round(on_af["total_bytes"] / max(1, u_ref), 6)

                # 2. Offline Espalier-WDP on the EXACT SAME active versions & budget (1 + beta)
                prefix_br = {s: [b for b in branches_of.get(s, []) if b in active_set] for s in prefix_sp}
                bi_p = B2.compute_branch_inclusive_inputs(prefix_sp, prefix_br, vers)

                def _build_offline_spans(spans):
                    seg_u, r_sp, r_br, v2s = RC.route_versions_to_spans(spans, prefix_sp, prefix_br, vers)
                    built, gp_l, vis_l = [], [], []
                    for s_i, ug in enumerate(seg_u):
                        ix, gp, g_gid, _, _, _ = RC.build_graph_cpp(X, ug, threads=threads)
                        L.l3_hnsw_free(ix)
                        meta = B2.build_adaptive_meta(r_sp[s_i], r_br[s_i], vers, g_gid)
                        built.append((gp, meta, len(ug)))
                        gp_l.append(gp)
                        vis_l.append(int(meta["total_meta_bytes"]))
                    n_tot_v = len(active_set)
                    rt_b = B2.routing_table_bytes(n_tot_v, multi_version=(n_tot_v > 1))
                    af = B2.account_afull_cpp(len(prefix_u), dim, 4, gp_l, vis_l, routing_bytes=rt_b)
                    af["ratio"] = round(af["total_bytes"] / max(1, u_ref), 6)
                    return {
                        "built": built, "v2s": v2s, "afull": af,
                        "total_bytes": int(af["total_bytes"]), "mem_ratio": af["ratio"],
                        "n_segs": len(spans), "seg_spans": spans,
                    }

                # Find tightest feasible offline Espalier-WDP partition within exact cap_b
                def _eval_and_keep(spans):
                    return _build_offline_spans(spans)

                # Solve via RC.solve_within_afull_budget (remember to free discarded intermediate builds)
                built_to_free = []
                def _tracked_eval(spans):
                    res = _build_offline_spans(spans)
                    built_to_free.append(res["built"])
                    return res

                off_ev = RC.solve_within_afull_budget(
                    lambda cmax: B2.solve_weighted_dp_grp_cpp(bi_p, cmax, alpha=0.85),
                    1.0 + beta, len(prefix_u), len(prefix_u) * dim * 4, u_gbytes, u_gpn, u_ref,
                    prefix_sp, prefix_br, vers, lambda sol: _tracked_eval(sol["segs"]),
                )
                # Free any earlier rejected offline builds
                for bl in built_to_free:
                    if bl is not off_ev["built"]:
                        for gp, meta, _ in bl:
                            L.l3_graph_free(gp)
                            B2.free_meta(meta)

                # Calibrate offline ef on Q_cal and evaluate recall on Q_test
                off_built = off_ev["built"]
                off_v2s = off_ev["v2s"]
                off_efs, off_per = {}, {}
                try:
                    for v in eval_vs:
                        s_i = off_v2s[v]
                        gp_o, meta_o, n_uo = off_built[s_i]
                        Q_cal, Q_test, gt_cal, gt_test = RC.get_version_queries_and_gt(scope, v, qsplits[v], gts_full[v])
                        nq_c, nq_t = len(Q_cal), len(Q_test)
                        oi_c = np.empty((nq_c, 10), dtype=np.int32); od_c = np.empty((nq_c, 10), dtype=np.float32)
                        nd_c = np.empty(nq_c, dtype=np.uint64); qs_c = np.empty(nq_c, dtype=np.float64)
                        ef_o, rc_o, miss_o = RC.calibrate_ef_grid(
                            lambda e: (RC.run_segment_search_once(gp_o, X, Q_cal, meta_o, v, e, 10, oi_c, od_c, nd_c, qs_c, 1),
                                       RC.recall_at_k(oi_c, gt_cal, 10))[1],
                            target=0.95,
                        )
                        oi_t = np.empty((nq_t, 10), dtype=np.int32); od_t = np.empty((nq_t, 10), dtype=np.float32)
                        nd_t = np.empty(nq_t, dtype=np.uint64); qs_t = np.empty(nq_t, dtype=np.float64)
                        RC.run_segment_search_once(gp_o, X, Q_test, meta_o, v, ef_o, 10, oi_t, od_t, nd_t, qs_t, 1)
                        rt_o = RC.recall_at_k(oi_t, gt_test, 10)
                        off_efs[v] = ef_o
                        off_per[v] = {
                            "ef": int(ef_o), "recall_cal": round(rc_o, 5), "recall_test": round(rt_o, 5),
                            "miss": bool(miss_o), "ndist_med": float(np.median(nd_t)),
                            "seg_idx": int(s_i), "seg_share": round(len(vers[v]) / max(1, n_uo), 5),
                            "meta_mode": meta_o["mode"],
                        }

                    # Balanced paired timing of online live segments vs offline optimal segments!
                    on_per, off_paired = mgr.eval_live_versions_paired(
                        eval_vs, scope, qsplits, gts_full,
                        offline_segs=off_built, offline_v2s=off_v2s, offline_efs=off_efs,
                        target=0.95,
                    )
                    for v in eval_vs:
                        off_per[v]["ms_med"] = off_paired[v]["ms_med"]
                        off_per[v]["ms_reps"] = off_paired[v]["ms_reps"]
                finally:
                    for gp, meta, _ in off_built:
                        L.l3_graph_free(gp)
                        B2.free_meta(meta)

                ratios = [off_paired[v]["on_over_off_med"] for v in eval_vs]
                qual_vs = [v for v in eval_vs if (not on_per[v]["miss"]) and (not off_per[v]["miss"])]
                qual_ratios = [off_paired[v]["on_over_off_med"] for v in qual_vs]
                raw_qual_med = float(np.median(qual_ratios)) if qual_ratios else None
                raw_qual_max = float(max(qual_ratios)) if qual_ratios else None
                ck_lat_pass = bool(
                    raw_qual_med is not None
                    and len(qual_vs) == len(eval_vs)
                    and raw_qual_med <= 1.15
                )
                ck_rows.append({
                    "step": int(step + 1),
                    "n_prefix_spine": len(prefix_sp),
                    "n_active_vers": len(active_set),
                    "n_active_union_vecs": int(len(prefix_u)),
                    "n_retained_union_vecs": int(len(ret_u)),
                    "n_eval_vers": len(eval_vs),
                    "eval_vers": list(eval_vs),
                    "n_qualified_both": len(qual_vs),
                    "budget": round(1.0 + beta, 3),
                    "exact_cap_bytes": int(cap_b),
                    "online_segs": len(mgr.segs),
                    "online_afull": on_af,
                    "online_mem_ratio": on_mem_ratio,
                    "online_within_exact_cap": bool(on_af["total_bytes"] <= cap_b),
                    "offline_segs": off_ev["n_segs"],
                    "offline_mem_ratio": off_ev["mem_ratio"],
                    "offline_within_exact_cap": bool(off_ev["total_bytes"] <= cap_b),
                    "both_arms_within_exact_cap": bool(on_af["total_bytes"] <= cap_b and off_ev["total_bytes"] <= cap_b),
                    "online_vs_offline_med_ratio": round(float(np.median(ratios)), 4),
                    "online_vs_offline_p95_ratio": round(RC.p95_linear(ratios), 4),
                    "online_vs_offline_max_ratio": round(float(max(ratios)), 4),
                    "qualified_online_vs_offline_med_ratio_raw": raw_qual_med,
                    "qualified_online_vs_offline_med_ratio": round(raw_qual_med, 4) if raw_qual_med is not None else None,
                    "qualified_online_vs_offline_max_ratio": round(raw_qual_max, 4) if raw_qual_max is not None else None,
                    "latency_check_passed": ck_lat_pass,
                    "n_cuts": mgr.n_cuts,
                    "n_promotions": mgr.n_promotions,
                    "n_coalesces": mgr.n_coalesces,
                    "n_branch_deletes": mgr.n_branch_deletes,
                    "n_vis_publications": mgr.n_vis_publications,
                    "n_routing_publications": mgr.n_routing_publications,
                    "cum_nodes_inserted": mgr.cum_nodes_inserted,
                    "seg_nodes_inserted": mgr.seg_nodes_inserted,
                    "decision_denom_nodes": mgr.decision_denom_nodes,
                    "decision_denom_builds": mgr.decision_denom_builds,
                    "cum_dist_comps": mgr.cum_dist_comps,
                    "cum_maint_s": round(mgr.cum_maint_s, 3),
                    "cum_vis_s": round(mgr.cum_vis_s, 3),
                    "online_per": on_per,
                    "offline_per": off_per,
                })
                print(f"  [R4-ON] {scope['name']} ck={step+1}/{n_sp} active_v={len(active_set)} on_segs={len(mgr.segs)} "
                      f"cuts={mgr.n_cuts} coals={mgr.n_coalesces} on_mem={on_mem_ratio:.4f}x off_mem={off_ev['mem_ratio']:.4f}x "
                      f"on/off med={np.median(ratios):.3f}x max={max(ratios):.3f}x", flush=True)

        # Finalize exact active-union HNSW denominators for reported whole-stream peaks
        mgr.finalize_exact_peaks()
        steady_pk_exact = float(mgr.steady_peak_afull_ratio)
        op_pk_exact = float(mgr.op_peak_afull_ratio)
        max_ck_on_mem = max((float(ck["online_mem_ratio"]) for ck in ck_rows), default=1.0)
        assert steady_pk_exact + 1e-4 >= max_ck_on_mem, (
            f"Population/peak inconsistency: steady_peak={steady_pk_exact:.6f} < max_ck_on_mem={max_ck_on_mem:.6f}"
        )
        assert op_pk_exact + 1e-9 >= steady_pk_exact, (
            f"Peak ordering violated: op_peak={op_pk_exact:.6f} < steady_peak={steady_pk_exact:.6f}"
        )
    finally:
        mgr.close()

    # ANY confirmed transient OR steady breach fails r4_cap_check_passed & r4_online_pass!
    # BOTH online and offline checkpoint arms must fit cap before a same-budget latency pass!
    all_ck_in_cap = all(ck["online_within_exact_cap"] for ck in ck_rows)
    all_ck_off_in_cap = all(ck["offline_within_exact_cap"] for ck in ck_rows)
    cap_check_passed = bool(
        all_ck_in_cap
        and (not mgr.cap_ever_exceeded_steady)
        and (not mgr.cap_ever_exceeded_during_op)
    )
    lat_check_passed = bool(
        all_ck_in_cap
        and all_ck_off_in_cap
        and all(
            (ck.get("qualified_online_vs_offline_med_ratio_raw") is not None
             and ck["n_qualified_both"] == ck["n_eval_vers"]
             and float(ck["qualified_online_vs_offline_med_ratio_raw"]) <= 1.15)
            for ck in ck_rows
        )
    )
    return {
        "scope": scope["name"], "dim": dim, "beta": beta,
        "max_steps": int(max_steps),
        "online_policy": online_policy,
        "n_repairs": mgr.n_repairs,
        **({"split_events": split_events} if mgr.delta_enabled else {}),
        "repair_nodes": mgr.repair_nodes,
        "n_reclaims": mgr.n_reclaims,
        **({"prune_count": mgr.prune_count, "pruned_nodes": mgr.pruned_nodes,
            "prune_wall_s": mgr.prune_wall_s} if mgr.reclaim_enabled else {}),
        **({"premerge_events": premerge_events} if online_policy in ("premerge", "latency", "reclaim", "delta") else {}),
        "repair_wall_s": mgr.repair_wall_s,
        "n_steps_replayed": int(n_sp),
        "replayed_branches": bool(has_branches),
        "event_gate_population": "active_union_denom_retained_vecs_numer",
        "peak_denominator_mode": "exact_active_union_hnsw",
        "steady_peak_afull_ratio": round(steady_pk_exact, 5),
        "op_peak_afull_ratio": round(op_pk_exact, 5),
        "op_peak_afull_bytes": int(mgr.op_peak_afull_bytes),
        "cap_ever_exceeded_steady": bool(mgr.cap_ever_exceeded_steady),
        "cap_ever_exceeded_during_op": bool(mgr.cap_ever_exceeded_during_op),
        "exact_bound_resolutions": int(mgr.exact_bound_resolutions),
        "decision_denom_builds": int(mgr.decision_denom_builds),
        "observer_initiated_denom_builds": int(mgr.measure_only_denom_builds),
        "denom_builds_never_charged_to_decisions": int(len(mgr._denom_canon) - len(mgr._denom_decision_charged & set(mgr._denom_canon))),
        "confirmed_steady_breaches": int(mgr.confirmed_steady_breaches),
        "confirmed_op_breaches": int(mgr.confirmed_op_breaches),
        "all_checkpoints_within_exact_cap": bool(all_ck_in_cap),
        "all_checkpoints_offline_within_exact_cap": bool(all_ck_off_in_cap),
        "r4_cap_check_passed": cap_check_passed,
        "r4_latency_check_passed": bool(lat_check_passed),
        "r4_online_pass": bool(cap_check_passed and lat_check_passed),
        "checkpoints": ck_rows,
    }


# ----------------------------------------------------------------------------
# Subpart 3: Coalesce Policies (min_penalty / fifo / random at beta 0.08/0.12/0.20)
# ----------------------------------------------------------------------------
def run_r4_coalesce(scope: dict, data_root: str, splits_dir: str,
                    threads: int = 32, max_steps: int = 0) -> dict:
    L = B2.lib()
    X, vers, order, samp = scope["X"], scope["vers"], scope["order"], scope["samp"]
    if X.dtype != np.float32 or not X.flags["C_CONTIGUOUS"]:
        X = np.ascontiguousarray(X, dtype=np.float32)
        scope["X"] = X
    dim = int(scope["dim"])
    if "spine" in scope and "branches_of" in scope:
        spine, branches_of = scope["spine"], scope["branches_of"]
    else:
        spine, branches_of, _ = BS.decompose_dag(scope["name"], order, vers)
    if max_steps > 0 and max_steps < len(spine):
        spine = spine[:max_steps]
    has_branches = any(len(branches_of.get(sv, [])) > 0 for sv in spine)
    active_all = list(spine) + ([b for sv in spine for b in branches_of.get(sv, [])] if has_branches else [])
    active_set = set(active_all)
    eval_vs = [v for v in samp if v in active_set]
    if not eval_vs:
        eval_vs = DL.deterministic_stride(spine, min(8, len(spine)))
    qsplits = RC.get_or_create_qsplits(splits_dir, scope, eval_vs)
    gts_full = RC.load_or_compute_gts(scope, eval_vs, RC.gt_cache_dir_R(data_root))

    u_all = np.unique(np.concatenate([vers[v] for v in active_all])).astype(np.int32)
    ix_u, gp_u, _, _, _, _ = RC.build_graph_cpp(X, u_all, threads=threads)
    L.l3_hnsw_free(ix_u)
    u_af = B2.account_afull_cpp(len(u_all), dim, 4, [gp_u], [0])
    L.l3_graph_free(gp_u)
    u_ref = int(u_af["total_bytes"])
    gpn = u_af["graph_bytes"] / max(1, len(u_all))

    res = {}
    for beta in [0.08, 0.12, 0.20]:
        res[f"{beta:.2f}"] = {}
        for pol in ["min_penalty", "fifo", "random"]:
            mgr = RC.LiveOnlineManager(
                X, dim, beta=beta, s_cut=0.78,
                coalesce_policy=pol, threads=threads, seed=42,
                graph_bytes_per_node_est=gpn,
            )
            try:
                for sv in spine:
                    mgr.append_spine(sv, vers[sv])
                    if has_branches:
                        for bv in branches_of.get(sv, []):
                            mgr.add_branch(bv, sv, vers[bv])
                mgr.sync_all_for_query()
                af = mgr.current_afull()
                per, _ = mgr.eval_live_versions_paired(eval_vs, scope, qsplits, gts_full, target=0.95)
                summ = RC.summarize_per_version(per)
                res[f"{beta:.2f}"][pol] = {
                    "n_segs": len(mgr.segs),
                    "mem_ratio": round(af["total_bytes"] / max(1, u_ref), 6),
                    "afull": af,
                    "n_cuts": mgr.n_cuts,
                    "n_coalesces": mgr.n_coalesces,
                    "steady_peak_afull_ratio": round(mgr.steady_peak_afull_ratio, 5),
                    "op_peak_afull_ratio": round(mgr.op_peak_afull_ratio, 5),
                    "cap_ever_exceeded_steady": bool(mgr.cap_ever_exceeded_steady),
                    "cap_ever_exceeded_during_op": bool(mgr.cap_ever_exceeded_during_op),
                    "cum_nodes_inserted": mgr.cum_nodes_inserted,
                    "cum_maint_s": round(mgr.cum_maint_s, 3),
                    "cum_vis_s": round(mgr.cum_vis_s, 3),
                    "summary": summ,
                    "per": per,
                }
                print(f"  [R4-COAL] {scope['name']} beta={beta:.2f} pol={pol:11s} segs={len(mgr.segs):2d} "
                      f"coals={mgr.n_coalesces:3d} mem={af['total_bytes']/u_ref:.4f}x "
                      f"op_pk={mgr.op_peak_afull_ratio:.4f}x ms_med={summ['ms_med']:.4f}", flush=True)
            finally:
                mgr.close()
    return {"scope": scope["name"], "dim": dim, "replayed_branches": bool(has_branches), "coalesce": res}


# ----------------------------------------------------------------------------
# Subpart 4: Shadow GC (W2 31% Deletion; Common Ascending Grid + Cloned gp_pre + Paired Timing)
# ----------------------------------------------------------------------------
def _build_single_version_bitmap(ver_gids: np.ndarray, g_gid: np.ndarray) -> np.ndarray:
    g2l = {int(g): i for i, g in enumerate(g_gid.tolist())}
    words = (len(g_gid) + 63) // 64
    bm = np.zeros(words, dtype=np.uint64)
    lids = np.fromiter((g2l[int(g)] for g in ver_gids.tolist() if int(g) in g2l), dtype=np.int32)
    if len(lids):
        np.bitwise_or.at(bm, lids >> 6, np.uint64(1) << (lids & 63).astype(np.uint64))
    return bm


def _measure_gc_reference(X, survivors, threads):
    """The denominator keeps canonical construction settings even for a costlier shadow."""
    index, graph, gids, _, seconds, distances = RC.build_graph_cpp(
        X, survivors, M=16, efC=128, threads=threads)
    try:
        assert np.array_equal(np.sort(gids), survivors)
        return dict(efC=128, nodes=len(gids), graph_bytes=int(B2.lib().l3_graph_bytes(graph)),
                    build_s=seconds, build_distances=distances)
    finally:
        B2.lib().l3_hnsw_free(index)
        B2.lib().l3_graph_free(graph)


def _recheck_gc_ef(ss, vid, ef, X, queries, gt, visible):
    """Untimed audit on the already published object, with a historical ef."""
    oi = np.empty((len(queries), 10), dtype=np.int32)
    od = np.empty_like(oi, dtype=np.float32)
    nd, qs = np.empty(len(queries), np.uint64), np.empty(len(queries), np.float64)
    B2.lib().espalier_serving_search_vid(
        ss, X.ctypes.data_as(c_f), vid, queries.ctypes.data_as(c_f), len(queries),
        ef, 10, 1, oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
        nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d))
    assert np.isin(oi, visible).all()
    return oi.tolist(), dict(ef=ef, recall_test=RC.recall_at_k(oi, gt))


def run_r4_shadow_gc(S: dict, data_root: str, splits_dir: str, threads: int = 32,
                     preserve_ef: bool = False, shadow_target: float = 0.95,
                     share_floor: bool = False, shadow_efc: int = 128,
                     audit_efs: dict | None = None, iso: bool = False) -> dict:
    if share_floor and (not preserve_ef or shadow_target != 0.955 or not __debug__):
        raise ValueError("Share calibration requires serving ef, target 0.955 and verification enabled")
    if iso and (share_floor or preserve_ef or shadow_target != 0.95 or shadow_efc != 256
                or audit_efs is not None or not __debug__):
        raise ValueError("Equal-recall GC uses its own rule at 0.950, efC 256 and verification enabled")
    if (shadow_efc != 128 or audit_efs is not None) and not (share_floor or iso):
        raise ValueError("The alternative background build requires share calibration")
    detailed = share_floor or iso
    paired, evidence = {}, {}
    L = B2.lib()
    X, Q, vers, order = S["X"], S["Q"], S["vers"], S["order"]
    if X.dtype != np.float32 or not X.flags["C_CONTIGUOUS"]:
        X = np.ascontiguousarray(X, dtype=np.float32)
    Q = np.ascontiguousarray(Q, dtype=np.float32)
    spine, branches_of, _ = BS.decompose_dag("w2", order, vers)
    all_cores = sorted(os.sched_getaffinity(0))

    seg_sp = spine[:29]  # mainline 3.0..4.8 -> delete oldest 14 (~31% dead)
    seg_vers = list(seg_sp) + [b for sv in seg_sp for b in branches_of.get(sv, [])]
    del_sp = set(seg_sp[:14])
    del_vers = {v for v in seg_vers if v in del_sp or any(v in branches_of.get(d, []) for d in del_sp)}
    surv_vers = [v for v in seg_vers if v not in del_vers]
    surv_sp = [sv for sv in seg_sp if sv not in del_sp]
    eval_vers = ["3.14", "3.18", "4.2", "4.7"]

    u_before = np.unique(np.concatenate([vers[v] for v in seg_vers])).astype(np.int32)
    u_after = np.unique(np.concatenate([vers[v] for v in surv_vers])).astype(np.int32)
    dead_gids = set(np.setdiff1d(u_before, u_after).tolist())

    qsplits = RC.get_or_create_qsplits(splits_dir, S, eval_vers)
    gts_full = RC.load_or_compute_gts(S, eval_vers, RC.gt_cache_dir_R(data_root))

    def cal_on_qcal(gp, meta, v, target=0.95):
        Q_cal, _, gt_cal, _ = RC.get_version_queries_and_gt(S, v, qsplits[v], gts_full[v])
        nq = len(Q_cal)
        oi = np.empty((nq, 10), dtype=np.int32); od = np.empty((nq, 10), dtype=np.float32)
        nd = np.empty(nq, dtype=np.uint64); qs = np.empty(nq, dtype=np.float64)
        t0 = time.perf_counter()
        ef, rec, miss = RC.calibrate_ef_grid(
            lambda e: (RC.run_segment_search_once(gp, X, Q_cal, meta, v, e, 10, oi, od, nd, qs, threads),
                       RC.recall_at_k(oi, gt_cal, 10))[1],
            target=target,
        )
        return ef, rec, miss, (time.perf_counter() - t0) * 1e3

    def eval_paired_vs_pre(gp_arm, meta_arm, gp_ref, meta_ref, v, ef_arm, ef_ref):
        _, Q_test, _, gt_test = RC.get_version_queries_and_gt(S, v, qsplits[v], gts_full[v])
        nq = len(Q_test)
        oi_a = np.empty((nq, 10), dtype=np.int32); od_a = np.empty((nq, 10), dtype=np.float32)
        nd_a = np.empty(nq, dtype=np.uint64); qs_a = np.empty(nq, dtype=np.float64)
        oi_r = np.empty((nq, 10), dtype=np.int32); od_r = np.empty((nq, 10), dtype=np.float32)
        nd_r = np.empty(nq, dtype=np.uint64); qs_r = np.empty(nq, dtype=np.float64)
        os.sched_setaffinity(0, {all_cores[0]})
        try:
            RC.run_segment_search_once(gp_arm, X, Q_test, meta_arm, v, ef_arm, 10, oi_a, od_a, nd_a, qs_a, 1)
            rec = RC.recall_at_k(oi_a, gt_test, 10)
            nd_m = float(np.median(nd_a))
            if gp_ref is None:
                reps_a = [RC.time_loop_ms(
                    lambda: RC.run_segment_search_once(gp_arm, X, Q_test, meta_arm, v, ef_arm, 10, oi_a, od_a, nd_a, qs_a, 1),
                    nq,
                ) for _ in range(RC.REPS)]
                return rec, float(np.median(reps_a)), nd_m, 1.0
            reps_a, reps_r, rat = RC.paired_time_arm_vs_ref(
                lambda: RC.run_segment_search_once(gp_arm, X, Q_test, meta_arm, v, ef_arm, 10, oi_a, od_a, nd_a, qs_a, 1),
                lambda: RC.run_segment_search_once(gp_ref, X, Q_test, meta_ref, v, ef_ref, 10, oi_r, od_r, nd_r, qs_r, 1),
                nq,
            )
        finally:
            os.sched_setaffinity(0, set(all_cores))
        return rec, float(np.median(reps_a)), nd_m, float(np.median(rat))

    def eval_serving_paired_vs_pre(ss_obj, vid: int, gp_ref, meta_ref, v: str, ef_override: int, ef_ref: int):
        """Evaluate the ACTUAL atomically published ServingSeg (`ss_obj`) via espalier_serving_search_vid on Q_test!"""
        _, Q_test, _, gt_test = RC.get_version_queries_and_gt(S, v, qsplits[v], gts_full[v])
        nq = len(Q_test)
        oi_a = np.empty((nq, 10), dtype=np.int32); od_a = np.empty((nq, 10), dtype=np.float32)
        nd_a = np.empty(nq, dtype=np.uint64); qs_a = np.empty(nq, dtype=np.float64)
        oi_r = np.empty((nq, 10), dtype=np.int32); od_r = np.empty((nq, 10), dtype=np.float32)
        nd_r = np.empty(nq, dtype=np.uint64); qs_r = np.empty(nq, dtype=np.float64)
        def run_ss():
            L.espalier_serving_search_vid(
                ss_obj, X.ctypes.data_as(c_f), int(vid), Q_test.ctypes.data_as(c_f), nq,
                int(ef_override), 10, 1,
                oi_a.ctypes.data_as(c_i32), od_a.ctypes.data_as(c_f),
                nd_a.ctypes.data_as(c_u64), qs_a.ctypes.data_as(c_d),
            )
        os.sched_setaffinity(0, {all_cores[0]})
        try:
            run_ss()
            # Assert ZERO deleted IDs are returned by the swapped ServingSeg!
            valid_ids = oi_a[oi_a >= 0]
            assert not any(int(g) in dead_gids for g in valid_ids.tolist()), (
                f"Post-swap ServingSeg returned deleted ID on surviving version {v}!"
            )
            rec = RC.recall_at_k(oi_a, gt_test, 10)
            nd_m = float(np.median(nd_a))
            reps_a, reps_r, rat = RC.paired_time_arm_vs_ref(
                run_ss,
                lambda: RC.run_segment_search_once(gp_ref, X, Q_test, meta_ref, v, ef_ref, 10, oi_r, od_r, nd_r, qs_r, 1),
                nq,
            )
        finally:
            os.sched_setaffinity(0, set(all_cores))
        if detailed:
            assert ef_override == 0
            assert np.isin(oi_a, vers[v]).all() and np.isin(oi_r, vers[v]).all()
            assert RC.recall_at_k(oi_a, gt_test) == rec
            paired[v] = dict(pre_ms=reps_r, post_ms=reps_a, ratio=float(np.median(rat)))
            evidence[v] = dict(split=qsplits[v], gt=gts_full[v].tolist(),
                               pre_test=oi_r.tolist(), post_test=oi_a.tolist())
        return rec, float(np.median(reps_a)), nd_m, float(np.median(rat))

    # Build ONE pre-GC graph; keep it intact as the paired reference & clone via l3b_graph_copy
    ix_pre, gp_pre, g_pre, _, pre_build_s, pre_distances = RC.build_graph_cpp(X, u_before, threads=threads)
    L.l3_hnsw_free(ix_pre)
    m_pre = B2.build_adaptive_meta(seg_sp, branches_of, vers, g_pre, force_mode="dense")

    # Clone identical graphs for inplace (mode=1), edge_drop (mode=0), and async ServingSeg BEFORE any mutation!
    cb1, cb2, cb_ss = ctypes.c_longlong(), ctypes.c_longlong(), ctypes.c_longlong()
    gp_inp = None if detailed else L.l3b_graph_copy(gp_pre, ctypes.byref(cb1))
    gp_ed = None if detailed else L.l3b_graph_copy(gp_pre, ctypes.byref(cb2))
    gp_ss = L.l3b_graph_copy(gp_pre, ctypes.byref(cb_ss))

    def cal_iso_on_qcal(gp, meta, v):
        Q_cal, _, gt_cal, _ = RC.get_version_queries_and_gt(S, v, qsplits[v], gts_full[v])
        nq = len(Q_cal)
        oi = np.empty((nq, 10), dtype=np.int32); od = np.empty((nq, 10), dtype=np.float32)
        nd = np.empty(nq, dtype=np.uint64); qs = np.empty(nq, dtype=np.float64)
        return RC.calibrate_ef_iso(
            lambda e: (RC.run_segment_search_once(gp, X, Q_cal, meta, v, e, 10, oi, od, nd, qs, threads),
                       RC.recall_at_k(oi, gt_cal, 10))[1], target=0.95)

    pre_res, iso_seen = {}, {}
    for v in eval_vers:
        if iso:
            ef_c, r_cal, miss_c, iso_seen[v] = cal_iso_on_qcal(gp_pre, m_pre, v)
        else:
            ef_c, r_cal, miss_c, _ = cal_on_qcal(gp_pre, m_pre, v, 0.95)
        r_test, ms_test, nd_test, _ = eval_paired_vs_pre(gp_pre, m_pre, None, None, v, ef_c, ef_c)
        pre_res[v] = {
            "ef": ef_c, "recall_cal": round(r_cal, 5), "recall_test": round(r_test, 5),
            "miss": miss_c, "ms_med": round(ms_test, 5), "ndist_med": nd_test,
            "share": round(len(vers[v]) / len(u_before), 4),
        }
        if detailed:
            pre_res[v].update(recall_cal=r_cal, recall_test=r_test)

    # ONE real async shadow GC on ServingSeg:
    #   - Builds replacement graph in std::thread while concurrent reader queries old ServingSeg
    #   - Builds masks from replacement graph's ACTUAL gid map & rebuilds ver_to_slot from stable vid
    #   - Calibrates THIS exact async replacement on Q_cal (common ascending R_EF_GRID)
    #   - Atomically swaps (gp, vis, ver_to_slot, ver_ef) together
    #   - Then evaluates THAT EXACT published ServingSeg on Q_test via espalier_serving_search_vid!
    m_ss = B2.build_adaptive_meta(seg_sp, branches_of, vers, g_pre, force_mode="dense")
    ver_to_vid = {v: i for i, v in enumerate(seg_vers)}
    v2slot_ss = np.array([m_ss["slot_map"][v] for v in seg_vers], dtype=np.int32)
    ss = L.espalier_serving_create(gp_ss, ctypes.c_void_p(m_ss["vis_ptr"]), v2slot_ss.ctypes.data_as(c_i32), len(v2slot_ss))
    m_ss["vis_ptr"] = 0
    if preserve_ef:
        for v in eval_vers:
            L.espalier_serving_set_ver_ef(ss, ver_to_vid[v], pre_res[v]["ef"])

    del_vids_ss = np.array([ver_to_vid[v] for v in seg_vers if v in del_vers], dtype=np.int32)
    cal_vids_arr = np.array([ver_to_vid[v] for v in eval_vers], dtype=np.int32)
    cal_Q_blocks, cal_gt_blocks, cal_q_off_l = [], [], [0]
    for v in eval_vers:
        qc, _, gtc, _ = RC.get_version_queries_and_gt(S, v, qsplits[v], gts_full[v])
        cal_Q_blocks.append(qc)
        cal_gt_blocks.append(gtc)
        cal_q_off_l.append(cal_q_off_l[-1] + len(qc))
    cal_Q_flat = np.ascontiguousarray(np.vstack(cal_Q_blocks), dtype=np.float32)
    cal_gt_flat = np.ascontiguousarray(np.vstack(cal_gt_blocks), dtype=np.int32)
    cal_q_off = np.asarray(cal_q_off_l, dtype=np.int32)

    reader_vid_ss = ver_to_vid[eval_vers[0]]
    Q_rd = np.ascontiguousarray(Q[: min(64, len(Q))], dtype=np.float32)

    sh_fixed, sh_cal, sh_hint_diag = {}, {}, {}
    share_memory = np.zeros(9, dtype=np.int64) if detailed else None
    try:
        (fg_s, async_bg_s, swap_s, reader_q, surv_n_actual,
         stage_s, cal_efs, cal_recs, cal_mss) = time_op_delete_history(
            L, ss, del_vids_ss, X,
            Q_rd, reader_vid_ss, pre_res[eval_vers[0]]["ef"], max(1, threads - 1),
            cal_vids=cal_vids_arr, cal_Q_flat=cal_Q_flat, cal_gt_flat=cal_gt_flat,
            cal_q_off=cal_q_off, cal_k=10, cal_target=shadow_target,
            share_memory=share_memory, shadow_efc=shadow_efc, policy=2 if iso else 1,
        )
        assert surv_n_actual == len(u_after), f"Shadow GC survivor count mismatch: {surv_n_actual} != {len(u_after)}"
        shadow_build_s = float(stage_s[1])
        shadow_convert_s = float(stage_s[2])
        shadow_meta_s = float(stage_s[3])
        shadow_cal_s = float(stage_s[4])

        # Post-swap serving verification: deleted versions return empty, surviving versions match exact live IDs!
        for dvid in del_vids_ss.tolist() if detailed else del_vids_ss.tolist()[:4]:
            assert int(L.espalier_serving_get_ver_slot(ss, dvid)) == -1
            assert get_serving_visible_gids(L, ss, dvid) is None
            oi_d = np.zeros((2, 10), dtype=np.int32); od_d = np.zeros((2, 10), dtype=np.float32)
            nd_d = np.zeros(2, dtype=np.uint64); qs_d = np.zeros(2, dtype=np.float64)
            L.espalier_serving_search_vid(
                ss, X.ctypes.data_as(c_f), int(dvid), Q_rd[:2].ctypes.data_as(c_f), 2, 64, 10, 1,
                oi_d.ctypes.data_as(c_i32), od_d.ctypes.data_as(c_f), nd_d.ctypes.data_as(c_u64), qs_d.ctypes.data_as(c_d),
            )
            assert np.all(oi_d == -1), f"Deleted version vid={dvid} still served results after shadow swap!"

        gp_pub = L.espalier_serving_graph(ss)
        n_pub = int(L.l3_graph_n(gp_pub))
        g_pub = np.empty(n_pub, dtype=np.int32); d_pub = np.empty(n_pub, dtype=np.uint8)
        L.l3_graph_info(gp_pub, g_pub.ctypes.data_as(c_i32), d_pub.ctypes.data_as(c_u8))
        if detailed:
            assert reader_q > 0 and np.array_equal(np.sort(g_pub), u_after)
            verified = {}
            for v in surv_vers:
                actual = get_serving_visible_gids(L, ss, ver_to_vid[v])
                assert np.array_equal(actual, vers[v]), f"Visibility mismatch for {v}"
                verified[v] = [len(actual), RC.gids_digest(actual)]

        for idx_v, v in enumerate(eval_vers):
            vid = ver_to_vid[v]
            vis_after = get_serving_visible_gids(L, ss, vid)
            assert vis_after is not None and np.array_equal(vis_after, vers[v]), (
                f"Post-swap visible IDs mismatch on surviving version {v}!"
            )
            pub_ef = int(L.espalier_serving_get_ver_ef(ss, vid))
            assert pub_ef == int(cal_efs[idx_v]), f"Published ver_ef mismatch: {pub_ef} != {cal_efs[idx_v]}"

            ef_old = pre_res[v]["ef"]
            if preserve_ef:
                assert pub_ef >= ef_old, f"Shadow GC lowered ef for {v}: {ef_old} -> {pub_ef}"
            s_new = len(vers[v]) / len(u_after)
            # Fixed-ef diagnostic on the SAME published ServingSeg (override ef=ef_old)
            if not detailed:
                r_f, ms_f, _, rat_f = eval_serving_paired_vs_pre(ss, vid, gp_pre, m_pre, v, ef_old, ef_old)
                sh_fixed[v] = {
                    "ef": ef_old, "recall_test": round(r_f, 5), "ms_med": round(ms_f, 5),
                    "vs_pre_ratio": round(rat_f, 4), "share": round(s_new, 4),
                }

            # Registered shadow_calibrated: evaluate the EXACT atomically published ServingSeg + ver_ef (ef_override=0)!
            r_c, ms_c, _, rat_c = eval_serving_paired_vs_pre(ss, vid, gp_pre, m_pre, v, 0, ef_old)
            sh_cal[v] = {
                "ef": pub_ef, "cal_ms": round(float(cal_mss[idx_v]), 2),
                "recall_cal": round(float(cal_recs[idx_v]), 5), "recall_test": round(r_c, 5),
                "miss": bool(cal_recs[idx_v] < shadow_target), "ms_med": round(ms_c, 5),
                "vs_pre_ratio": round(rat_c, 4),
            }
            if detailed:
                if share_floor:
                    floor = L.espalier_gc_share_floor(ef_old, len(u_before), len(u_after))
                    assert pub_ef >= floor
                    sh_cal[v]["ef_floor"] = floor
                sh_cal[v].update(recall_cal=cal_recs[idx_v],
                                 recall_test=r_c, vs_pre_ratio=rat_c, ms_med=ms_c)
                continue

            # Share-hinted heuristic diagnostic on the SAME published graph
            Q_cal, _, gt_cal, _ = RC.get_version_queries_and_gt(S, v, qsplits[v], gts_full[v])
            bm_sh = _build_single_version_bitmap(vers[v], g_pub)
            ef_h = ctypes.c_int(); rec_h = ctypes.c_double(); cal_h_ms = ctypes.c_double()
            L.espalier_calibrate_shadow_ef(
                gp_pub, X.ctypes.data_as(c_f), bm_sh.ctypes.data_as(c_u64),
                Q_cal.ctypes.data_as(c_f), gt_cal.ctypes.data_as(c_i32), len(Q_cal), 10,
                ef_old, pre_res[v]["share"], s_new, 0.95, threads,
                ctypes.byref(ef_h), ctypes.byref(rec_h), ctypes.byref(cal_h_ms),
            )
            sh_hint_diag[v] = {
                "ef_hint_selected": int(ef_h.value), "cal_ms": round(float(cal_h_ms.value), 2),
                "recall_cal": round(float(rec_h.value), 5),
                "matches_ascending": bool(int(ef_h.value) == pub_ef),
            }

        if detailed:
            # Independently replay the chosen calibration values after all timing.
            diagnostics = {}
            for v in eval_vers:
                qc, qt, gt, gt_test = RC.get_version_queries_and_gt(S, v, qsplits[v], gts_full[v])
                oi = np.empty((len(qc), 10), np.int32)
                od = np.empty_like(oi, dtype=np.float32)
                nd, qs = np.empty(len(qc), np.uint64), np.empty(len(qc), np.float64)
                RC.run_segment_search_once(gp_pre, X, qc, m_pre, v, pre_res[v]["ef"],
                                           10, oi, od, nd, qs, threads)
                assert RC.recall_at_k(oi, gt) == pre_res[v]["recall_cal"]
                evidence[v]["pre_cal"] = oi.tolist()
                L.espalier_serving_search_vid(
                    ss, X.ctypes.data_as(c_f), ver_to_vid[v], qc.ctypes.data_as(c_f),
                    len(qc), 0, 10, threads, oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
                    nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d))
                assert RC.recall_at_k(oi, gt) == sh_cal[v]["recall_cal"]
                assert np.isin(oi, vers[v]).all()
                evidence[v]["post_cal"] = oi.tolist()
                if audit_efs is not None:
                    evidence[v]["audit_test"], diagnostics[v] = _recheck_gc_ef(
                        ss, ver_to_vid[v], audit_efs[v], X, qt, gt_test, vers[v])
                    assert L.espalier_serving_get_ver_ef(ss, ver_to_vid[v]) == sh_cal[v]["ef"]
                if iso:
                    # Untimed audit: replay the equal-recall rule on the published object (ef overrides on Q_cal).
                    def post_rec(e, qc=qc, gt=gt, v=v):
                        o = np.empty((len(qc), 10), np.int32)
                        L.espalier_serving_search_vid(
                            ss, X.ctypes.data_as(c_f), ver_to_vid[v], qc.ctypes.data_as(c_f),
                            len(qc), int(e), 10, threads, o.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
                            nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d))
                        assert np.isin(o, vers[v]).all()
                        return RC.recall_at_k(o, gt)
                    a_ef, a_rec, a_miss, a_seen = RC.calibrate_ef_iso(post_rec, target=0.95)
                    assert a_ef == sh_cal[v]["ef"] and a_rec == sh_cal[v]["recall_cal"], (v, a_ef, a_rec)
                    assert L.espalier_serving_get_ver_ef(ss, ver_to_vid[v]) == sh_cal[v]["ef"]
                    band = lambda r: 0.950 <= r <= 0.955
                    pre_res[v]["iso_seen"] = iso_seen[v]
                    sh_cal[v]["iso_seen"] = a_seen
                    sh_cal[v]["audit_reproduced"] = True
                    sh_cal[v]["comparable"] = bool(band(pre_res[v]["recall_cal"]) and band(sh_cal[v]["recall_cal"])
                                                   and not pre_res[v]["miss"] and not a_miss)
            result = {
                "concurrency_model": "single_writer_concurrent_readers",
                "single_writer_epoch_guard": True,
                "evaluated_exact_async_published_object": True,
                "post_swap_serving_verified": True,
                "verified_survivors": verified, "verified_deletions": sorted(del_vers),
                "n_before": len(u_before), "n_after": len(u_after),
                "n_tombstoned_versions": len(del_vids_ss),
                "async_concurrent_reader_queries": reader_q,
                "fg_tombstone_ms": fg_s * 1000, "atomic_swap_ms": swap_s * 1000,
                "async_bg_total_s": async_bg_s, "stage_seconds": stage_s,
                "pre_dual_post_graph_vis_meta_bytes": share_memory.tolist(),
                "shadow_cal_method": "iso" if iso else "share_floor", "shadow_cal_target": shadow_target,
                "shadow_cal_all_ge_095_test": all(sh_cal[v]["recall_test"] >= 0.95 for v in eval_vers),
                "pre_gc": pre_res, "shadow_calibrated": sh_cal,
                "paired": paired, "evidence": evidence,
            }
            if shadow_efc != 128:
                result["pre_build"] = dict(efC=128, build_s=pre_build_s, build_distances=pre_distances)
                result["shadow_build"] = dict(efC=shadow_efc, build_s=shadow_build_s,
                                              build_distances=int(L.espalier_gc_last_build_distances()))
                result["survivor_reference"] = _measure_gc_reference(X, u_after, threads)
            if audit_efs is not None:
                result["audit_efs"] = diagnostics
            return result

        # In-place repair (l3b_gc mode 1) on CLONED gp_inp
        dead_mask = np.array([1 if int(g) in dead_gids else 0 for g in g_pre.tolist()], dtype=np.uint8)
        gc_out = np.zeros(3, dtype=np.int64)
        t0 = time.perf_counter()
        L.l3b_gc(gp_inp, X.ctypes.data_as(c_f), dead_mask.ctypes.data_as(c_u8), 1, threads,
                 gc_out.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
        inplace_s = time.perf_counter() - t0
        inp_fixed, inp_cal = {}, {}
        for v in eval_vers:
            ef_old = pre_res[v]["ef"]
            r_f, ms_f, _, rat_f = eval_paired_vs_pre(gp_inp, m_pre, gp_pre, m_pre, v, ef_old, ef_old)
            inp_fixed[v] = {"ef": ef_old, "recall_test": round(r_f, 5), "ms_med": round(ms_f, 5), "vs_pre_ratio": round(rat_f, 4)}
            ef_c, r_cal, miss_c, cms = cal_on_qcal(gp_inp, m_pre, v, 0.95)
            r_c, ms_c, _, rat_c = eval_paired_vs_pre(gp_inp, m_pre, gp_pre, m_pre, v, ef_c, ef_old)
            inp_cal[v] = {
                "ef": ef_c, "cal_ms": round(cms, 2), "recall_cal": round(r_cal, 5),
                "recall_test": round(r_c, 5), "miss": miss_c, "ms_med": round(ms_c, 5),
                "vs_pre_ratio": round(rat_c, 4),
            }

        # Isolated edge-drop baseline (l3b_gc mode 0) on IDENTICAL CLONED gp_ed
        ed_secs = ctypes.c_double()
        L.espalier_edge_drop_gc(gp_ed, X.ctypes.data_as(c_f), dead_mask.ctypes.data_as(c_u8), threads, ctypes.byref(ed_secs))
        ed_fixed, ed_cal = {}, {}
        for v in eval_vers:
            ef_old = pre_res[v]["ef"]
            r_f, ms_f, _, rat_f = eval_paired_vs_pre(gp_ed, m_pre, gp_pre, m_pre, v, ef_old, ef_old)
            ed_fixed[v] = {"ef": ef_old, "recall_test": round(r_f, 5), "ms_med": round(ms_f, 5), "vs_pre_ratio": round(rat_f, 4)}
            ef_c, r_cal, miss_c, cms = cal_on_qcal(gp_ed, m_pre, v, 0.95)
            r_c, ms_c, _, rat_c = eval_paired_vs_pre(gp_ed, m_pre, gp_pre, m_pre, v, ef_c, ef_old)
            ed_cal[v] = {
                "ef": ef_c, "cal_ms": round(cms, 2), "recall_cal": round(r_cal, 5),
                "recall_test": round(r_c, 5), "miss": miss_c, "ms_med": round(ms_c, 5),
                "vs_pre_ratio": round(rat_c, 4),
            }
    finally:
        L.espalier_serving_free(ss)
        if gp_inp:
            L.l3_graph_free(gp_inp)
        if gp_ed:
            L.l3_graph_free(gp_ed)
        L.l3_graph_free(gp_pre)
        B2.free_meta(m_pre)

    return {
        "concurrency_model": "single_writer_concurrent_readers",
        "single_writer_epoch_guard": True,
        "n_before": int(len(u_before)), "n_after": int(len(u_after)),
        "dead_frac": round(len(dead_gids) / len(u_before), 4),
        "fg_tombstone_ms": round(fg_s * 1e3, 4),
        "async_bg_total_s": round(async_bg_s, 3),
        "atomic_swap_ms": round(swap_s * 1e3, 4),
        "async_concurrent_reader_queries": int(reader_q),
        "n_tombstoned_versions": int(len(del_vids_ss)),
        "shadow_build_s": round(shadow_build_s, 3),
        "shadow_convert_s": round(shadow_convert_s, 3),
        "shadow_meta_s": round(shadow_meta_s, 3),
        "shadow_cal_s": round(shadow_cal_s, 3),
        "shadow_total_bg_s": round(shadow_build_s + shadow_convert_s + shadow_meta_s + shadow_cal_s, 3),
        "evaluated_exact_async_published_object": True,
        "post_swap_serving_verified": True,
        "inplace_repair_s": round(inplace_s, 3),
        "edge_drop_s": round(float(ed_secs.value), 3),
        "edge_drop_and_inplace_cloned_same_graph": True,
        "shadow_cal_method": "ascending_from_serving_ef" if preserve_ef else "common_ascending_R_EF_GRID",
        "shadow_cal_target": shadow_target,
        "shadow_cal_all_ge_095_test": all(sh_cal[v]["recall_test"] >= 0.95 for v in eval_vers),
        "pre_gc": pre_res,
        "shadow_fixed_ef": sh_fixed,
        "shadow_calibrated": sh_cal,
        "shadow_hint_diagnostic": sh_hint_diag,
        "inplace_fixed_ef": inp_fixed,
        "inplace_recalibrated": inp_cal,
        "edge_drop_fixed_ef": ed_fixed,
        "edge_drop_recalibrated": ed_cal,
    }


def _predict_r4_online_plan(scope: dict, max_steps: int) -> tuple[list[int], dict[int, list[str]], list[str]]:
    """Compute exact expected checkpoint steps (1-indexed), per-checkpoint eval versions,
    and their union for manifest binding & strict checkpoint validation."""
    vers, order = scope["vers"], scope["order"]
    if "spine" in scope and "branches_of" in scope:
        spine, branches_of = scope["spine"], scope["branches_of"]
    else:
        spine, branches_of, _ = BS.decompose_dag(scope["name"], order, vers)
    if max_steps > 0 and max_steps < len(spine):
        spine = spine[:max_steps]
    n_sp = len(spine)
    n_ck = min(6, max(1, n_sp - 1))
    ck_steps = sorted(set(np.linspace(max(1, n_sp // max(2, n_ck)), n_sp - 1, n_ck).round().astype(int).tolist()))
    is_w1a_dag = scope["name"].startswith("w1a_dag:")
    has_branches = is_w1a_dag or any(len(branches_of.get(sv, [])) > 0 for sv in spine)
    active_set: set[str] = set()
    pending_del: list[tuple[int, str]] = []
    per_step_eval: dict[int, list[str]] = {}
    all_eval: set[str] = set()
    for step, sv in enumerate(spine):
        active_set.add(sv)
        if has_branches:
            for bi, bv in enumerate(branches_of.get(sv, [])):
                active_set.add(bv)
                if is_w1a_dag and (bi % 4 != 0):
                    pending_del.append((step + 2, bv))
            if is_w1a_dag and pending_del:
                still = []
                for ds, bv in pending_del:
                    if step >= ds:
                        active_set.discard(bv)
                    else:
                        still.append((ds, bv))
                pending_del = still
        if step in ck_steps:
            prefix_sp = spine[: step + 1]
            eval_sp = DL.deterministic_stride(prefix_sp, min(6, len(prefix_sp)))
            active_brs = sorted([v for v in active_set if v not in set(prefix_sp)])
            eval_vs = eval_sp + (DL.deterministic_stride(active_brs, min(4, len(active_brs))) if active_brs else [])
            per_step_eval[int(step + 1)] = list(eval_vs)
            all_eval.update(eval_vs)
    return [int(s + 1) for s in ck_steps], per_step_eval, sorted(all_eval)


def _predict_r4_online_eval_vers(scope: dict, max_steps: int) -> list[str]:
    _, _, all_eval = _predict_r4_online_plan(scope, max_steps)
    return all_eval


def _validate_r4_ver_rows(per_dict, expected_vers: list[str], req_keys=("ef", "recall_cal", "recall_test", "miss", "ms_med")) -> bool:
    if not isinstance(per_dict, dict) or set(per_dict.keys()) != set(expected_vers):
        return False
    for v in expected_vers:
        pv = per_dict.get(v)
        if not isinstance(pv, dict):
            return False
        for k in req_keys:
            if k not in pv:
                return False
    return True


def _validate_r4_complete(subpart: str, prev: dict, scope: dict | None = None,
                          max_steps: int = 0, expected_eval_vers: list[str] | None = None) -> bool:
    """Validate EVERY expected checkpoint, per-version online/offline row, and op/GC/coalesce field
    before skipping on resume or marking complete."""
    if not isinstance(prev, dict) or not prev.get("complete"):
        return False
    if subpart == "ops":
        if not (bool(prev.get("post_op_visibility_assertions_passed"))
                and bool(prev.get("branch_live_state_preserved_through_merge"))
                and bool(prev.get("branch_head_view_verified_before_and_after_merge"))
                and bool(prev.get("changed_head_check_on_separate_untimed_fixture"))
                and bool(prev.get("merge_graph_growth_verified"))
                and prev.get("merge_op_semantics") == "pending_delta_merge"):
            return False
        n_nov = int(prev.get("merge_n_distinct_novel_adds", -1))
        if n_nov < 0 or int(prev.get("merge_graph_growth_nodes", -1)) != n_nov:
            return False
        if n_nov > 0 and int((prev.get("merge") or {}).get("dist_comps_med", 0)) <= 0:
            return False
        for k in ("branch_create", "commit", "merge", "delete_branch_fg", "delete_history_fg"):
            op = prev.get(k)
            if not isinstance(op, dict) or "med_s" not in op or "max_s" not in op:
                return False
            if not isinstance(op.get("reps_s"), list) or len(op["reps_s"]) < RC.REPS:
                return False
        return True
    if subpart == "online":
        cks = prev.get("checkpoints")
        if not isinstance(cks, list) or len(cks) < 1:
            return False
        if not all(isinstance(prev.get(k), bool) for k in ("r4_cap_check_passed", "r4_latency_check_passed", "r4_online_pass")):
            return False
        if scope is not None:
            exp_steps, exp_per_step, _ = _predict_r4_online_plan(scope, max_steps)
            if len(cks) != len(exp_steps):
                return False
            if [int(c.get("step", -1)) for c in cks] != exp_steps:
                return False
        else:
            exp_per_step = None
        for c in cks:
            if not isinstance(c, dict):
                return False
            for rk in ("step", "eval_vers", "online_within_exact_cap", "offline_within_exact_cap",
                       "both_arms_within_exact_cap", "qualified_online_vs_offline_med_ratio_raw",
                       "latency_check_passed", "online_afull"):
                if rk not in c:
                    return False
            ev = c.get("eval_vers")
            if not isinstance(ev, list) or len(ev) == 0:
                return False
            if exp_per_step is not None and ev != exp_per_step.get(int(c["step"])):
                return False
            if not _validate_r4_ver_rows(c.get("online_per"), ev):
                return False
            if not _validate_r4_ver_rows(c.get("offline_per"), ev):
                return False
        return True
    if subpart == "coalesce":
        pols = prev.get("coalesce") or {}
        if not isinstance(pols, dict):
            return False
        for b in ("0.08", "0.12", "0.20"):
            bd = pols.get(b)
            if not isinstance(bd, dict):
                return False
            for p in ("min_penalty", "fifo", "random"):
                pd = bd.get(p)
                if not isinstance(pd, dict) or not isinstance(pd.get("summary"), dict) or not isinstance(pd.get("per"), dict):
                    return False
                if expected_eval_vers and not _validate_r4_ver_rows(pd.get("per"), expected_eval_vers):
                    return False
        return True
    if subpart == "gc":
        if not (bool(prev.get("evaluated_exact_async_published_object"))
                and bool(prev.get("post_swap_serving_verified"))
                and isinstance(prev.get("shadow_cal_all_ge_095_test"), bool)):
            return False
        exp_gc = expected_eval_vers or ["3.14", "3.18", "4.2", "4.7"]
        arms = ("pre_gc", "shadow_calibrated")
        config = prev.get("manifest", {}).get("config", {})
        if config.get("gc_share_floor") or config.get("gc_iso"):
            method = "iso" if config.get("gc_iso") else "share_floor"
            if (prev.get("shadow_cal_method") != method or not prev.get("evidence_sha256")
                    or set(prev.get("paired", {})) != set(exp_gc)
                    or len(prev.get("pre_dual_post_graph_vis_meta_bytes", [])) != 9
                    or not prev.get("verified_survivors") or not prev.get("verified_deletions")):
                return False
            if config.get("gc_shadow_efc") and not all(
                    prev.get(key, {}).get("build_distances", 0) > 0
                    for key in ("pre_build", "shadow_build", "survivor_reference")):
                return False
            if config.get("gc_audit_sha256") and set(prev.get("audit_efs", {})) != set(exp_gc):
                return False
            if config.get("gc_iso") and not all(
                    prev.get(arm, {}).get(v, {}).get("iso_seen")
                    and isinstance(prev[arm][v].get("recall_cal"), float)
                    and isinstance(prev[arm][v].get("miss"), bool)
                    and (arm == "pre_gc" or (prev[arm][v].get("audit_reproduced")
                                             and isinstance(prev[arm][v].get("comparable"), bool)))
                    for arm in ("pre_gc", "shadow_calibrated") for v in exp_gc):
                return False
        else:
            arms += ("inplace_recalibrated", "edge_drop_recalibrated")
        for k in arms:
            if not _validate_r4_ver_rows(prev.get(k), exp_gc, req_keys=("ef", "recall_test", "ms_med")):
                return False
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits-dir", required=True)
    ap.add_argument("--subpart", required=True, choices=["ops", "online", "coalesce", "gc"])
    ap.add_argument("--scope", default="w1:django")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--beta", type=float, default=0.20)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--online-policy", choices=("original", "adaptive", "repair", "conservative", "rebalance", "premerge", "latency", "reclaim", "delta"), default="original")
    ap.add_argument("--gc-preserve-ef", action="store_true", help="Start shadow calibration at each version's serving ef")
    ap.add_argument("--gc-share-floor", action="store_true", help="Run only the proportional breadth GC and paired pre-GC arms")
    ap.add_argument("--gc-shadow-efc", type=int, choices=(128, 256), default=128,
                    help="Construction breadth for the replacement graph only")
    ap.add_argument("--gc-audit-ef-from", help="earlier result whose settings to audit after timing")
    ap.add_argument("--gc-query-npy", help="Use an independent W2 query pool for GC confirmation")
    ap.add_argument("--gc-shadow-target", type=float, default=0.95, help="Calibration recall target for the rebuilt graph")
    ap.add_argument("--gc-iso", action="store_true", help="Equal-recall calibration on both arms, efC 256 replacement")
    args = ap.parse_args()
    if args.subpart != "online" and args.online_policy != "original":
        ap.error("--online-policy requires --subpart online")
    if args.subpart != "gc" and (args.gc_preserve_ef or args.gc_share_floor or args.gc_iso or args.gc_query_npy or args.gc_shadow_target != 0.95):
        ap.error("GC options require --subpart gc")
    if args.gc_share_floor and not (args.gc_preserve_ef and args.gc_shadow_target == 0.955 and args.gc_query_npy):
        ap.error("--gc-share-floor requires --gc-preserve-ef --gc-shadow-target 0.955 --gc-query-npy PATH")
    if args.gc_iso and (args.gc_share_floor or args.gc_preserve_ef or args.gc_audit_ef_from
                        or args.gc_shadow_target != 0.95 or args.gc_shadow_efc != 256 or not args.gc_query_npy):
        ap.error("--gc-iso requires --gc-shadow-efc 256 --gc-query-npy PATH and no other GC calibration option")
    if (args.gc_shadow_efc != 128 or args.gc_audit_ef_from) and not (args.gc_share_floor or args.gc_iso):
        ap.error("--gc-shadow-efc and --gc-audit-ef-from require --gc-share-floor")
    if not 0.95 <= args.gc_shadow_target <= 1.0:
        ap.error("--gc-shadow-target must be between 0.95 and 1.0")
    if args.subpart == "gc" and args.dim != 384:
        ap.error("--subpart gc uses w2 at 384 dimensions")

    os.makedirs(args.out_dir, exist_ok=True)
    tag = "w2" if args.subpart == "gc" else RC.safe_fname(args.scope)
    if args.gc_iso:
        tag += "_iso"
    elif args.gc_share_floor:
        tag += "_share" if args.gc_shadow_efc == 128 else "_build"
    if args.online_policy != "original":
        tag += "_" + args.online_policy
    out_path = os.path.join(args.out_dir, f"r4_{args.subpart}_{tag}_d{args.dim}.json")

    scope = DL.load_w2_full_scope(args.data_root, dim=384) if args.subpart == "gc" else RC.load_scope_R(args.data_root, args.scope, dim=args.dim)
    if args.gc_query_npy:
        fresh_q = np.load(args.gc_query_npy, allow_pickle=False)
        if args.gc_share_floor and (fresh_q.shape != (1000, 384) or fresh_q.dtype != np.float32):
            ap.error("--gc-share-floor requires 1,000 float32 queries at dimension 384")
        if args.gc_iso and (fresh_q.shape != (2000, 384) or fresh_q.dtype != np.float32):
            ap.error("--gc-iso requires 2,000 float32 queries at dimension 384")
        if fresh_q.ndim != 2 or fresh_q.shape[1] != scope["dim"] or len(fresh_q) < 100:
            ap.error("GC query pool must contain at least 100 W2 query embeddings of the requested dimension")
        fresh_q = np.ascontiguousarray(fresh_q, dtype=np.float32)
        old_rows = {row.tobytes() for row in scope["Q"]}
        fresh_rows = {row.tobytes() for row in fresh_q}
        if not np.isfinite(fresh_q).all() or len(fresh_rows) != len(fresh_q) or old_rows & fresh_rows:
            ap.error("GC query pool must contain finite, unique embeddings disjoint from the original pool")
        scope = dict(scope, Q=fresh_q)
    if args.subpart == "gc":
        eval_hint = ["3.14", "3.18", "4.2", "4.7"]
    elif args.subpart == "online":
        eval_hint = _predict_r4_online_eval_vers(scope, args.max_steps)
    elif args.subpart == "coalesce":
        if "spine" in scope and "branches_of" in scope:
            _sp, _br = scope["spine"], scope["branches_of"]
        else:
            _sp, _br, _ = BS.decompose_dag(scope["name"], scope["order"], scope["vers"])
        if args.max_steps > 0 and args.max_steps < len(_sp):
            _sp = _sp[:args.max_steps]
        _has_br = any(len(_br.get(sv, [])) > 0 for sv in _sp)
        _act = set(list(_sp) + ([b for sv in _sp for b in _br.get(sv, [])] if _has_br else []))
        eval_hint = [v for v in scope.get("samp", []) if v in _act] or DL.deterministic_stride(_sp, min(8, len(_sp)))
    else:
        eval_hint = []
    qsplits_chk = RC.get_or_create_qsplits(args.splits_dir, scope, eval_hint) if eval_hint else None
    gts_chk = RC.load_or_compute_gts(scope, eval_hint, RC.gt_cache_dir_R(args.data_root)) if eval_hint else None
    config = {"beta": args.beta, "max_steps": args.max_steps, "threads": args.threads, "eval_vers_count": len(eval_hint)}
    if args.online_policy != "original":
        config["online_policy"] = args.online_policy
    if args.gc_preserve_ef:
        config["gc_preserve_ef"] = True
    if args.gc_share_floor:
        config.update(gc_share_floor=True, gc_query_sha256=RC.file_sha256(args.gc_query_npy))
    if args.gc_iso:
        config.update(gc_iso=True, gc_query_sha256=RC.file_sha256(args.gc_query_npy))
    if args.gc_shadow_efc != 128:
        config["gc_shadow_efc"] = args.gc_shadow_efc
    if args.gc_audit_ef_from:
        config["gc_audit_sha256"] = RC.file_sha256(args.gc_audit_ef_from)
    if args.gc_shadow_target != 0.95:
        config["gc_shadow_target"] = args.gc_shadow_target
    manifest = RC.build_run_manifest(f"R4_{args.subpart}", scope, qsplits_chk, eval_hint, config, gts_full=gts_chk)
    audit_efs = None
    if args.gc_audit_ef_from:
        with open(args.gc_audit_ef_from) as source:
            prior = json.load(source)
        if not (prior["complete"] and prior["shadow_cal_method"] == "share_floor"
                and prior["manifest"]["config"]["gc_query_sha256"] == config["gc_query_sha256"]
                and all(prior["manifest"][k] == manifest[k] for k in
                        ("part", "scope", "dim", "data_fingerprint", "gt_fingerprint", "split_fingerprint"))):
            ap.error("GC regression audit requires identical input and ground truth")
        audit_efs = {v: int(prior["shadow_calibrated"][v]["ef"]) for v in eval_hint}
        if not all(16 <= e <= 8192 for e in audit_efs.values()):
            ap.error("Invalid audit ef")
    prev = RC.load_valid_checkpoint(out_path, manifest, no_resume=args.no_resume, invalidate_on_mismatch=True)
    evidence_path = out_path + ".gz"
    if (args.gc_share_floor or args.gc_iso) and prev and RC.file_sha256(evidence_path) != prev.get("evidence_sha256"):
        raise RuntimeError("Share calibration checkpoint is missing its original search evidence")
    if prev is not None and _validate_r4_complete(
        args.subpart, prev, scope=scope, max_steps=args.max_steps, expected_eval_vers=eval_hint,
    ):
        print(f"[R4] SKIP verified complete {out_path}", flush=True)
        return

    if args.subpart == "gc":
        res = run_r4_shadow_gc(scope, args.data_root, args.splits_dir, threads=args.threads,
                               preserve_ef=args.gc_preserve_ef, shadow_target=args.gc_shadow_target,
                               share_floor=args.gc_share_floor, shadow_efc=args.gc_shadow_efc, audit_efs=audit_efs,
                               iso=args.gc_iso)
        if args.gc_share_floor or args.gc_iso:
            buf = json.dumps(res.pop("evidence"), separators=(",", ":")).encode()
            with tempfile.NamedTemporaryFile(dir=args.out_dir, delete=False) as f:
                f.write(gzip.compress(buf, mtime=0))
            os.replace(f.name, evidence_path)
            res["evidence_sha256"] = RC.file_sha256(evidence_path)
    elif args.subpart == "ops":
        res = run_r4_ops(scope, threads=args.threads)
    elif args.subpart == "online":
        res = run_r4_online_stream(scope, args.data_root, args.splits_dir, beta=args.beta,
                                   threads=args.threads, max_steps=args.max_steps,
                                   online_policy=args.online_policy)
    else:
        res = run_r4_coalesce(scope, args.data_root, args.splits_dir,
                              threads=args.threads, max_steps=args.max_steps)

    res["part"] = "R4"
    res["subpart"] = args.subpart
    res["manifest"] = manifest
    res["complete"] = True
    assert _validate_r4_complete(
        args.subpart, res, scope=scope, max_steps=args.max_steps, expected_eval_vers=eval_hint,
    ), f"R4_{args.subpart} final validation failed!"
    RC.atomic_save_json(out_path, res)
    print(f"R4_DONE {out_path}", flush=True)


if __name__ == "__main__":
    main()
