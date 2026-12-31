#!/usr/bin/env python3
"""Search over 8-bit scalar-quantized vectors. The quantizer is fitted on the corpus only, the graphs are the ones built on full
vectors, and ef is calibrated against the full-precision ground truth.
"""
from __future__ import annotations
import argparse
import ctypes
import gc
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import tempfile
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
if DIR not in sys.path:
    sys.path.insert(0, DIR)
SRC = os.path.join(os.path.dirname(DIR), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import espalier as B2
import espalier_solver as BS
import common as RC

c_f, c_i32, c_u8, c_u64, c_d = B2.c_f, B2.c_i32, B2.c_u8, B2.c_u64, B2.c_d


def run_sq8_routed_once(g_arr, v_arr, rt_ptr: int, X8: np.ndarray, Q8: np.ndarray, vid: int,
                        ef: int, k: int, oi: np.ndarray, od: np.ndarray, nd: np.ndarray,
                        qs: np.ndarray, threads: int = 1):
    L = B2.lib()
    L.espalier_routing_search_sq8_vid(
        g_arr, v_arr, ctypes.c_void_p(rt_ptr), X8.ctypes.data_as(c_u8), int(vid),
        Q8.ctypes.data_as(c_u8), len(Q8), int(ef), int(k), int(threads),
        oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
        nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d),
    )


def run_sq8_slot_once(gp: int, X8: np.ndarray, Q8: np.ndarray, meta: dict, v_name: str,
                      ef: int, k: int, oi: np.ndarray, od: np.ndarray, nd: np.ndarray,
                      qs: np.ndarray, threads: int = 1):
    L = B2.lib()
    slot = int(meta["slot_map"][v_name])
    L.espalier_vis_search_sq8_slot(
        gp, ctypes.c_void_p(meta["vis_ptr"]), X8.ctypes.data_as(c_u8), slot,
        Q8.ctypes.data_as(c_u8), len(Q8), ef, k, threads,
        oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
        nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d),
    )


def _child_eval_sq8_arm_worker(job_pkl: str, res_pkl: str):
    with open(job_pkl, "rb") as f:
        job = pickle.load(f)

    L = B2.lib()
    X8 = np.load(job["x8_npy_path"], mmap_mode="r")
    if X8.dtype != np.uint8 or not X8.flags["C_CONTIGUOUS"]:
        X8 = np.ascontiguousarray(X8, dtype=np.uint8)
    n_union, dim = int(X8.shape[0]), int(X8.shape[1])

    # Prefault X8 BEFORE reading rss_before_kb
    step = max(1, 4096 // dim)
    _ = int(X8[::step, 0].sum())

    vers = job["vers"]
    spine = job["spine"]
    branches_of = job["branches_of"]
    seg_spans = job["seg_spans"]
    samp = job["samp"]
    q8_cal_map = job["q8_cal_map"]
    q8_test_map = job["q8_test_map"]
    gt_fp32_cal_map = job["gt_fp32_cal_map"]
    gt_fp32_test_map = job["gt_fp32_test_map"]
    gt_sq8_cal_map = job["gt_sq8_cal_map"]
    gt_sq8_test_map = job["gt_sq8_test_map"]
    sq8_union_ref = int(job["sq8_union_ref"])
    threads = int(job["threads"])
    a2_gp_path = job.get("a2_gp_path")
    a2_ef_map = job.get("a2_ef_map")
    graph_cache_dir = job.get("graph_cache_dir")
    scope_name = job.get("scope_name", "")
    data_fp = job.get("data_fp", "")
    sq8_id = job.get("sq8_id", "")
    split_fp_map = job.get("split_fp_map") or {}
    gt_fp_map = job.get("gt_fp_map") or {}
    all_vers_order = list(spine) + [bv for sv in spine for bv in branches_of.get(sv, [])]

    gc.collect()
    RC.malloc_trim_now()
    rss_before_kb, _ = RC.read_rss_kb()

    seg_u, r_sp, r_br, v2s = RC.route_versions_to_spans(seg_spans, spine, branches_of, vers)

    # Map FP32 X ONLY during FP32 HNSW topology build (or cache miss), then release before measuring SQ8 RSS!
    X_fp32 = np.load(job["x_fp32_npy_path"], mmap_mode="r")
    if X_fp32.dtype != np.float32 or not X_fp32.flags["C_CONTIGUOUS"]:
        X_fp32 = np.ascontiguousarray(X_fp32, dtype=np.float32)

    built_segs, gp_list, vis_ptr_list, vis_list, seg_digests, vis_digests, seg_n_nodes = [], [], [], [], [], [], []
    tot_build_s = 0.0
    cache_hits = 0
    for s_idx, u_gids in enumerate(seg_u):
        gp, g_gid, gmeta, hit = RC.get_or_build_cached_graph(
            graph_cache_dir, scope_name, dim, data_fp, X_fp32, u_gids, M=16, efC=128, threads=threads,
        )
        if hit:
            cache_hits += 1
        tot_build_s += float(gmeta["build_s"])
        meta = B2.build_adaptive_meta(r_sp[s_idx], r_br[s_idx], vers, g_gid)
        vd = meta["vis_sha256"][:24]
        n_u_seg = len(u_gids)
        del g_gid
        built_segs.append((gp, meta))
        gp_list.append(gp)
        vis_ptr_list.append(int(meta["vis_ptr"]))
        vis_list.append(int(meta["total_meta_bytes"]))
        seg_digests.append(gmeta["graph_digest"])
        vis_digests.append(vd)
        seg_n_nodes.append(n_u_seg)
    del u_gids  # drop last loop-local ndarray before RSS measurement

    # Materialize C++ RoutingTable* BEFORE RSS read and free Python slot_map dicts
    rt = B2.build_routing_table_cpp(all_vers_order, v2s, [m for _, m in built_segs])
    rt_ptr = int(rt["rt_ptr"])
    ver_to_vid = rt["ver_to_vid"]
    samp_slot_map = {
        v: (int(built_segs[v2s[v]][1]["slot_map"][v])
            if built_segs[v2s[v]][1]["mode"] not in ("empty", "unfiltered") else 0)
        for v in samp
    }
    rt_b = int(rt["routing_bytes"])
    seg_meta_modes = [meta["mode"] for _, meta in built_segs]
    n_g = len(gp_list)
    g_arr = (ctypes.c_void_p * max(1, n_g))(*[ctypes.c_void_p(p) for p in gp_list])
    v_arr = (ctypes.c_void_p * max(1, n_g))(*[ctypes.c_void_p(p) for p in vis_ptr_list])
    for _, meta in built_segs:
        meta["slot_map"].clear()

    del X_fp32, seg_u, r_sp, r_br
    gc.collect()
    RC.malloc_trim_now()
    rss_after_kb, hwm_kb = RC.read_rss_kb()
    rss_growth_bytes = max(0, (rss_after_kb - rss_before_kb) * 1024)

    af = B2.account_afull_cpp(
        n_union, dim, 1, gp_list, vis_list,
        routing_bytes=rt_b, extra_state_bytes=B2.SQ8_QUANTIZER_STATE_BYTES,
    )
    af["ratio"] = round(af["total_bytes"] / max(1, sq8_union_ref), 6)
    arm_graph_digest = hashlib.sha256("|".join(seg_digests).encode()).hexdigest()[:24]

    # Load A2_inline union graph + meta strictly AFTER arm RSS is measured for balanced paired timing
    a2_gp = None
    a2_meta = None
    if a2_gp_path and a2_ef_map:
        a2_gp = L.espalier_graph_load(a2_gp_path.encode())
        assert a2_gp, f"Failed to load A2 SQ8 graph from {a2_gp_path}"
        n_a2 = int(L.l3_graph_n(a2_gp))
        g_a2 = np.empty(n_a2, dtype=np.int32); d_a2 = np.empty(n_a2, dtype=np.uint8)
        L.l3_graph_info(a2_gp, g_a2.ctypes.data_as(c_i32), d_a2.ctypes.data_as(c_u8))
        a2_meta = B2.build_adaptive_meta(spine, branches_of, vers, g_a2)
        del g_a2, d_a2

    all_cores = sorted(os.sched_getaffinity(0))
    per = {}
    os.sched_setaffinity(0, {all_cores[0]})
    try:
        for v in samp:
            s_idx = v2s[v]
            vid = ver_to_vid[v]
            n_u = seg_n_nodes[s_idx]
            gd = seg_digests[s_idx]
            vd = vis_digests[s_idx]
            Q8_cal = q8_cal_map[v]
            Q8_test = q8_test_map[v]
            gt_fp32_cal = gt_fp32_cal_map[v]
            gt_fp32_test = gt_fp32_test_map[v]
            gt_sq8_cal = gt_sq8_cal_map[v]
            gt_sq8_test = gt_sq8_test_map[v]
            nq_c, nq_t = len(Q8_cal), len(Q8_test)

            oi_c = np.empty((nq_c, 10), dtype=np.int32); od_c = np.empty((nq_c, 10), dtype=np.float32)
            nd_c = np.empty(nq_c, dtype=np.uint64); qs_c = np.empty(nq_c, dtype=np.float64)

            # Calibrate ef strictly against EXACT FP32 GROUND TRUTH on Q_cal (keyed by graph, vis, slot, impl, grid & sq8_id!)
            slot_v = int(samp_slot_map[v])
            cpath = RC._cal_cache_path(
                graph_cache_dir, scope_name, dim, gd, vd, v,
                split_fp_map.get(v, ""), gt_fp_map.get(v, ""), 0.95, elem_bytes=1,
                search_impl="espalier_routing_search_sq8_vid", slot=slot_v, sq8_id=sq8_id,
            )
            cached = RC.load_cached_cal(cpath, expected_meta={
                "graph_digest": gd, "vis_digest": vd, "slot": slot_v,
                "search_impl": "espalier_routing_search_sq8_vid", "sq8_id": sq8_id, "ef_grid_sha": RC.EF_GRID_SHA,
            })
            if cached is not None:
                ef, rec_fp32_cal, is_miss = int(cached["ef"]), float(cached["recall_cal"]), bool(cached["miss"])
            else:
                ef, rec_fp32_cal, is_miss = RC.calibrate_ef_grid(
                    lambda e: (run_sq8_routed_once(g_arr, v_arr, rt_ptr, X8, Q8_cal, vid, e, 10, oi_c, od_c, nd_c, qs_c, 1),
                               RC.recall_at_k(oi_c, gt_fp32_cal, 10))[1],
                    target=0.95,
                )
                RC.save_cached_cal(
                    cpath, ef, rec_fp32_cal, is_miss, gd, vd, v,
                    search_impl="espalier_routing_search_sq8_vid", slot=slot_v, sq8_id=sq8_id,
                )

            run_sq8_routed_once(g_arr, v_arr, rt_ptr, X8, Q8_cal, vid, ef, 10, oi_c, od_c, nd_c, qs_c, 1)
            rec_sq8_cal = RC.recall_at_k(oi_c, gt_sq8_cal, 10)

            oi_t = np.empty((nq_t, 10), dtype=np.int32); od_t = np.empty((nq_t, 10), dtype=np.float32)
            nd_t = np.empty(nq_t, dtype=np.uint64); qs_t = np.empty(nq_t, dtype=np.float64)
            run_sq8_routed_once(g_arr, v_arr, rt_ptr, X8, Q8_test, vid, ef, 10, oi_t, od_t, nd_t, qs_t, 1)
            rec_fp32_test = RC.recall_at_k(oi_t, gt_fp32_test, 10)
            rec_sq8_test = RC.recall_at_k(oi_t, gt_sq8_test, 10)
            nd_med = float(np.median(nd_t))

            paired_a2_med = None
            paired_spd_med = None
            if a2_gp is not None and a2_meta is not None:
                a2_ef = int(a2_ef_map[v])
                oi_r = np.empty((nq_t, 10), dtype=np.int32); od_r = np.empty((nq_t, 10), dtype=np.float32)
                nd_r = np.empty(nq_t, dtype=np.uint64); qs_r = np.empty(nq_t, dtype=np.float64)
                arm_reps, a2_reps, _ = RC.paired_time_arm_vs_ref(
                    lambda: run_sq8_routed_once(g_arr, v_arr, rt_ptr, X8, Q8_test, vid, ef, 10, oi_t, od_t, nd_t, qs_t, 1),
                    lambda: run_sq8_slot_once(a2_gp, X8, Q8_test, a2_meta, v, a2_ef, 10, oi_r, od_r, nd_r, qs_r, 1),
                    nq_t,
                )
                reps = arm_reps
                paired_a2_med = float(np.median(a2_reps))
                paired_spd_med = float(np.median([a2_r / max(1e-9, ar) for a2_r, ar in zip(a2_reps, arm_reps)]))
            else:
                reps = [RC.time_loop_ms(
                    lambda: run_sq8_routed_once(g_arr, v_arr, rt_ptr, X8, Q8_test, vid, ef, 10, oi_t, od_t, nd_t, qs_t, 1),
                    nq_t,
                ) for _ in range(RC.REPS)]

            rec_row = {
                "ef": int(ef),
                "miss": bool(is_miss),
                "recall_fp32_cal": round(rec_fp32_cal, 5),
                "recall_fp32_test": round(rec_fp32_test, 5),
                "recall_sq8_cal": round(rec_sq8_cal, 5),
                "recall_sq8_test": round(rec_sq8_test, 5),
                "ms_med": float(np.median(reps)),
                "ms_reps": [round(x, 6) for x in reps],
                "ndist_med": nd_med,
                "seg_idx": int(s_idx),
                "seg_graph_digest": gd,
                "seg_share": round(len(vers[v]) / max(1, n_u), 5),
                "meta_mode": seg_meta_modes[s_idx],
            }
            if paired_a2_med is not None:
                rec_row["paired_a2_ms_med"] = round(paired_a2_med, 6)
                rec_row["paired_speedup_vs_a2"] = round(paired_spd_med, 4)
            per[v] = rec_row
    finally:
        os.sched_setaffinity(0, set(all_cores))
        B2.free_routing_table(rt)
        if a2_gp is not None:
            L.l3_graph_free(a2_gp)
        if a2_meta is not None:
            B2.free_meta(a2_meta)
        for gp, meta in built_segs:
            L.l3_graph_free(gp)
            B2.free_meta(meta)

    res = {
        "n_segs": len(seg_spans),
        "seg_spans": [[int(l), int(r)] for l, r in seg_spans],
        "afull": af,
        "total_bytes": int(af["total_bytes"]),
        "mem_ratio": af["ratio"],
        "arm_graph_digest": arm_graph_digest,
        "seg_graph_digests": seg_digests,
        "graph_cache_hits": int(cache_hits),
        "build_s": round(tot_build_s, 4),
        "rss_before_mb": round(rss_before_kb / 1024.0, 2),
        "rss_after_mb": round(rss_after_kb / 1024.0, 2),
        "rss_growth_bytes": int(rss_growth_bytes),
        "rss_growth_mb": round(rss_growth_bytes / (1024.0 * 1024.0), 2),
        "rss_hwm_mb": round(hwm_kb / 1024.0, 2),
        "rss_baseline_note": "prefaulted_shared_corpus_X8_in_baseline",
        "per": per,
    }
    with open(res_pkl, "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)


def eval_sq8_arm_in_child(
    x_fp32_npy: str, x8_npy: str, scope: dict, seg_spans: list[tuple[int, int]],
    spine: list[str], branches_of: dict, samp: list[str],
    q8_cal_map: dict, q8_test_map: dict,
    gt_fp32_cal_map: dict, gt_fp32_test_map: dict,
    gt_sq8_cal_map: dict, gt_sq8_test_map: dict,
    sq8_union_ref: int, threads: int = 32,
    a2_gp_path: str | None = None, a2_ef_map: dict | None = None,
    graph_cache_dir: str | None = None,
    split_fp_map: dict | None = None, gt_fp_map: dict | None = None,
    sq8_id: str = "",
) -> dict:
    job = {
        "x_fp32_npy_path": x_fp32_npy,
        "x8_npy_path": x8_npy,
        "vers": scope["vers"],
        "spine": spine,
        "branches_of": branches_of,
        "seg_spans": [(int(l), int(r)) for l, r in seg_spans],
        "samp": list(samp),
        "q8_cal_map": q8_cal_map, "q8_test_map": q8_test_map,
        "gt_fp32_cal_map": gt_fp32_cal_map, "gt_fp32_test_map": gt_fp32_test_map,
        "gt_sq8_cal_map": gt_sq8_cal_map, "gt_sq8_test_map": gt_sq8_test_map,
        "sq8_union_ref": int(sq8_union_ref),
        "threads": int(threads),
        "a2_gp_path": a2_gp_path,
        "a2_ef_map": a2_ef_map,
        "graph_cache_dir": graph_cache_dir,
        "scope_name": scope["name"],
        "data_fp": RC.scope_data_fingerprint(scope),
        "sq8_id": sq8_id,
        "split_fp_map": split_fp_map or {},
        "gt_fp_map": gt_fp_map or {},
    }
    with tempfile.TemporaryDirectory(prefix="r6_sq8_child_") as td:
        jp = os.path.join(td, "job.pkl")
        rp = os.path.join(td, "res.pkl")
        with open(jp, "wb") as f:
            pickle.dump(job, f, protocol=pickle.HIGHEST_PROTOCOL)
        ctx = mp.get_context("spawn")
        p = ctx.Process(target=_child_eval_sq8_arm_worker, args=(jp, rp))
        p.start()
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"R6 SQ8 child arm evaluation failed with exitcode={p.exitcode}")
        with open(rp, "rb") as f:
            return pickle.load(f)


def _validate_r6_complete(
    prev: dict, expected_union_digest: str, expected_samp: list[str],
    graph_cache_dir: str | None = None, scope: dict | None = None,
    spine: list[str] | None = None, branches_of: dict | None = None,
    threads: int = 32, data_fp: str | None = None,
) -> bool:
    """Validate EVERY R6 arm row, per-version FP32/SQ8 metrics, summary, and verified graph digests
    against graph_cache_dir before skipping on resume or marking complete."""
    if not isinstance(prev, dict) or not prev.get("complete"):
        return False
    if prev.get("sq8_union_graph_digest") != expected_union_digest:
        return False
    arms = prev.get("arms")
    summ = prev.get("summary")
    if not isinstance(arms, dict) or not isinstance(summ, dict):
        return False
    for rk in ("A2_n_miss_fp32_cal", "Espalier_WDP_vs_A2", "Espalier_MM_vs_A2"):
        if rk not in summ:
            return False
    eff_dfp = data_fp or (RC.scope_data_fingerprint(scope) if scope is not None else None)
    for ak in ("A2_inline", "Espalier_WDP", "Espalier_MM"):
        row = arms.get(ak)
        if not isinstance(row, dict):
            return False
        if int(row.get("total_bytes", 0)) <= 0 or not isinstance(row.get("afull"), dict):
            return False
        seg_digs = row.get("seg_graph_digests")
        arm_dig = row.get("arm_graph_digest")
        if not isinstance(seg_digs, list) or len(seg_digs) == 0 or not arm_dig:
            return False
        exp_arm_dig = hashlib.sha256("|".join(str(x) for x in seg_digs).encode()).hexdigest()[:24]
        if arm_dig != exp_arm_dig:
            return False
        per = row.get("per")
        if not isinstance(per, dict) or set(per.keys()) != set(expected_samp):
            return False
        for v in expected_samp:
            pv = per.get(v)
            if not isinstance(pv, dict):
                return False
            for pk in ("ef", "miss", "recall_fp32_cal", "recall_fp32_test", "recall_sq8_cal", "recall_sq8_test", "ms_med"):
                if pk not in pv:
                    return False
        if graph_cache_dir and scope is not None and spine is not None and branches_of is not None and eff_dfp:
            spans = row.get("seg_spans")
            if not isinstance(spans, list) or len(spans) != len(seg_digs):
                return False
            seg_u, _, _, _ = RC.route_versions_to_spans([(int(l), int(r)) for l, r in spans], spine, branches_of, scope["vers"])
            if len(seg_u) != len(seg_digs):
                return False
            for u_gids, dig in zip(seg_u, seg_digs):
                if not RC.verify_cached_graph_meta(
                    graph_cache_dir, scope["name"], 384, eff_dfp,
                    u_gids, str(dig), M=16, efC=128, threads=threads,
                ):
                    return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits-dir", required=True)
    ap.add_argument("--scope", required=True, choices=["w1:django", "w2"])
    ap.add_argument("--budget", type=float, default=1.20)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--graph-cache-dir", default=None)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    graph_cache_dir = args.graph_cache_dir or RC.default_graph_cache_dir(args.out_dir)
    os.makedirs(graph_cache_dir, exist_ok=True)

    scope = RC.load_scope_R(args.data_root, args.scope, dim=384)
    scope_tag = RC.safe_fname(scope["name"])
    out_path = os.path.join(args.out_dir, f"r6_{scope_tag}_d384.json")

    L = B2.lib()
    X, Q, vers, order, samp = scope["X"], scope["Q"], scope["vers"], scope["order"], scope["samp"]
    if X.dtype != np.float32 or not X.flags["C_CONTIGUOUS"]:
        X = np.ascontiguousarray(X, dtype=np.float32)
        scope["X"] = X
    n_union, dim = int(X.shape[0]), 384

    qsplits = RC.get_or_create_qsplits(args.splits_dir, scope, samp)
    gts_fp32_full = RC.load_or_compute_gts(scope, samp, RC.gt_cache_dir_R(args.data_root))

    # Canonical union SQ8 A_full denominator reusing persisted FP32 union graph
    u_af = RC.compute_union_denominator(
        scope, threads=args.threads, elem_bytes=1,
        extra_state_bytes=B2.SQ8_QUANTIZER_STATE_BYTES,
        graph_cache_dir=graph_cache_dir,
    )
    sq8_union_ref = int(u_af["total_bytes"])
    sq8_vec_bytes = int(u_af["vectors_bytes"])
    sq8_gbytes = int(u_af["graph_bytes"])
    gpn = sq8_gbytes / max(1, n_union)
    exact_cap_b = RC.budget_cap_bytes(args.budget, sq8_union_ref)

    spine, branches_of, _ = BS.decompose_dag(scope["name"], order, vers)
    data_fp = RC.scope_data_fingerprint(scope)
    manifest = RC.build_run_manifest(
        "R6", scope, qsplits, samp,
        {"budget": args.budget, "threads": args.threads},
        gts_full=gts_fp32_full,
        ref_artifacts={
            "union_graph_digest": u_af["union_graph_digest"],
            "sq8_union_bytes_ref": sq8_union_ref,
        },
    )
    prev = RC.load_valid_checkpoint(out_path, manifest, no_resume=args.no_resume, invalidate_on_mismatch=True)
    if prev is not None and _validate_r6_complete(
        prev, u_af["union_graph_digest"], samp,
        graph_cache_dir=graph_cache_dir, scope=scope, spine=spine,
        branches_of=branches_of, threads=args.threads, data_fp=data_fp,
    ):
        print(f"[R6] SKIP verified complete {out_path}", flush=True)
        return

    bi = B2.compute_branch_inclusive_inputs(spine, branches_of, vers)

    # Corpus-only isotropic SQ8 quantization (NEVER touches Q_cal or Q_test!)
    X8, sq8_vmin, sq8_scale = B2.fit_sq8_corpus(X)
    Q8_all = B2.transform_sq8(Q, sq8_vmin, sq8_scale)
    sq8_x8_sha = hashlib.sha256(X8.tobytes()).hexdigest()[:24]
    sq8_id = f"vmin={sq8_vmin:.12g}|scale={sq8_scale:.12g}|x8={sq8_x8_sha}"

    # Exact SQ8-GT for diagnostic reporting alongside FP32-GT
    gts_sq8_full = {}
    nq_all = len(Q8_all)
    for v in samp:
        gids = np.ascontiguousarray(vers[v], dtype=np.int32)
        oi = np.empty((nq_all, 10), dtype=np.int32); od = np.empty((nq_all, 10), dtype=np.float32)
        nd = np.empty(nq_all, dtype=np.uint64); qs = np.empty(nq_all, dtype=np.float64)
        L.espalier_run_sq8_exact(
            X8.ctypes.data_as(c_u8), dim, gids.ctypes.data_as(c_i32), len(gids),
            Q8_all.ctypes.data_as(c_u8), nq_all, 10, args.threads,
            oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
            nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d),
        )
        gts_sq8_full[v] = oi

    q8_cal_map, q8_test_map = {}, {}
    gt_fp32_cal_map, gt_fp32_test_map = {}, {}
    gt_sq8_cal_map, gt_sq8_test_map = {}, {}
    split_fp_map, gt_fp_map = {}, {}
    for v in samp:
        cal_idx = np.asarray(qsplits[v]["cal_idx"], dtype=np.int64)
        test_idx = np.asarray(qsplits[v]["test_idx"], dtype=np.int64)
        q8_cal_map[v] = np.ascontiguousarray(Q8_all[cal_idx], dtype=np.uint8)
        q8_test_map[v] = np.ascontiguousarray(Q8_all[test_idx], dtype=np.uint8)
        gt_fp32_cal_map[v] = np.ascontiguousarray(gts_fp32_full[v][cal_idx], dtype=np.int32)
        gt_fp32_test_map[v] = np.ascontiguousarray(gts_fp32_full[v][test_idx], dtype=np.int32)
        gt_sq8_cal_map[v] = np.ascontiguousarray(gts_sq8_full[v][cal_idx], dtype=np.int32)
        gt_sq8_test_map[v] = np.ascontiguousarray(gts_sq8_full[v][test_idx], dtype=np.int32)
        split_fp_map[v] = RC.qsplits_fingerprint(qsplits, [v])
        gt_fp_map[v] = RC.gts_fingerprint(gts_fp32_full, [v])

    work_dir = tempfile.mkdtemp(prefix=f"r6_sq8_{scope_tag}_")
    try:
        x_fp32_npy, _ = RC.ensure_x_npy(scope, work_dir)
        x8_npy = os.path.join(work_dir, "X8.npy")
        np.save(x8_npy, X8)
        a2_gp_path = u_af["union_graph_path"]

        a2_sq8 = eval_sq8_arm_in_child(
            x_fp32_npy, x8_npy, scope, [(0, len(spine) - 1)], spine, branches_of, samp,
            q8_cal_map, q8_test_map, gt_fp32_cal_map, gt_fp32_test_map, gt_sq8_cal_map, gt_sq8_test_map,
            sq8_union_ref, threads=args.threads, graph_cache_dir=graph_cache_dir,
            split_fp_map=split_fp_map, gt_fp_map=gt_fp_map, sq8_id=sq8_id,
        )
        a2_ef_map = {v: a2_sq8["per"][v]["ef"] for v in samp}

        def eval_paired_arm(seg_spans):
            return eval_sq8_arm_in_child(
                x_fp32_npy, x8_npy, scope, seg_spans, spine, branches_of, samp,
                q8_cal_map, q8_test_map, gt_fp32_cal_map, gt_fp32_test_map, gt_sq8_cal_map, gt_sq8_test_map,
                sq8_union_ref, threads=args.threads, a2_gp_path=a2_gp_path, a2_ef_map=a2_ef_map,
                graph_cache_dir=graph_cache_dir, split_fp_map=split_fp_map, gt_fp_map=gt_fp_map,
                sq8_id=sq8_id,
            )

        wdp_sq8 = RC.solve_within_afull_budget(
            lambda cmax: B2.solve_weighted_dp_grp_cpp(bi, cmax, alpha=0.85),
            args.budget, n_union, sq8_vec_bytes, sq8_gbytes, gpn, sq8_union_ref,
            spine, branches_of, vers, lambda sol: eval_paired_arm(sol["segs"]),
        )
        mm_sq8 = RC.solve_within_afull_budget(
            lambda cmax: B2.solve_minmax_cpp(bi["U_mat"], bi["M_mat"], cmax),
            args.budget, n_union, sq8_vec_bytes, sq8_gbytes, gpn, sq8_union_ref,
            spine, branches_of, vers, lambda sol: eval_paired_arm(sol["segs"]),
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    def summarize_speedup(arm_d, ref_d):
        all_spds = [arm_d["per"][v].get("paired_speedup_vs_a2", ref_d["per"][v]["ms_med"] / max(1e-9, arm_d["per"][v]["ms_med"])) for v in samp]
        all_a2_ms = [arm_d["per"][v].get("paired_a2_ms_med", ref_d["per"][v]["ms_med"]) for v in samp]
        all_arm_ms = [arm_d["per"][v]["ms_med"] for v in samp]

        matched_v = [v for v in samp if (not arm_d["per"][v]["miss"]) and (not ref_d["per"][v]["miss"])]
        m_spds = [arm_d["per"][v].get("paired_speedup_vs_a2", ref_d["per"][v]["ms_med"] / max(1e-9, arm_d["per"][v]["ms_med"])) for v in matched_v]
        m_a2_ms = [arm_d["per"][v].get("paired_a2_ms_med", ref_d["per"][v]["ms_med"]) for v in matched_v]
        m_arm_ms = [arm_d["per"][v]["ms_med"] for v in matched_v]

        return {
            "n_total_vers": len(samp),
            "n_miss_fp32_cal_arm": sum(1 for v in samp if arm_d["per"][v]["miss"]),
            "n_miss_fp32_cal_a2": sum(1 for v in samp if ref_d["per"][v]["miss"]),
            "n_matched_qualified": len(matched_v),
            "matched_qualified_speedup": {
                "med_per_ver_speedup_vs_a2": round(float(np.median(m_spds)), 4) if m_spds else None,
                "p95_per_ver_speedup_vs_a2": round(RC.p95_linear(m_spds), 4) if m_spds else None,
                "ratio_of_medians_a2_over_arm": round(float(np.median(m_a2_ms)) / max(1e-9, float(np.median(m_arm_ms))), 4) if m_spds else None,
                "ratio_of_p95_a2_over_arm": round(RC.p95_linear(m_a2_ms) / max(1e-9, RC.p95_linear(m_arm_ms)), 4) if m_spds else None,
            },
            "all_versions_speedup": {
                "med_per_ver_speedup_vs_a2": round(float(np.median(all_spds)), 4),
                "p95_per_ver_speedup_vs_a2": round(RC.p95_linear(all_spds), 4),
                "ratio_of_medians_a2_over_arm": round(float(np.median(all_a2_ms)) / max(1e-9, float(np.median(all_arm_ms))), 4),
                "ratio_of_p95_a2_over_arm": round(RC.p95_linear(all_a2_ms) / max(1e-9, RC.p95_linear(all_arm_ms)), 4),
            },
            "fp32_test_recall_med": round(float(np.median([arm_d["per"][v]["recall_fp32_test"] for v in samp])), 5),
            "sq8_test_recall_med": round(float(np.median([arm_d["per"][v]["recall_sq8_test"] for v in samp])), 5),
        }

    out = {
        "part": "R6",
        "scope": scope["name"],
        "dim": 384,
        "budget": args.budget,
        "exact_cap_bytes": int(exact_cap_b),
        "topology_built_in": "fp32",
        "search_quantization": "sq8_isotropic_corpus_only",
        "sq8_quantizer_params": {
            "vmin": sq8_vmin,
            "scale": sq8_scale,
            "state_bytes": B2.SQ8_QUANTIZER_STATE_BYTES,
            "fit_on": "corpus_X_only",
        },
        "sq8_union_bytes_ref": sq8_union_ref,
        "sq8_union_graph_digest": u_af["union_graph_digest"],
        "sq8_union_afull_denom": u_af,
        "arms": {
            "A2_inline": a2_sq8,
            "Espalier_WDP": wdp_sq8,
            "Espalier_MM": mm_sq8,
        },
        "summary": {
            "A2_n_miss_fp32_cal": sum(1 for v in samp if a2_sq8["per"][v]["miss"]),
            "Espalier_WDP_vs_A2": summarize_speedup(wdp_sq8, a2_sq8),
            "Espalier_MM_vs_A2": summarize_speedup(mm_sq8, a2_sq8),
        },
        "manifest": manifest,
        "complete": True,
    }
    assert _validate_r6_complete(
        out, u_af["union_graph_digest"], samp,
        graph_cache_dir=graph_cache_dir, scope=scope, spine=spine,
        branches_of=branches_of, threads=args.threads, data_fp=data_fp,
    ), "R6 final validation failed!"
    RC.atomic_save_json(out_path, out)
    print(f"R6_DONE {out_path} summary={out['summary']}", flush=True)


if __name__ == "__main__":
    main()
