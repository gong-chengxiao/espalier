#!/usr/bin/env python3
"""Throughput of a mixed-version query stream on 32 threads, the peak memory of a segment split and of a compaction, and the
cumulative maintenance work of a whole history. Streams contain the versions that reach the recall target in all designs.
"""
from __future__ import annotations
import argparse
from typing import Optional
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
ABSENT_SLOT = np.int32(-2147483648)


def _reset_vm_hwm() -> bool:
    """Reset Linux kernel VmHWM to current VmRSS so VmHWM isolates the exact transition window."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5\n")
        return True
    except OSError:
        return False


def _read_effective_mem_available_bytes() -> int:
    """Cgroup-aware available RAM: min(/proc/meminfo MemAvailable, cgroup memory limit - current)."""
    mem_avail = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") * 0.5)
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    mem_avail = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    # Cgroup v2
    try:
        if os.path.exists("/sys/fs/cgroup/memory.max") and os.path.exists("/sys/fs/cgroup/memory.current"):
            mx = open("/sys/fs/cgroup/memory.max").read().strip()
            if mx != "max":
                lim = int(mx)
                cur = int(open("/sys/fs/cgroup/memory.current").read().strip())
                mem_avail = min(mem_avail, max(0, lim - cur))
    except (OSError, ValueError):
        pass
    # Cgroup v1
    try:
        p_lim = "/sys/fs/cgroup/memory/memory.limit_in_bytes"
        p_cur = "/sys/fs/cgroup/memory/memory.usage_in_bytes"
        if os.path.exists(p_lim) and os.path.exists(p_cur):
            lim = int(open(p_lim).read().strip())
            cur = int(open(p_cur).read().strip())
            if lim < (1 << 60):
                mem_avail = min(mem_avail, max(0, lim - cur))
    except (OSError, ValueError):
        pass
    return int(mem_avail)


def _read_mem_available_bytes() -> int:
    return _read_effective_mem_available_bytes()


def build_mixed_stream(scope: dict, candidate_vers: list[str], qsplits: dict, gts_full: dict,
                       n_stream: int = 20000, weights: list[float] | None = None, seed: int = 2026) -> dict:
    """Create a deterministic mixed-version query stream drawn strictly from Q_test over `candidate_vers`."""
    assert len(candidate_vers) > 0, "Empty candidate_vers for mixed stream"
    rng = np.random.default_rng(seed)
    probs = None
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        assert len(w) == len(candidate_vers) and np.all(w > 0), "All real-weighted candidates must have weight > 0"
        probs = w / w.sum()

    v_choices = rng.choice(len(candidate_vers), size=n_stream, replace=True, p=probs)
    q_ver_names = [candidate_vers[int(i)] for i in v_choices.tolist()]
    active_vers = sorted(set(q_ver_names))

    q_blocks = []
    gt_blocks = []
    v_offsets = {}
    cur = 0
    for v in active_vers:
        _, qt, _, gt_t = RC.get_version_queries_and_gt(scope, v, qsplits[v], gts_full[v])
        v_offsets[v] = (cur, len(qt))
        q_blocks.append(qt)
        gt_blocks.append(gt_t)
        cur += len(qt)
    Q_pool = np.ascontiguousarray(np.vstack(q_blocks), dtype=np.float32)
    GT_pool = np.ascontiguousarray(np.vstack(gt_blocks), dtype=np.int32)

    q_vec_idx = np.empty(n_stream, dtype=np.int32)
    for i, v in enumerate(q_ver_names):
        off, cnt = v_offsets[v]
        q_vec_idx[i] = off + int(rng.integers(0, cnt))
    return {
        "Q_pool": Q_pool,
        "GT_pool": GT_pool,
        "q_ver_names": q_ver_names,
        "q_vec_idx": q_vec_idx,
        "active_vers": active_vers,
        "n_candidate_vers": len(candidate_vers),
        "n_unique_stream_vers": len(active_vers),
    }


def bench_mixed_stream_segments_v2(
    X: np.ndarray, built_segs: list, ver_to_seg: dict, ef_map: dict, miss_map: dict,
    stream: dict, threads: int = 32, k: int = 10,
) -> dict:
    """Dispatch a 32-thread mixed-version stream via C++ espalier_run_mixed_stream_v2."""
    L = B2.lib()
    n_graphs = len(built_segs)
    n_stream = len(stream["q_vec_idx"])
    Q_pool = stream["Q_pool"]
    GT_pool = stream["GT_pool"]
    q_vec_idx = stream["q_vec_idx"]
    dim = int(X.shape[1])

    g_arr = (ctypes.c_void_p * n_graphs)()
    v_arr = (ctypes.c_void_p * n_graphs)()
    for s, (gp, meta) in enumerate(built_segs):
        g_arr[s] = ctypes.c_void_p(gp)
        v_arr[s] = ctypes.c_void_p(meta["vis_ptr"])

    q_seg_idx = np.empty(n_stream, dtype=np.int32)
    q_slot = np.empty(n_stream, dtype=np.int32)
    q_ef = np.empty(n_stream, dtype=np.int32)
    n_miss_q = 0
    for i, v in enumerate(stream["q_ver_names"]):
        s = ver_to_seg[v]
        q_seg_idx[i] = s
        q_slot[i] = int(built_segs[s][1]["slot_map"][v])
        q_ef[i] = max(16, int(ef_map[v]))
        if miss_map.get(v, False):
            n_miss_q += 1

    oi = np.empty((n_stream, k), dtype=np.int32)
    od = np.empty((n_stream, k), dtype=np.float32)
    nd = np.empty(n_stream, dtype=np.uint64)
    wsecs = ctypes.c_double()
    act_th = ctypes.c_int32()

    L.espalier_run_mixed_stream_v2(
        g_arr, v_arr, n_graphs, X.ctypes.data_as(c_f), dim,
        Q_pool.ctypes.data_as(c_f), min(128, n_stream),
        q_vec_idx.ctypes.data_as(c_i32), q_seg_idx.ctypes.data_as(c_i32),
        q_slot.ctypes.data_as(c_i32), q_ef.ctypes.data_as(c_i32),
        k, threads, oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
        nd.ctypes.data_as(c_u64), ctypes.byref(wsecs), ctypes.byref(act_th),
    )

    qps_reps = []
    real_threads_seen = []
    for _ in range(RC.REPS):
        L.espalier_run_mixed_stream_v2(
            g_arr, v_arr, n_graphs, X.ctypes.data_as(c_f), dim,
            Q_pool.ctypes.data_as(c_f), n_stream,
            q_vec_idx.ctypes.data_as(c_i32), q_seg_idx.ctypes.data_as(c_i32),
            q_slot.ctypes.data_as(c_i32), q_ef.ctypes.data_as(c_i32),
            k, threads, oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
            nd.ctypes.data_as(c_u64), ctypes.byref(wsecs), ctypes.byref(act_th),
        )
        qps_reps.append(n_stream / max(1e-9, float(wsecs.value)))
        real_threads_seen.append(int(act_th.value))

    gt_stream = GT_pool[q_vec_idx]
    rec = RC.recall_at_k(oi, gt_stream, k)
    return {
        "n_stream": n_stream,
        "n_candidate_vers": stream["n_candidate_vers"],
        "n_unique_stream_vers": stream["n_unique_stream_vers"],
        "n_stream_queries_from_miss_versions": int(n_miss_q),
        "requested_threads": int(threads),
        "actual_threads": int(min(real_threads_seen)),
        "qps_med": round(float(np.median(qps_reps)), 2),
        "qps_max": round(float(max(qps_reps)), 2),
        "qps_reps": [round(x, 2) for x in qps_reps],
        "stream_recall_test": round(rec, 5),
        "ndist_med": float(np.median(nd)),
    }


def bench_mixed_stream_a6_v2(
    X: np.ndarray, epoch_objs: list, ver_to_epoch: dict, ef_map: dict, miss_map: dict,
    stream: dict, threads: int = 32, k: int = 10,
) -> dict:
    """Dispatch a 32-thread mixed-version stream for A6birth via espalier_run_mixed_stream_a6_v2."""
    L = B2.lib()
    n_ep = len(epoch_objs)
    n_stream = len(stream["q_vec_idx"])
    Q_pool = stream["Q_pool"]
    GT_pool = stream["GT_pool"]
    q_vec_idx = stream["q_vec_idx"]
    dim = int(X.shape[1])

    ep_g = (ctypes.c_void_p * n_ep)()
    ep_v = (ctypes.c_void_p * n_ep)()
    for e, (gp, meta) in enumerate(epoch_objs):
        ep_g[e] = ctypes.c_void_p(gp if gp is not None else 0)
        ep_v[e] = ctypes.c_void_p(meta["vis_ptr"] if meta is not None else 0)

    q_emax = np.empty(n_stream, dtype=np.int32)
    q_ef = np.empty(n_stream, dtype=np.int32)
    q_ep_slots = np.full((n_stream, n_ep), ABSENT_SLOT, dtype=np.int32)
    n_miss_q = 0
    for i, v in enumerate(stream["q_ver_names"]):
        em = ver_to_epoch[v]
        q_emax[i] = em
        q_ef[i] = max(16, int(ef_map[v]))
        if miss_map.get(v, False):
            n_miss_q += 1
        for e in range(em + 1):
            gp, meta = epoch_objs[e]
            if gp is not None and meta is not None and v in meta["slot_map"]:
                q_ep_slots[i, e] = np.int32(meta["slot_map"][v])

    oi = np.empty((n_stream, k), dtype=np.int32)
    od = np.empty((n_stream, k), dtype=np.float32)
    nd = np.empty(n_stream, dtype=np.uint64)
    wsecs = ctypes.c_double()
    act_th = ctypes.c_int32()

    L.espalier_run_mixed_stream_a6_v2(
        ep_g, ep_v, n_ep, X.ctypes.data_as(c_f), dim,
        Q_pool.ctypes.data_as(c_f), min(128, n_stream),
        q_vec_idx.ctypes.data_as(c_i32), q_emax.ctypes.data_as(c_i32), q_ef.ctypes.data_as(c_i32),
        q_ep_slots.ctypes.data_as(c_i32), k, threads,
        oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
        nd.ctypes.data_as(c_u64), ctypes.byref(wsecs), ctypes.byref(act_th),
    )

    qps_reps = []
    real_threads_seen = []
    for _ in range(RC.REPS):
        L.espalier_run_mixed_stream_a6_v2(
            ep_g, ep_v, n_ep, X.ctypes.data_as(c_f), dim,
            Q_pool.ctypes.data_as(c_f), n_stream,
            q_vec_idx.ctypes.data_as(c_i32), q_emax.ctypes.data_as(c_i32), q_ef.ctypes.data_as(c_i32),
            q_ep_slots.ctypes.data_as(c_i32), k, threads,
            oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
            nd.ctypes.data_as(c_u64), ctypes.byref(wsecs), ctypes.byref(act_th),
        )
        qps_reps.append(n_stream / max(1e-9, float(wsecs.value)))
        real_threads_seen.append(int(act_th.value))

    rec = RC.recall_at_k(oi, GT_pool[q_vec_idx], k)
    return {
        "n_stream": n_stream,
        "n_candidate_vers": stream["n_candidate_vers"],
        "n_unique_stream_vers": stream["n_unique_stream_vers"],
        "n_stream_queries_from_miss_versions": int(n_miss_q),
        "requested_threads": int(threads),
        "actual_threads": int(min(real_threads_seen)),
        "qps_med": round(float(np.median(qps_reps)), 2),
        "qps_max": round(float(max(qps_reps)), 2),
        "qps_reps": [round(x, 2) for x in qps_reps],
        "stream_recall_test": round(rec, 5),
        "ndist_med": float(np.median(nd)),
    }


# ----------------------------------------------------------------------------
# Isolated Peak Memory Workers Over Each REAL Transition's Own Window
# ----------------------------------------------------------------------------
def _layout_digest(m) -> str:
    """Identity of a LiveOnlineManager's resident layout: ordered segments, each by its
    ordered versions, spine, branch map, branch-segment flag, sizes and retained-gid digest."""
    h = hashlib.sha256()
    for sg in m.segs:
        br = sorted((str(k), tuple(map(str, v))) for k, v in (sg.get("branches") or {}).items())
        h.update(repr((tuple(sg["vers"]), tuple(sg.get("spine") or ()), br, bool(sg.get("is_branch_seg")),
                       tuple(int(x) for x in (sg.get("sizes") or ())),
                       RC.gids_digest(sg["union"]))).encode())
        h.update(b";")
    return h.hexdigest()[:24]


def _child_peak_cut_worker(job_pkl: str, res_pkl: str):
    """Isolated child measuring transient peak memory over the FIRST REAL VERIFIED LiveOnlineManager cut window
    (verifies mgr.n_cuts actually increments after admission; never mislabels a vetoed candidate as natural!)."""
    with open(job_pkl, "rb") as f:
        job = pickle.load(f)
    L = B2.lib()
    X = np.load(job["x_npy_path"], mmap_mode="r")
    if X.dtype != np.float32 or not X.flags["C_CONTIGUOUS"]:
        X = np.ascontiguousarray(X, dtype=np.float32)
    n_union, dim = int(X.shape[0]), int(X.shape[1])
    step = max(1, 4096 // (dim * 4))
    _ = float(X[::step, 0].sum())

    vers = job["vers"]
    spine = job["spine"]
    branches_of = job["branches_of"]
    scope_name = job.get("scope_name", "")
    threads = int(job["threads"])
    union_bytes_ref = int(job["union_bytes_ref"])
    s_cut = 0.72 if dim == 384 else 0.85

    gc.collect()
    RC.malloc_trim_now()
    rss_base_kb, _ = RC.read_rss_kb()

    ix0, gp0, _, gp0_parts, _, _ = RC.build_graph_cpp(X, vers[spine[0]], threads=threads)
    L.l3_hnsw_free(ix0)
    L.l3_graph_free(gp0)
    gpn0 = gp0_parts["graph_bytes"] / max(1, len(vers[spine[0]]))

    events = build_event_stream({"name": scope_name}, spine, branches_of)
    spine_pos = {sv: i for i, sv in enumerate(spine)}

    # Two replays of the same shared event stream:
    #  1. RSS / wall replay: observer OFF throughout, no probe before the event; every spine event is its own
    #     window (gc + malloc_trim + VmHWM reset), and the first event whose append_spine increments n_cuts is kept.
    #     Nothing measurement-only runs inside the window; admission work does.
    #  2. Counted-A_full replay on a fresh manager to the same event index, numerator-only observer at that event.
    #     Whether replay 2 executed the same transition is reported (32-thread builds are not byte-deterministic).
    def _new_mgr(sc):
        m = RC.LiveOnlineManager(
            X, dim, beta=0.20, s_cut=sc, coalesce_policy="min_penalty",
            threads=threads, graph_bytes_per_node_est=gpn0,
        )
        m.observe_mode = "off"
        return _capture_share(m)

    def _apply(m, kind, ev_v, parent_v):
        if kind == "spine":
            m.append_spine(ev_v, vers[ev_v])
        elif kind == "branch_add":
            m.add_branch(ev_v, parent_v, vers[ev_v])
        elif kind == "branch_del":
            m.delete_branch(ev_v)

    natural_cut = False
    cut_executed = False
    did_coalesce = False
    cut_step = -1
    cut_ver = ""
    cut_ev_idx = -1
    forced = False
    pre_share = None
    n_pre_vers = 0
    n_pre_segs = 0
    n_post_segs = 0
    rss_pre_cut_kb = rss_base_kb
    rss_post_cut_kb = rss_base_kb
    hwm_cut_window_kb = rss_base_kb
    hwm_reset_ok = False
    cut_wall_s = 0.0

    _layout = _layout_digest

    def _sig(m, nv, ns, c0, k0, h0, lay0):
        # Transition signature: cut, coalesce count, ordered coalesce actions with segment indices, segment counts,
        # and the pre- and post-transition layout identities (so equal indices name the same segments)
        return (m.n_cuts - c0, m.n_coalesces - k0,
                tuple((a, int(i)) for a, i, _ in m.coalesce_pair_history[h0:]), nv, ns, len(m.segs),
                lay0, _layout(m))

    def _capture_share(m):
        # The cut predicate's own share, recorded as a scalar 
        orig_pred = m._should_attempt_spine_cut

        def _pred(arr, _o=orig_pred, _m=m):
            r = _o(arr)
            _m._r5_last_share = float(r[1])
            return r
        m._should_attempt_spine_cut = _pred
        m._r5_last_share = None
        return m

    def _window(m, kind, ev_v, parent_v):
        lay0 = _layout(m)
        m._r5_last_share = None
        gc.collect()
        RC.malloc_trim_now()
        r_pre, _ = RC.read_rss_kb()
        nv, ns, c0, k0, h0 = len(m.ver_to_seg), len(m.segs), m.n_cuts, m.n_coalesces, len(m.coalesce_pair_history)
        ok = _reset_vm_hwm()
        t0 = time.perf_counter()
        _apply(m, kind, ev_v, parent_v)
        wall = time.perf_counter() - t0
        r_post, hwm = RC.read_rss_kb()
        return {"rss_pre": r_pre, "rss_post": r_post, "hwm": hwm, "hwm_ok": ok, "wall": wall,
                "n_pre_vers": nv, "n_pre_segs": ns, "cut": m.n_cuts == c0 + 1, "coal": m.n_coalesces > k0,
                "n_post_segs": len(m.segs), "sig": _sig(m, nv, ns, c0, k0, h0, lay0), "share": m._r5_last_share}

    def _nj(x):
        return json.loads(json.dumps(x))

    def _counted(target_sig, ev_idx, ver, was_forced, max_attempts=5):
        """Replay 2: counted A_full of the same transition (numerator-only observer at the cut event). Reported only
        if its transition signature equals the RSS replay's (32-thread builds are not byte-deterministic)."""
        r = {"af_pre": None, "af_post": None, "peak_b": 0, "same": False, "attempts": 0, "sigs": []}
        while target_sig is not None and not r["same"] and r["attempts"] < max_attempts:
            r["attempts"] += 1
            m2 = _new_mgr(0.0 if was_forced else s_cut)
            try:
                for kind, ev_v, parent_v in events[:ev_idx]:
                    _apply(m2, kind, ev_v, parent_v)
                if was_forced:
                    m2.s_cut = 1.01
                a_pre = m2.current_afull(use_actual_allocated=True)
                nv, ns, c0, k0, h0 = len(m2.ver_to_seg), len(m2.segs), m2.n_cuts, m2.n_coalesces, len(m2.coalesce_pair_history)
                lay0 = _layout(m2)
                m2.op_peak_afull_bytes = int(a_pre["total_bytes"])
                m2.observe_mode = "bytes"
                m2.append_spine(ver, vers[ver])
                m2.observe_mode = "off"
                sig2 = _nj(_sig(m2, nv, ns, c0, k0, h0, lay0))
                r["sigs"].append(sig2)
                if sig2 == _nj(target_sig):
                    r["same"] = True
                    r["af_pre"] = a_pre
                    r["af_post"] = m2.current_afull(use_actual_allocated=True)
                    r["peak_b"] = max(int(m2.op_peak_afull_bytes), int(r["af_post"]["total_bytes"]))
            finally:
                m2.close()
            gc.collect()
            RC.malloc_trim_now()
        return r

    co = job.get("counted_only")
    if co:
        # Resume path: the saved RSS row stays; only the counted replay of ITS event, forced
        # setting and transition signature is retried.
        rc_ = _counted(co["rss_replay_transition"], int(co["cut_event_index"]), co["cut_version"], bool(co["forced_cut"]))
        afp, afq = rc_["af_pre"], rc_["af_post"]
        out = {
            "counted_replay_same_transition": bool(rc_["same"]),
            "counted_replay_attempts": int(rc_["attempts"]),
            "counted_replay_transitions": rc_["sigs"],
            "pre_cut_afull_bytes": int(afp["total_bytes"]) if afp else None,
            "peak_cut_afull_bytes": int(rc_["peak_b"]) if rc_["same"] else None,
            "post_cut_afull_bytes": int(afq["total_bytes"]) if afq else None,
            "pre_cut_afull_ratio": round(afp["total_bytes"] / max(1, union_bytes_ref), 5) if afp else None,
            "peak_cut_afull_ratio": round(rc_["peak_b"] / max(1, union_bytes_ref), 5) if rc_["same"] else None,
            "post_cut_afull_ratio": round(afq["total_bytes"] / max(1, union_bytes_ref), 5) if afq else None,
            "pre_retained_vecs": int(afp["n_retained_union_vecs"]) if afp else None,
            "post_retained_vecs": int(afq["n_retained_union_vecs"]) if afq else None,
        }
        with open(res_pkl, "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        return

    mgr = _new_mgr(s_cut)
    win = None
    try:
        for ev_i, (kind, ev_v, parent_v) in enumerate(events):
            if kind != "spine":
                _apply(mgr, kind, ev_v, parent_v)
                continue
            w = _window(mgr, kind, ev_v, parent_v)
            if w["cut"]:
                natural_cut = True
                win = w
                cut_ev_idx = ev_i
                cut_ver = ev_v
                cut_step = spine_pos[ev_v]
                break
    finally:
        mgr.close()

    if win is None:
        # No natural cut accepted by admission at s_cut: force a cut at the lowest-share spine step (as before)
        forced = True
        mgr = None
        best_share = 2.0
        best_idx = max(1, len(spine) // 2)
        u_acc = np.ascontiguousarray(np.unique(vers[spine[0]]), dtype=np.int32)
        min_sz = len(u_acc)
        for idx in range(1, len(spine)):
            cs = np.ascontiguousarray(np.unique(vers[spine[idx]]), dtype=np.int32)
            sh = min(min_sz, len(cs)) / max(1, len(np.union1d(u_acc, cs)))
            if sh < best_share:
                best_share = sh
                best_idx = idx
            u_acc = np.union1d(u_acc, cs)
            min_sz = min(min_sz, len(cs))
        del u_acc, cs  # selection arrays released before the window
        cut_step = best_idx
        cut_ver = spine[cut_step]
        cut_ev_idx = next(i for i, e in enumerate(events) if e[0] == "spine" and e[1] == cut_ver)
        mgr = _new_mgr(0.0)
        try:
            for ev_i, (kind, ev_v, parent_v) in enumerate(events[:cut_ev_idx]):
                _apply(mgr, kind, ev_v, parent_v)
            mgr.s_cut = 1.01
            win = _window(mgr, "spine", cut_ver, None)
        finally:
            mgr.close()

    cut_executed = bool(win["cut"])
    pre_share = win["share"]
    did_coalesce = bool(win["coal"])
    n_pre_vers, n_pre_segs, n_post_segs = win["n_pre_vers"], win["n_pre_segs"], win["n_post_segs"]
    rss_pre_cut_kb, rss_post_cut_kb = win["rss_pre"], win["rss_post"]
    hwm_cut_window_kb, hwm_reset_ok, cut_wall_s = win["hwm"], win["hwm_ok"], win["wall"]

    gc.collect()
    RC.malloc_trim_now()
    rss_after_free_kb, _ = RC.read_rss_kb()

    res_c = _counted(win["sig"], cut_ev_idx, cut_ver, forced) if cut_executed else _counted(None, 0, "", False)
    af_pre_cut, af_post_cut = res_c["af_pre"], res_c["af_post"]
    op_peak_window_b = res_c["peak_b"]
    counted_same_transition = res_c["same"]
    counted_attempts = res_c["attempts"]
    counted_sigs = res_c["sigs"]

    if not cut_executed:
        out = {
            "status": "unavailable_admission_vetoed",
            "transition": "real_live_online_cut",
            "retained_vector_convention": "vectors_retained_by_resident_graphs_fp32",
            "shared_event_stream_replayed": True,
            "natural_cut_triggered": False,
            "cut_executed": False,
            "reason": "Admission vetoed attempted segment cut under exact budget cap",
            "attempted_cut_step": int(cut_step),
            "attempted_cut_version": cut_ver,
            "cand_share_at_cut": round(float(pre_share), 5) if pre_share is not None else None,
            "n_pre_versions": int(n_pre_vers),
            "n_pre_segs": int(n_pre_segs),
            "n_post_segs": int(n_post_segs),
            "pre_cut_afull_bytes": None,
            "peak_cut_afull_bytes": None,
            "post_cut_afull_bytes": None,
            "pre_cut_afull_ratio": None,
            "peak_cut_afull_ratio": None,
            "post_cut_afull_ratio": None,
            "window_hwm_mb": None,
            "window_hwm_growth_over_pre_mb": None,
        }
    else:
        out = {
            # The row needs counted memory AND RSS: an unpaired row is kept as partial and is NOT complete
            "status": "ok" if counted_same_transition else "incomplete_counted_replay_diverged",
            "transition": "real_live_online_cut",
            "retained_vector_convention": "vectors_retained_by_resident_graphs_fp32",
            "shared_event_stream_replayed": True,
            "natural_cut_triggered": bool(natural_cut),
            "cut_executed": True,
            "coalesce_during_cut": bool(did_coalesce),
            "cut_step": int(cut_step),
            "cut_version": cut_ver,
            "cand_share_at_cut": round(float(pre_share), 5) if pre_share is not None else None,
            "n_pre_versions": int(n_pre_vers),
            "n_pre_segs": int(n_pre_segs),
            "n_post_segs": int(n_post_segs),
            "pre_retained_vecs": int(af_pre_cut["n_retained_union_vecs"]) if af_pre_cut else None,
            "post_retained_vecs": int(af_post_cut["n_retained_union_vecs"]) if af_post_cut else None,
            "hwm_reset_supported": bool(hwm_reset_ok),
            "pre_cut_afull_bytes": int(af_pre_cut["total_bytes"]) if af_pre_cut else None,
            "peak_cut_afull_bytes": int(op_peak_window_b) if counted_same_transition else None,
            "post_cut_afull_bytes": int(af_post_cut["total_bytes"]) if af_post_cut else None,
            "pre_cut_afull_ratio": round(af_pre_cut["total_bytes"] / max(1, union_bytes_ref), 5) if af_pre_cut else None,
            "peak_cut_afull_ratio": round(op_peak_window_b / max(1, union_bytes_ref), 5) if counted_same_transition else None,
            "post_cut_afull_ratio": round(af_post_cut["total_bytes"] / max(1, union_bytes_ref), 5) if af_post_cut else None,
            "pre_cut_rss_growth_mb": round(max(0, rss_pre_cut_kb - rss_base_kb) / 1024.0, 2),
            "post_cut_rss_growth_mb": round(max(0, rss_post_cut_kb - rss_base_kb) / 1024.0, 2),
            "after_free_rss_growth_mb": round(max(0, rss_after_free_kb - rss_base_kb) / 1024.0, 2),
            "window_hwm_mb": round(hwm_cut_window_kb / 1024.0, 2) if hwm_reset_ok else None,
            "window_hwm_growth_over_pre_mb": round(max(0, hwm_cut_window_kb - rss_pre_cut_kb) / 1024.0, 2) if hwm_reset_ok else None,
            "window_hwm_growth_over_base_mb": round(max(0, hwm_cut_window_kb - rss_base_kb) / 1024.0, 2) if hwm_reset_ok else None,
            "cut_wall_s": round(cut_wall_s, 4),
            "rss_window_observer": "off",
            "afull_from": "separate_counted_replay_bytes_only_observer",
            "forced_cut": bool(forced),
            "cut_event_index": int(cut_ev_idx),
            "counted_replay_same_transition": bool(counted_same_transition),
            "counted_replay_attempts": int(counted_attempts),
            "rss_replay_transition": _nj(win["sig"]),
            "counted_replay_transitions": counted_sigs,
        }
    with open(res_pkl, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)


def _child_peak_compaction_worker(job_pkl: str, res_pkl: str):
    """Isolated child measuring transient peak memory over a REAL async ServingSeg shadow compaction window,
    supporting BOTH dense and packed (twotier16 incl. negative branch slots) visibility, verifying exact
    survivor count & post-swap visible gids, and measuring real C++ pre/dual/post ServingSeg bytes."""
    with open(job_pkl, "rb") as f:
        job = pickle.load(f)
    L = B2.lib()
    X = np.load(job["x_npy_path"], mmap_mode="r")
    if X.dtype != np.float32 or not X.flags["C_CONTIGUOUS"]:
        X = np.ascontiguousarray(X, dtype=np.float32)
    n_union, dim = int(X.shape[0]), int(X.shape[1])
    step = max(1, 4096 // (dim * 4))
    _ = float(X[::step, 0].sum())

    vers = job["vers"]
    spine = job["spine"]
    branches_of = job["branches_of"]
    threads = int(job["threads"])
    union_bytes_ref = int(job["union_bytes_ref"])
    force_packed = bool(job.get("force_packed", False))
    s_cut = 0.72 if dim == 384 else 0.85

    gc.collect()
    RC.malloc_trim_now()
    rss_base_kb, _ = RC.read_rss_kb()

    if force_packed:
        # Exercise a real packed (twotier16) multi-version segment (>= 70 spine versions when available)
        seg_end = min(len(spine), max(70, min(len(spine), 96)))
    else:
        u_acc = np.ascontiguousarray(np.unique(vers[spine[0]]), dtype=np.int32)
        min_sz = len(u_acc)
        seg_end = 1
        for idx in range(1, len(spine)):
            cs = np.ascontiguousarray(np.unique(vers[spine[idx]]), dtype=np.int32)
            if min(min_sz, len(cs)) / max(1, len(np.union1d(u_acc, cs))) < s_cut and idx >= 4:
                seg_end = idx
                break
            u_acc = np.union1d(u_acc, cs)
            min_sz = min(min_sz, len(cs))
            seg_end = idx + 1
        if seg_end < 4:
            seg_end = min(len(spine), max(4, len(spine) // 2))

    sp1 = spine[:seg_end]
    br1 = {s: list(branches_of.get(s, [])) for s in sp1}
    v1_all = list(sp1) + [b for s in sp1 for b in br1[s]]
    u1 = np.unique(np.concatenate([vers[v] for v in v1_all])).astype(np.int32)
    n_pre_retained_vecs = int(len(u1))

    ix1, gp1, g1, _, _, _ = RC.build_graph_cpp(X, u1, threads=threads)
    L.l3_hnsw_free(ix1)
    m1 = B2.build_adaptive_meta(sp1, br1, vers, g1, force_mode=("twotier16" if force_packed else None))
    pre_vis_mode = m1["mode"]
    v2s_map = np.full(len(v1_all), ABSENT_SLOT, dtype=np.int32)
    for vid, vn in enumerate(v1_all):
        v2s_map[vid] = int(m1["slot_map"][vn])
    ss = L.espalier_serving_create(gp1, ctypes.c_void_p(m1["vis_ptr"]), v2s_map.ctypes.data_as(c_i32), len(v1_all))
    m1["vis_ptr"] = 0
    del g1, u1

    gc.collect()
    RC.malloc_trim_now()
    rss_pre_comp_kb, _ = RC.read_rss_kb()

    # Drop oldest 30% of spine versions (+ their branches) via ServingSeg async GC
    keep_start = max(1, int(0.30 * len(sp1)))
    if keep_start >= len(sp1):
        keep_start = max(1, len(sp1) - 1)
    sp_drop_set = set(sp1[:keep_start])
    del_vids = []
    surv_pairs = []
    for vid, vn in enumerate(v1_all):
        is_dropped = (vn in sp_drop_set) or any(vn in br1.get(sv, []) for sv in sp_drop_set)
        if is_dropped:
            del_vids.append(vid)
        else:
            surv_pairs.append((vid, vn))
    del_arr = np.asarray(del_vids, dtype=np.int32)
    exp_surv_u = np.unique(np.concatenate([vers[vn] for _, vn in surv_pairs])).astype(np.int32)
    n_exp_surv_u = int(len(exp_surv_u))
    del exp_surv_u

    # Reset kernel VmHWM strictly BEFORE the real async shadow compaction window!
    hwm_reset_ok = _reset_vm_hwm()
    stage_s = np.zeros(5, dtype=np.float64)
    bg_secs = ctypes.c_double()
    sw_secs = ctypes.c_double()
    rd_q = ctypes.c_int32()
    surv_n = ctypes.c_int32()
    cal_ef = np.zeros(1, dtype=np.int32)
    cal_rec = np.zeros(1, dtype=np.float64)
    cal_ms = np.zeros(1, dtype=np.float64)
    mem_b = np.zeros(9, dtype=np.int64)
    swap_rc = int(L.espalier_serving_op_delete_history_async_ex(
        ss, del_arr.ctypes.data_as(c_i32), len(del_arr),
        X.ctypes.data_as(c_f),
        None, 0, -1, 0,
        None, 0, None, None, None, 10, 0.95,
        16, 128, threads,
        stage_s.ctypes.data_as(c_d), ctypes.byref(bg_secs), ctypes.byref(sw_secs),
        ctypes.byref(rd_q), ctypes.byref(surv_n),
        cal_ef.ctypes.data_as(c_i32), cal_rec.ctypes.data_as(c_d), cal_ms.ctypes.data_as(c_d),
        mem_b.ctypes.data_as(B2.c_i64),
    ))
    rss_post_comp_kb, hwm_comp_window_kb = RC.read_rss_kb()

    # Strictly verify swap succeeded, exact survivor union size, AND exact post-swap visible gids!
    assert swap_rc == 0, f"Shadow compaction swap failed: rc={swap_rc}"
    assert int(surv_n.value) == n_exp_surv_u, (
        f"Shadow compaction survivor count mismatch ({pre_vis_mode}): got {surv_n.value} != expected {n_exp_surv_u}"
    )
    for dvid in del_vids:
        assert int(L.espalier_serving_is_ver_alive(ss, int(dvid))) == 0, f"Deleted vid {dvid} still alive after compaction!"
        assert int(L.espalier_serving_get_visible_gids(ss, int(dvid), None, 0)) == -1
    # Verify exact visible gids for surviving versions (sample up to 24 evenly if very large, always including branches)
    br_surv = [(vid, vn) for vid, vn in surv_pairs if vn not in sp1]
    sp_surv = [(vid, vn) for vid, vn in surv_pairs if vn in sp1]
    check_pairs = list(br_surv[:12])
    if len(sp_surv) <= 16:
        check_pairs.extend(sp_surv)
    else:
        idxs = np.linspace(0, len(sp_surv) - 1, 16, dtype=int).tolist()
        check_pairs.extend(sp_surv[i] for i in sorted(set(idxs)))
    for svid, svn in check_pairs:
        cnt = int(L.espalier_serving_get_visible_gids(ss, int(svid), None, 0))
        assert cnt == len(vers[svn]), f"Surviving vid {svid} ({svn}) count mismatch: {cnt} != {len(vers[svn])}"
        buf = np.empty(cnt, dtype=np.int32)
        L.espalier_serving_get_visible_gids(ss, int(svid), buf.ctypes.data_as(c_i32), cnt)
        assert np.array_equal(buf, vers[svn]), f"Surviving vid {svid} ({svn}) visible gids mismatch after compaction!"

    # ONE retained-vector convention matching cut: vectors retained by resident graphs pre / overlap / post!
    n_dual_retained_vecs = int(n_pre_retained_vecs)
    n_post_retained_vecs = int(surv_n.value)
    pre_vec_b = n_pre_retained_vecs * dim * 4
    dual_vec_b = n_dual_retained_vecs * dim * 4
    post_vec_b = n_post_retained_vecs * dim * 4
    pre_afull_bytes = pre_vec_b + int(mem_b[0]) + int(mem_b[1]) + int(mem_b[2])
    dual_afull_bytes = dual_vec_b + int(mem_b[3]) + int(mem_b[4]) + int(mem_b[5])
    post_afull_bytes = post_vec_b + int(mem_b[6]) + int(mem_b[7]) + int(mem_b[8])

    L.espalier_serving_free(ss)
    del m1
    gc.collect()
    RC.malloc_trim_now()
    rss_after_free_kb, _ = RC.read_rss_kb()

    out = {
        "status": "ok",
        "transition": "real_serving_seg_async_shadow_compaction_packed" if force_packed else "real_serving_seg_async_shadow_compaction",
        "retained_vector_convention": "vectors_retained_by_resident_graphs_fp32",
        "pre_vis_mode": pre_vis_mode,
        "n_pre_versions": len(v1_all),
        "n_deleted_versions": len(del_vids),
        "n_surv_versions": len(surv_pairs),
        "pre_retained_vecs": n_pre_retained_vecs,
        "dual_retained_vecs": n_dual_retained_vecs,
        "post_retained_vecs": n_post_retained_vecs,
        "n_surv_union_nodes": int(surv_n.value),
        "n_expected_surv_union_nodes": int(n_exp_surv_u),
        "survivor_membership_verified": True,
        "n_surv_versions_gid_checked": len(check_pairs),
        "hwm_reset_supported": bool(hwm_reset_ok),
        "pre_comp_afull_bytes": int(pre_afull_bytes),
        "peak_comp_afull_bytes": int(dual_afull_bytes),
        "post_comp_afull_bytes": int(post_afull_bytes),
        "serving_bytes_detail": {
            "pre_vec_bytes": int(pre_vec_b), "pre_graph_bytes": int(mem_b[0]), "pre_vis_bytes": int(mem_b[1]), "pre_route_meta_bytes": int(mem_b[2]),
            "dual_vec_bytes": int(dual_vec_b), "dual_graph_bytes": int(mem_b[3]), "dual_vis_bytes": int(mem_b[4]), "dual_route_meta_bytes": int(mem_b[5]),
            "post_vec_bytes": int(post_vec_b), "post_graph_bytes": int(mem_b[6]), "post_vis_bytes": int(mem_b[7]), "post_route_meta_bytes": int(mem_b[8]),
        },
        "pre_comp_afull_ratio": round(pre_afull_bytes / max(1, union_bytes_ref), 5),
        "peak_comp_afull_ratio": round(dual_afull_bytes / max(1, union_bytes_ref), 5),
        "post_comp_afull_ratio": round(post_afull_bytes / max(1, union_bytes_ref), 5),
        "peak_over_pre_seg_ratio": round(dual_afull_bytes / max(1, pre_afull_bytes), 5),
        "post_over_pre_seg_ratio": round(post_afull_bytes / max(1, pre_afull_bytes), 5),
        "pre_comp_rss_growth_mb": round(max(0, rss_pre_comp_kb - rss_base_kb) / 1024.0, 2),
        "post_comp_rss_growth_mb": round(max(0, rss_post_comp_kb - rss_base_kb) / 1024.0, 2),
        "after_free_rss_growth_mb": round(max(0, rss_after_free_kb - rss_base_kb) / 1024.0, 2),
        "window_hwm_mb": round(hwm_comp_window_kb / 1024.0, 2) if hwm_reset_ok else None,
        "window_hwm_growth_over_pre_mb": round(max(0, hwm_comp_window_kb - rss_pre_comp_kb) / 1024.0, 2) if hwm_reset_ok else None,
        "window_hwm_growth_over_base_mb": round(max(0, hwm_comp_window_kb - rss_base_kb) / 1024.0, 2) if hwm_reset_ok else None,
        "shadow_build_s": round(float(bg_secs.value), 4),
        "swap_s": round(float(sw_secs.value), 6),
    }
    with open(res_pkl, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)


def run_isolated_peak_memory(x_npy_path: str, scope_name: str, vers: dict, spine: list[str], branches_of: dict,
                             union_bytes_ref: int, threads: int = 32, only: Optional[tuple] = None,
                             counted_only: Optional[dict] = None) -> dict:
    base_job = {
        "x_npy_path": x_npy_path, "scope_name": scope_name, "vers": vers, "spine": spine, "branches_of": branches_of,
        "threads": threads, "union_bytes_ref": union_bytes_ref,
    }
    ctx = mp.get_context("spawn")
    out = {}
    specs = [
        ("cut", _child_peak_cut_worker, dict(base_job, counted_only=counted_only)),
        ("shadow_compaction", _child_peak_compaction_worker, dict(base_job, force_packed=False)),
        ("shadow_compaction_packed", _child_peak_compaction_worker, dict(base_job, force_packed=True)),
    ]
    if only is not None:
        specs = [sp for sp in specs if sp[0] in only]
    for key, fn, job in specs:
        with tempfile.TemporaryDirectory(prefix=f"r5_pk_{key}_") as td:
            jp = os.path.join(td, "job.pkl")
            rp = os.path.join(td, "res.pkl")
            with open(jp, "wb") as f:
                pickle.dump(job, f, protocol=pickle.HIGHEST_PROTOCOL)
            p = ctx.Process(target=fn, args=(jp, rp))
            p.start()
            p.join()
            assert p.exitcode == 0, f"Isolated peak worker '{key}' failed: exitcode={p.exitcode}"
            with open(rp, "rb") as f:
                out[key] = pickle.load(f)
    return out


# ----------------------------------------------------------------------------
# Equivalent Cumulative Maintenance Through Publication on Full Event Stream
# ----------------------------------------------------------------------------
def build_event_stream(scope: dict, spine: list[str], branches_of: dict) -> list[tuple]:
    """Deterministic full event stream shared IDENTICALLY by A2_inline, Espalier_online, and A1s_star."""
    is_w1a = scope["name"].startswith("w1a_dag:")
    has_br = is_w1a or any(len(branches_of.get(sv, [])) > 0 for sv in spine)
    events: list[tuple] = []
    pending_del: list[tuple[int, str]] = []
    for step, sv in enumerate(spine):
        events.append(("spine", sv, None))
        if has_br:
            for bi, bv in enumerate(branches_of.get(sv, [])):
                events.append(("branch_add", bv, sv))
                if is_w1a and (bi % 4 != 0):
                    pending_del.append((step + 2, bv))
            if is_w1a and pending_del:
                still = []
                for ds, bv in pending_del:
                    if step >= ds:
                        events.append(("branch_del", bv, None))
                    else:
                        still.append((ds, bv))
                pending_del = still
    return events


def build_qualified_streams(scope: dict, full_streams: dict, qual_set: set, real_vers, real_weights,
                            qsplits: dict, gts_full: dict, n_stream: int) -> dict:
    """ONE construction of the recall-qualified streams, used by the producer (first and second pass) and the
    validator: a stream is reused unchanged when every one of its versions qualifies,
    otherwise redrawn over its qualified versions with its fixed seed, or None when none qualifies."""
    out: dict = {}
    u_all = list(full_streams["uniform"]["active_vers"])
    u_q = [v for v in u_all if v in qual_set]
    if len(u_q) == len(u_all) and u_all:
        out["uniform"] = full_streams["uniform"]
    elif u_q:
        out["uniform"] = build_mixed_stream(scope, u_q, qsplits, gts_full, n_stream=n_stream, seed=2026)
    else:
        out["uniform"] = None
    if "real_weighted" in full_streams:
        rw_v = list(real_vers) if real_vers is not None else list(full_streams["real_weighted"]["active_vers"])
        rw_w = list(real_weights) if real_weights is not None else [1.0] * len(rw_v)
        pairs = [(v, w) for v, w in zip(rw_v, rw_w) if v in qual_set]
        if len(pairs) == len(rw_v) and rw_v:
            out["real_weighted"] = full_streams["real_weighted"]
        elif pairs:
            out["real_weighted"] = build_mixed_stream(
                scope, [p[0] for p in pairs], qsplits, gts_full,
                n_stream=n_stream, weights=[p[1] for p in pairs], seed=2027,
            )
        else:
            out["real_weighted"] = None
    return out


def _pack_ver_mask_u64(gids_ver: np.ndarray, gid_to_lid, n_words: int) -> np.ndarray:
    """Dense per-version bitmask over graph local ids. `gid_to_lid` is a numpy LUT (gid -> lid, -1 if absent;
    vectorized like Espalier's visibility build) or, for the reference/test path, a dict."""
    if isinstance(gid_to_lid, dict):
        mask = np.zeros(n_words, dtype=np.uint64)
        lids = [gid_to_lid[g] for g in gids_ver.tolist() if g in gid_to_lid]
        if lids:
            arr = np.asarray(lids, dtype=np.int64)
            np.bitwise_or.at(mask, arr >> 6, np.uint64(1) << (arr & 63).astype(np.uint64))
        return mask
    g = np.asarray(gids_ver, dtype=np.int64)
    g = g[(g >= 0) & (g < len(gid_to_lid))]
    lids = gid_to_lid[g]
    lids = lids[lids >= 0]
    bits = np.zeros(n_words * 64, dtype=np.bool_)
    bits[lids] = True
    return np.ascontiguousarray(np.packbits(bits, bitorder="little")).view(np.uint64).copy()


def _publish_incremental_dense_vis(L, n_nodes: int, active_ver_order: list[str],
                                   ver_masks: dict[str, np.ndarray], old_vis_ptr: int) -> int:
    """Publish a real C++ SegmentVis* from incrementally maintained bitmasks (O(V * n_words) memcpy)."""
    n_words = max(1, (n_nodes + 63) // 64)
    n_v = len(active_ver_order)
    flat = np.zeros((n_v, n_words), dtype=np.uint64)
    for slot, vn in enumerate(active_ver_order):
        m = ver_masks[vn]
        nw = min(len(m), n_words)
        flat[slot, :nw] = m[:nw]
    ne = np.any(flat != 0, axis=1).astype(np.uint8)
    new_vis = int(L.espalier_vis_create_dense(n_nodes, n_v, n_words, flat.ctypes.data_as(c_u64), ne.ctypes.data_as(c_u8)))
    if old_vis_ptr:
        L.espalier_vis_free(ctypes.c_void_p(old_vis_ptr))
    return new_vis


def _publish_routing_table(L, seg_gps: list[int], seg_vis: list[int],
                           ver_seg_slot: list[tuple[int, int]], old_rt: int) -> int:
    """Publish a real C++ RoutingTable* for all currently active versions."""
    n_v = len(ver_seg_slot)
    vs = np.asarray([x[0] for x in ver_seg_slot] if ver_seg_slot else [0], dtype=np.int32)
    vl = np.asarray([x[1] for x in ver_seg_slot] if ver_seg_slot else [0], dtype=np.int32)
    new_rt = int(L.espalier_routing_create(n_v, vs.ctypes.data_as(c_i32), vl.ctypes.data_as(c_i32)))
    if old_rt:
        L.espalier_routing_free(ctypes.c_void_p(old_rt))
    return new_rt


def measure_cumulative_maintenance(scope: dict, spine: list[str], branches_of: dict,
                                   beta: float = 0.20, threads: int = 32) -> dict:
    """Measure cumulative maintenance work under ONE uniform wall-clock boundary from event receipt
    through valid publication (Graph + BranchRegistry + C++ SegmentVis + C++ RoutingTable) for A2_inline,
    Espalier_online, and A1s_star. For A1s_star, keeps full serving residency whenever effective RAM
    allows; otherwise switches cleanly to labeled sequential build-work-only mode."""
    L = B2.lib()
    X, vers = scope["X"], scope["vers"]
    if X.dtype != np.float32 or not X.flags["C_CONTIGUOUS"]:
        X = np.ascontiguousarray(X, dtype=np.float32)
    dim = int(scope["dim"])
    events = build_event_stream(scope, spine, branches_of)

    # 1. A2_inline: wall-clock timed from event receipt through valid publication on every event
    a2_nodes, a2_dc, a2_graph_s, a2_total_s = 0, 0, 0.0, 0.0
    a2_vis_pubs, a2_rt_pubs = 0, 0
    a2_vis_s = 0.0
    seen = np.zeros(int(X.shape[0]), dtype=np.bool_)
    active_vers_a2: list[str] = []
    ver_masks_a2: dict[str, np.ndarray] = {}
    gid_to_lid_a2 = np.full(int(X.shape[0]), -1, dtype=np.int64)
    gp_a2 = None
    vis_a2 = 0
    rt_a2 = 0
    reg_a2 = L.espalier_branch_reg_create()
    br_ids_a2: dict[str, int] = {}
    next_bid = 1
    try:
        for kind, v, parent_v in events:
            t_ev0 = time.perf_counter()
            if kind in ("spine", "branch_add"):
                cur = np.unique(np.asarray(vers[v], dtype=np.int64))
                new_g = cur[~seen[cur]]
                seen[cur] = True
                if kind == "branch_add":
                    bid = next_bid; next_bid += 1
                    br_ids_a2[v] = bid
                    bs_tmp = ctypes.c_double()
                    L.espalier_op_branch_create(reg_a2, bid, 0, 0, ctypes.byref(bs_tmp))
                if len(new_g):
                    arr = np.asarray(new_g, dtype=np.int32)
                    if gp_a2 is None:
                        ix0, gp_a2, g_gid0, _, bs, dc = RC.build_graph_cpp(X, arr, M=16, efC=128, threads=threads)
                        L.l3_hnsw_free(ix0)
                        a2_graph_s += bs; a2_dc += dc
                        gid_to_lid_a2[np.asarray(g_gid0, dtype=np.int64)] = np.arange(len(g_gid0), dtype=np.int64)
                    else:
                        prev_n = int(L.l3_graph_n(gp_a2))
                        sc = ctypes.c_double(); dc_c = ctypes.c_uint64()
                        L.espalier_graph_insert_points(
                            gp_a2, X.ctypes.data_as(c_f), None, 0,
                            arr.ctypes.data_as(c_i32), len(arr),
                            16, 128, threads, ctypes.byref(sc), ctypes.byref(dc_c),
                        )
                        a2_graph_s += float(sc.value); a2_dc += int(dc_c.value)
                        gid_to_lid_a2[new_g] = prev_n + np.arange(len(new_g), dtype=np.int64)
                    a2_nodes += len(arr)
                n_g = int(L.l3_graph_n(gp_a2))
                n_words = max(1, (n_g + 63) // 64)
                t_v0 = time.perf_counter()
                ver_masks_a2[v] = _pack_ver_mask_u64(vers[v], gid_to_lid_a2, n_words)
                active_vers_a2.append(v)
                vis_a2 = _publish_incremental_dense_vis(L, n_g, active_vers_a2, ver_masks_a2, vis_a2)
                a2_vis_s += time.perf_counter() - t_v0
                rt_a2 = _publish_routing_table(L, [gp_a2], [vis_a2], [(0, s) for s in range(len(active_vers_a2))], rt_a2)
                a2_vis_pubs += 1; a2_rt_pubs += 1
            elif kind == "branch_del":
                bid = br_ids_a2.pop(v, -1)
                ds_tmp = ctypes.c_double()
                L.espalier_op_delete_branch(reg_a2, bid, None, 0, ctypes.byref(ds_tmp))
                ver_masks_a2.pop(v, None)
                if v in active_vers_a2:
                    active_vers_a2.remove(v)
                if gp_a2 is not None and active_vers_a2:
                    n_g = int(L.l3_graph_n(gp_a2))
                    t_v0 = time.perf_counter()
                    vis_a2 = _publish_incremental_dense_vis(L, n_g, active_vers_a2, ver_masks_a2, vis_a2)
                    a2_vis_s += time.perf_counter() - t_v0
                    rt_a2 = _publish_routing_table(L, [gp_a2], [vis_a2], [(0, s) for s in range(len(active_vers_a2))], rt_a2)
                    a2_vis_pubs += 1; a2_rt_pubs += 1
            a2_total_s += time.perf_counter() - t_ev0
    finally:
        if rt_a2:
            L.espalier_routing_free(ctypes.c_void_p(rt_a2))
        if vis_a2:
            L.espalier_vis_free(ctypes.c_void_p(vis_a2))
        if gp_a2 is not None:
            L.l3_graph_free(gp_a2)
        L.espalier_branch_reg_free(reg_a2)
    a2_overhead_pub_s = max(0.0, a2_total_s - a2_graph_s)
    print(f"  [R5-maint] A2_inline done: nodes={a2_nodes} graph_s={a2_graph_s:.2f} overhead_pub_s={a2_overhead_pub_s:.2f} total_s={a2_total_s:.2f}", flush=True)

    # 2. Espalier_online: wall-clock timed from event receipt through the ACTUAL LiveOnlineManager publication path
    #    (reports ACTUAL publication counts, excludes measurement-only peak sampling/builds from
    #     maintenance seconds, and counts budget-decision work consistently across seconds, nodes, and dist_comps!)
    ix0, gp0, _, gp0_parts, _, _ = RC.build_graph_cpp(X, vers[spine[0]], threads=threads)
    L.l3_hnsw_free(ix0); L.l3_graph_free(gp0)
    gpn0 = gp0_parts["graph_bytes"] / max(1, len(vers[spine[0]]))
    def _espalier_replay(observe_mode: str):
        m = RC.LiveOnlineManager(
            X, dim, beta=beta, s_cut=(0.72 if dim == 384 else 0.85),
            coalesce_policy="min_penalty", threads=threads, graph_bytes_per_node_est=gpn0,
        )
        m.observe_mode = observe_mode
        wall = 0.0
        trace = []  # event-keyed decision trace: (event index, version, cuts, promotions, coalesces, segments, actions)
        last = (0, 0, 0, 0)
        h_last = 0
        for ev_i, (kind, v, parent_v) in enumerate(events):
            t_ev0 = time.perf_counter()
            if kind == "spine":
                m.append_spine(v, vers[v])
            elif kind == "branch_add":
                m.add_branch(v, parent_v, vers[v])
            elif kind == "branch_del":
                m.delete_branch(v)
            wall += time.perf_counter() - t_ev0
            cur = (m.n_cuts, m.n_promotions, m.n_coalesces, len(m.segs))
            acts = tuple((a, int(i)) for a, i, _ in m.coalesce_pair_history[h_last:])
            h_last = len(m.coalesce_pair_history)
            if cur != last or acts:
                trace.append((ev_i, v) + cur + (acts,))
                last = cur
        return m, wall, trace

    # Timed replay runs with the peak observer OFF, so every union / bound / cache the
    # manager needs is built on the timed decision path and nothing is subtracted. Exact peaks and cap verdicts
    # come from a second, identical-event replay with the full observer (reported with its decision counts).
    mgr, espalier_raw_wall_s, timed_trace = _espalier_replay("off")
    try:
        in_loop_measure_s = float(mgr.cum_measure_only_s)
        espalier_maint_total_s = espalier_raw_wall_s
        espalier_overhead_pub_s = max(0.0, espalier_maint_total_s - mgr.seg_graph_s - mgr.decision_denom_s)
        timed_counts = {
            "n_vis_publications": int(mgr.n_vis_publications),
            "n_routing_publications": int(mgr.n_routing_publications),
            "nodes_inserted": int(mgr.cum_nodes_inserted),
            "segment_nodes_inserted": int(mgr.seg_nodes_inserted),
            "decision_denom_nodes": int(mgr.decision_denom_nodes),
            "decision_denom_builds": int(mgr.decision_denom_builds),
            "dist_comps": int(mgr.cum_dist_comps),
            "segment_dist_comps": int(mgr.seg_dist_comps),
            "decision_denom_dist_comps": int(mgr.decision_denom_dist_comps),
            "graph_maint_s": round(mgr.seg_graph_s, 3),
            "decision_denom_s": round(mgr.decision_denom_s, 3),
            "vis_pub_s": round(mgr.cum_vis_s, 3),
            "routing_pub_s": round(mgr.cum_routing_s, 3),
            "admission_vis_s": round(mgr.cum_admission_vis_s, 3),
            "n_admission_vis_builds": int(mgr.n_admission_vis_builds),
            "n_cuts": mgr.n_cuts, "n_promotions": mgr.n_promotions, "n_coalesces": mgr.n_coalesces,
            "n_branch_deletes": mgr.n_branch_deletes, "final_segs": len(mgr.segs),
        }
    finally:
        mgr.close()  # release the timed replay before the measurement replay (never both resident)
    mgr_m, _, meas_trace = _espalier_replay("full")
    try:
        mgr_m.finalize_exact_peaks()
        steady_pk = float(mgr_m.steady_peak_afull_ratio)
        op_pk = float(mgr_m.op_peak_afull_ratio)
        meas_cap_steady = bool(mgr_m.cap_ever_exceeded_steady)
        meas_cap_op = bool(mgr_m.cap_ever_exceeded_during_op)
        meas_breaches = (int(mgr_m.confirmed_steady_breaches), int(mgr_m.confirmed_op_breaches))
        meas_counts = [mgr_m.n_cuts, mgr_m.n_promotions, mgr_m.n_coalesces]
    finally:
        mgr_m.close()
    espalier_maint = {
        "measurement_mode": "full_serving_resident_manager_native_publication",
        "comparable_to_full_serving_publication": True,
        "uses_manager_adaptive_visibility": True,
        "measurement_only_work_excluded": True,
        "budget_decision_work_counted_consistently": True,
        "n_events": len(events),
        **timed_counts,
        "vis_publications_per_event": round(timed_counts["n_vis_publications"] / max(1, len(events)), 4),
        "routing_publications_per_event": round(timed_counts["n_routing_publications"] / max(1, len(events)), 4),
        "manager_and_pub_s": round(espalier_overhead_pub_s, 3),
        "non_graph_overhead_s": round(espalier_overhead_pub_s, 3),
        "total_maint_s": round(espalier_maint_total_s, 3),
        "measurement_only_excluded_s": round(in_loop_measure_s, 3),
        "timed_replay_observer": "off",
        "peaks_from": "separate_measurement_replay_full_observer",
        "steady_peak_afull_ratio": round(steady_pk, 5),
        "op_peak_afull_ratio": round(op_pk, 5),
        "cap_ever_exceeded_steady": meas_cap_steady,
        "cap_ever_exceeded_during_op": meas_cap_op,
        "confirmed_steady_breaches": meas_breaches[0],
        "confirmed_op_breaches": meas_breaches[1],
        "measurement_replay_cuts_promotions_coalesces": meas_counts,
        "event_keyed_decision_trace_timed": [list(t[:-1]) + [[list(x) for x in t[-1]]] for t in timed_trace],
        "measurement_replay_same_event_keyed_decisions_and_pairs": bool(meas_trace == timed_trace),
    }
    print(f"  [R5-maint] Espalier_online done: nodes={espalier_maint['nodes_inserted']} (seg={espalier_maint['segment_nodes_inserted']} dec={espalier_maint['decision_denom_nodes']}) "
          f"segs={espalier_maint['final_segs']} vis_pub={espalier_maint['n_vis_publications']} rt_pub={espalier_maint['n_routing_publications']} "
          f"graph_s={espalier_maint['graph_maint_s']:.2f} dec_s={espalier_maint['decision_denom_s']:.2f} "
          f"mgr_pub_s={espalier_maint['manager_and_pub_s']:.2f} total_s={espalier_maint['total_maint_s']:.2f} "
          f"(meas_excl={espalier_maint['measurement_only_excluded_s']:.2f}s) "
          f"steady_pk={espalier_maint['steady_peak_afull_ratio']:.4f}x op_pk={espalier_maint['op_peak_afull_ratio']:.4f}x", flush=True)

    # 3. A1s_star: keep FULL serving residency (real live Graph* + SegmentVis* + valid RoutingTable*) whenever
    #    cgroup-aware effective RAM allows; otherwise fall back to EXPLICITLY LABELED sequential build-work-only!
    SAFETY_MARGIN_B = 4 * 1024 * 1024 * 1024
    a1s_nodes, a1s_dc, a1s_graph_s, a1s_total_s, a1s_vers_built = 0, 0, 0.0, 0.0, 0
    a1s_vis_pubs, a1s_rt_pubs = 0, 0
    a1s_vis_s = 0.0
    a1s_vis_build_s = 0.0
    reg_a1s = L.espalier_branch_reg_create()
    br_ids_a1s: dict[str, int] = {}
    next_bid_a1s = 1
    live_a1s: dict[str, tuple[int, int]] = {}  # v -> (gp, vis_ptr)
    active_a1s_vers: list[str] = []
    rt_a1s = 0
    full_resident = True
    residency_switch_event = None
    try:
        for ev_idx, (kind, v, _) in enumerate(events):
            if full_resident and _read_effective_mem_available_bytes() < SAFETY_MARGIN_B:
                # Full serving residency infeasible in RAM -> release retained graphs & label explicitly!
                full_resident = False
                residency_switch_event = int(ev_idx)
                for gp_old, vp_old in live_a1s.values():
                    L.l3_graph_free(gp_old)
                    L.espalier_vis_free(ctypes.c_void_p(vp_old))
                live_a1s.clear()
                if rt_a1s:
                    L.espalier_routing_free(ctypes.c_void_p(rt_a1s))
                    rt_a1s = 0
                gc.collect()
                RC.malloc_trim_now()

            t_ev0 = time.perf_counter()
            if kind in ("spine", "branch_add"):
                arr = vers[v]
                ix, gp, _, _, bs, dc = RC.build_graph_cpp(X, arr, M=16, efC=128, threads=threads)
                L.l3_hnsw_free(ix)
                a1s_nodes += len(arr)
                a1s_dc += dc
                a1s_graph_s += bs
                a1s_vers_built += 1
                if kind == "branch_add":
                    bid = next_bid_a1s; next_bid_a1s += 1
                    br_ids_a1s[v] = bid
                    bs_tmp = ctypes.c_double()
                    L.espalier_op_branch_create(reg_a1s, bid, 0, 0, ctypes.byref(bs_tmp))
                t_v0 = time.perf_counter()
                vis_u = int(L.espalier_vis_create_unfiltered(len(arr)))
                if full_resident:
                    a1s_vis_s += time.perf_counter() - t_v0
                else:
                    a1s_vis_build_s += time.perf_counter() - t_v0
                active_a1s_vers.append(v)
                if full_resident:
                    a1s_vis_pubs += 1
                    live_a1s[v] = (gp, vis_u)
                    seg_gps = [live_a1s[av][0] for av in active_a1s_vers]
                    seg_vis = [live_a1s[av][1] for av in active_a1s_vers]
                    rt_a1s = _publish_routing_table(L, seg_gps, seg_vis, [(i, 0) for i in range(len(active_a1s_vers))], rt_a1s)
                    a1s_rt_pubs += 1
                else:
                    L.espalier_vis_free(ctypes.c_void_p(vis_u))
                    L.l3_graph_free(gp)
            elif kind == "branch_del":
                bid = br_ids_a1s.pop(v, -1)
                ds_tmp = ctypes.c_double()
                L.espalier_op_delete_branch(reg_a1s, bid, None, 0, ctypes.byref(ds_tmp))
                if v in active_a1s_vers:
                    active_a1s_vers.remove(v)
                if full_resident:
                    old_pair = live_a1s.pop(v, None)
                    if old_pair:
                        L.l3_graph_free(old_pair[0])
                        L.espalier_vis_free(ctypes.c_void_p(old_pair[1]))
                    seg_gps = [live_a1s[av][0] for av in active_a1s_vers]
                    seg_vis = [live_a1s[av][1] for av in active_a1s_vers]
                    rt_a1s = _publish_routing_table(L, seg_gps, seg_vis, [(i, 0) for i in range(len(active_a1s_vers))], rt_a1s)
                    a1s_rt_pubs += 1
            a1s_total_s += time.perf_counter() - t_ev0
    finally:
        for gp_old, vp_old in live_a1s.values():
            L.l3_graph_free(gp_old)
            L.espalier_vis_free(ctypes.c_void_p(vp_old))
        live_a1s.clear()
        if rt_a1s:
            L.espalier_routing_free(ctypes.c_void_p(rt_a1s))
        L.espalier_branch_reg_free(reg_a1s)

    a1s_overhead_pub_s = max(0.0, a1s_total_s - a1s_graph_s)
    a1s_maint = {
        "measurement_mode": "full_serving_resident" if full_resident else "sequential_build_work_only_residency_infeasible",
        "comparable_to_full_serving_publication": bool(full_resident),
        "residency_infeasible_at_event": residency_switch_event,
        "nodes_inserted": int(a1s_nodes),
        "dist_comps": int(a1s_dc),
        "n_vis_publications": int(a1s_vis_pubs),
        "n_routing_publications": int(a1s_rt_pubs),
        "graph_maint_s": round(a1s_graph_s, 3),
        "manager_and_pub_s": round(a1s_overhead_pub_s, 3),
        "non_graph_overhead_s": round(a1s_overhead_pub_s, 3),
        "vis_pub_s": round(a1s_vis_s, 3),
        "vis_build_s": round(a1s_vis_build_s, 3),
        "total_maint_s": round(a1s_total_s, 3),
        "exact_all_versions": True,
        "measured_versions": int(a1s_vers_built),
    }
    print(f"  [R5-maint] A1s_star ({a1s_maint['measurement_mode']}) done: vers={a1s_vers_built} "
          f"nodes={a1s_nodes} graph_s={a1s_graph_s:.2f} total_s={a1s_total_s:.2f}", flush=True)

    return {
        "timing_boundary": "wall_clock_event_receipt_through_valid_publication",
        "publication_contract": "Graph + BranchRegistry + C++ SegmentVis + C++ RoutingTable published after every event (A1s_star labeled separately if full serving residency is infeasible in RAM)",
        "n_events": len(events),
        "n_spine_events": sum(1 for e in events if e[0] == "spine"),
        "n_branch_add_events": sum(1 for e in events if e[0] == "branch_add"),
        "n_branch_del_events": sum(1 for e in events if e[0] == "branch_del"),
        "A2_inline": {
            "measurement_mode": "full_serving_resident",
            "comparable_to_full_serving_publication": True,
            "n_vis_publications": int(a2_vis_pubs),
            "n_routing_publications": int(a2_rt_pubs),
            "nodes_inserted": int(a2_nodes),
            "dist_comps": int(a2_dc),
            "graph_maint_s": round(a2_graph_s, 3),
            "manager_and_pub_s": round(a2_overhead_pub_s, 3),
            "non_graph_overhead_s": round(a2_overhead_pub_s, 3),
            "vis_pub_s": round(a2_vis_s, 3),
            "total_maint_s": round(a2_total_s, 3),
        },
        "Espalier_online": espalier_maint,
        "A1s_star": a1s_maint,
        "espalier_vs_a2_insert_amp": round(espalier_maint["nodes_inserted"] / max(1, a2_nodes), 3),
        "espalier_vs_a2_dist_amp": round(espalier_maint["dist_comps"] / max(1, a2_dc), 3),
    }


def _free_materialized_arm(L, mat: dict):
    if not mat:
        return
    if mat.get("rt"):
        B2.free_routing_table(mat["rt"])
        mat["rt"] = None
    for gp, meta in mat.get("built", []):
        if gp:
            L.l3_graph_free(gp)
        if meta:
            B2.free_meta(meta)
    mat["built"] = []


def _child_a1s_qps_worker(job_pkl: str, res_pkl: str):
    """Isolated child for A1s_star RAM admission (cgroup-aware + measured HWM operation peak),
    calibration, and 32-thread QPS (R5 Major)."""
    with open(job_pkl, "rb") as f:
        job = pickle.load(f)
    L = B2.lib()
    X = np.load(job["x_npy_path"], mmap_mode="r")
    if X.dtype != np.float32 or not X.flags["C_CONTIGUOUS"]:
        X = np.ascontiguousarray(X, dtype=np.float32)
    n_union, dim = int(X.shape[0]), int(X.shape[1])
    step = max(1, 4096 // (dim * 4))
    _ = float(X[::step, 0].sum())

    order = job["order"]
    vers = job["vers"]
    scope_name = job["scope_name"]
    data_fp = job["data_fp"]
    union_bytes_ref = int(job["union_bytes_ref"])
    threads = int(job["threads"])
    graph_cache_dir = job["graph_cache_dir"]
    all_stream_vers = job["all_stream_vers"]
    q_cal_map = job["q_cal_map"]
    gt_cal_map = job["gt_cal_map"]
    split_fp_map = job["split_fp_map"]
    gt_fp_map = job["gt_fp_map"]
    full_streams = job["full_streams"]
    qual_streams = job["qual_streams"]
    qualified_vers_set = set(job["qualified_vers_set"])

    SAFETY_MARGIN_B = 4 * 1024 * 1024 * 1024
    built_a1s = []
    v2s_a1s = {}
    gp_list_a1s, vis_list_a1s, a1s_digests = [], [], []
    a1s_fits = True
    a1s_abort_reason = ""
    measured_max_op_peak_b = 0
    mem_avail_start = _read_effective_mem_available_bytes()
    hwm_reset_supported = _reset_vm_hwm()

    try:
        for idx_v, v in enumerate(order):
            mem_avail_now = _read_effective_mem_available_bytes()
            if mem_avail_now < SAFETY_MARGIN_B + measured_max_op_peak_b:
                a1s_fits = False
                a1s_abort_reason = (
                    f"Effective cgroup/host MemAvailable ({mem_avail_now / (1024**3):.2f} GiB) fell below "
                    f"safety margin (4 GiB) + measured single-build operation peak ({measured_max_op_peak_b / (1024**3):.2f} GiB) "
                    f"after {idx_v}/{len(order)} graphs"
                )
                break
            rss_b0, _ = RC.read_rss_kb()
            if hwm_reset_supported:
                _reset_vm_hwm()
            gp, g_gid, gmeta, _ = RC.get_or_build_cached_graph(
                graph_cache_dir, scope_name, dim, data_fp, X, vers[v], M=16, efC=128, threads=threads,
            )
            rss_b1, hwm_b1 = RC.read_rss_kb()
            op_peak_kb = max(0, (hwm_b1 - rss_b0) if hwm_reset_supported else (rss_b1 - rss_b0))
            measured_max_op_peak_b = max(measured_max_op_peak_b, op_peak_kb * 1024)
            meta = B2.build_adaptive_meta([v], {}, vers, g_gid)
            del g_gid
            built_a1s.append((gp, meta))
            v2s_a1s[v] = idx_v
            gp_list_a1s.append(gp)
            vis_list_a1s.append(int(meta["total_meta_bytes"]))
            a1s_digests.append(gmeta["graph_digest"])

        if a1s_fits:
            rt_a1s_qps = B2.build_routing_table_cpp(order, v2s_a1s, [m for _, m in built_a1s])
            af_a1s = B2.account_afull_cpp(
                n_union, dim, 4, gp_list_a1s, vis_list_a1s,
                routing_bytes=int(rt_a1s_qps["routing_bytes"]),
            )
            af_a1s["ratio"] = round(af_a1s["total_bytes"] / max(1, union_bytes_ref), 6)
            B2.free_routing_table(rt_a1s_qps)

            ef_a1s, rec_a1s, miss_a1s = {}, {}, {}
            for v in all_stream_vers:
                s_i = v2s_a1s[v]
                gp, meta = built_a1s[s_i]
                gd = a1s_digests[s_i]
                vd = meta["vis_sha256"][:24]
                slot_v = int(meta["slot_map"][v]) if meta["mode"] not in ("empty", "unfiltered") else 0
                cpath = RC._cal_cache_path(
                    graph_cache_dir, scope_name, dim, gd, vd, v,
                    split_fp_map[v], gt_fp_map[v], 0.95, elem_bytes=4,
                    search_impl="espalier_vis_search_slot_fp32", slot=slot_v,
                )
                cached = RC.load_cached_cal(cpath, expected_meta={
                    "graph_digest": gd, "vis_digest": vd, "slot": slot_v,
                    "search_impl": "espalier_vis_search_slot_fp32", "ef_grid_sha": RC.EF_GRID_SHA,
                })
                if cached is not None:
                    ef_v, rec_v, is_miss = int(cached["ef"]), float(cached["recall_cal"]), bool(cached["miss"])
                else:
                    Q_cal = q_cal_map[v]
                    gt_cal = gt_cal_map[v]
                    nq_c = len(Q_cal)
                    oi = np.empty((nq_c, 10), dtype=np.int32); od = np.empty((nq_c, 10), dtype=np.float32)
                    nd = np.empty(nq_c, dtype=np.uint64); qs = np.empty(nq_c, dtype=np.float64)
                    ef_v, rec_v, is_miss = RC.calibrate_ef_grid(
                        lambda e: (RC.run_segment_search_once(gp, X, Q_cal, meta, v, e, 10, oi, od, nd, qs, threads),
                                   RC.recall_at_k(oi, gt_cal, 10))[1],
                        0.95,
                    )
                    RC.save_cached_cal(
                        cpath, ef_v, rec_v, is_miss, gd, vd, v,
                        search_impl="espalier_vis_search_slot_fp32", slot=slot_v,
                    )
                ef_a1s[v] = int(ef_v)
                rec_a1s[v] = round(float(rec_v), 5)
                miss_a1s[v] = bool(is_miss)

            a1s_new_misses_in_qual = sorted(v for v in qualified_vers_set if miss_a1s.get(v, False))
            # If A1s* introduces any new miss on qualified_vers_set, evaluate on the intersected subset as well!
            qps_a1s_qual, qps_a1s_full = {}, {}
            for sname, st_full in full_streams.items():
                st_q = qual_streams.get(sname)
                if st_q is st_full:
                    res_s = bench_mixed_stream_segments_v2(X, built_a1s, v2s_a1s, ef_a1s, miss_a1s, st_full, threads=threads)
                    qps_a1s_qual[sname] = res_s
                    qps_a1s_full[sname] = res_s
                else:
                    qps_a1s_full[sname] = bench_mixed_stream_segments_v2(X, built_a1s, v2s_a1s, ef_a1s, miss_a1s, st_full, threads=threads)
                    qps_a1s_qual[sname] = (
                        bench_mixed_stream_segments_v2(X, built_a1s, v2s_a1s, ef_a1s, miss_a1s, st_q, threads=threads)
                        if st_q is not None else None
                    )
            n_miss_a1s = sum(1 for m in miss_a1s.values() if m)
            out = {
                "status": "ok",
                "fits_in_ram": True,
                "isolated_child_admission": True,
                "hwm_reset_supported": bool(hwm_reset_supported),
                "n_segs": len(order),
                "afull": af_a1s,
                "total_bytes": int(af_a1s["total_bytes"]),
                "mem_ratio": af_a1s["ratio"],
                "measured_max_op_peak_bytes": int(measured_max_op_peak_b),
                "mem_available_start_bytes": int(mem_avail_start),
                "mem_available_after_build_bytes": int(_read_effective_mem_available_bytes()),
                "n_calibrated_vers": len(all_stream_vers),
                "n_miss_vers": int(n_miss_a1s),
                "miss_versions": [v for v in all_stream_vers if miss_a1s[v]],
                "a1s_new_misses_in_main_qual": a1s_new_misses_in_qual,
                "per_version_cal": {
                    v: {"ef": ef_a1s[v], "recall_cal": rec_a1s[v], "miss": miss_a1s[v]}
                    for v in all_stream_vers
                },
                "qps": qps_a1s_qual,
                "qps_full_stream_diagnostic": qps_a1s_full,
            }
        else:
            af_partial = B2.account_afull_cpp(n_union, dim, 4, gp_list_a1s, vis_list_a1s) if gp_list_a1s else {}
            out = {
                "status": "ram_admission_aborted",
                "fits_in_ram": False,
                "isolated_child_admission": True,
                "hwm_reset_supported": bool(hwm_reset_supported),
                "measured_n_built": len(built_a1s),
                "n_versions": len(order),
                "measured_bytes_before_abort": int(af_partial.get("total_bytes", 0)),
                "measured_max_op_peak_bytes": int(measured_max_op_peak_b),
                "mem_available_start_bytes": int(mem_avail_start),
                "mem_available_at_abort_bytes": int(_read_effective_mem_available_bytes()),
                "reason": a1s_abort_reason,
            }
    finally:
        for gp, meta in built_a1s:
            L.l3_graph_free(gp)
            B2.free_meta(meta)
        built_a1s.clear()
        gc.collect()
        RC.malloc_trim_now()

    with open(res_pkl, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)


def _compute_qual_stream_id(qual_streams: dict, compared_arms: list[str], qualified_vers_set: set[str]) -> str:
    """Deterministic content hash binding every compared QPS arm row to the EXACT common qualified stream."""
    h = hashlib.sha256()
    h.update(("arms:" + ",".join(sorted(compared_arms)) + "\0").encode())
    h.update(("vers:" + ",".join(sorted(qualified_vers_set)) + "\0").encode())
    for sname in sorted(qual_streams.keys()):
        st = qual_streams.get(sname)
        h.update(f"stream:{sname}:".encode())
        if st is None:
            h.update(b"NONE\0")
        else:
            h.update(f"{len(st['q_vec_idx'])}:".encode())
            h.update("\x1f".join(st["q_ver_names"]).encode())
            h.update(b"\0")
            h.update(np.ascontiguousarray(st["q_vec_idx"], dtype=np.int32).tobytes())
            h.update(b"\0")
    return h.hexdigest()[:24]


def _validate_r5_qps_arm(arm_name: str, row: Optional[dict], expected_stream_names: list[str],
                         expected_stream_vers: list[str], expected_stream_id: str,
                         graph_cache_dir: Optional[str] = None, scope: Optional[dict] = None,
                         spine: Optional[list[str]] = None, branches_of: Optional[dict] = None,
                         threads: int = 32, data_fp: Optional[str] = None,
                         nonempty_streams: Optional[set[str]] = None) -> bool:
    if not isinstance(row, dict):
        return False
    st = row.get("status")
    if arm_name == "A1s_star":
        if st == "ram_admission_aborted":
            return row.get("fits_in_ram") is False and bool(row.get("reason")) and "measured_n_built" in row
        if st != "ok":
            # Unclassified child failures ("isolated_child_failed", etc.) NEVER validate as complete!
            return False
        if row.get("fits_in_ram") is not True:
            return False
    elif arm_name == "D1_best":
        if st == "no_in_budget_candidate":
            return row.get("in_budget") is False and isinstance(row.get("d1_candidates"), list)
        if st != "ok":
            return False
    elif arm_name in ("Espalier_MM_1.20", "Espalier_WDP_1.20"):
        if st == "budget_exceeded_fail":
            return row.get("in_budget") is False and int(row.get("total_bytes", 0)) > int(row.get("exact_cap_120_bytes", 0)) and bool(row.get("arm_graph_digest"))
        if st != "ok":
            return False
    else:
        if st != "ok":
            return False

    # Validate full "ok" QPS arm row
    if int(row.get("total_bytes", 0)) <= 0 or not isinstance(row.get("afull"), dict):
        return False
    pvc = row.get("per_version_cal")
    if not isinstance(pvc, dict) or set(pvc.keys()) != set(expected_stream_vers):
        return False
    qps = row.get("qps")
    if not isinstance(qps, dict) or not set(expected_stream_names).issubset(set(qps.keys())):
        return False
    for sn in expected_stream_names:
        if nonempty_streams is None or sn in nonempty_streams:
            qs = qps.get(sn)
            if not isinstance(qs, dict) or float(qs.get("qps_med", 0.0)) <= 0.0:
                return False
    if expected_stream_id and row.get("qualified_stream_id") != expected_stream_id:
        return False

    eff_dfp = data_fp or (RC.scope_data_fingerprint(scope) if scope is not None else None)
    if arm_name == "A6birth_E8":
        ep_digs = row.get("epoch_graph_digests")
        if not isinstance(ep_digs, list) or len(ep_digs) == 0:
            return False
        if graph_cache_dir and scope is not None and spine is not None and branches_of is not None and eff_dfp:
            E_a6 = min(8, len(spine))
            spans_a6 = RC.build_d1_spans(len(spine), E_a6)
            if len(ep_digs) != len(spans_a6):
                return False
            seen_g: set[int] = set()
            for e_i, (l, r) in enumerate(spans_a6):
                sp_e = spine[l : r + 1]
                v_e = list(sp_e) + [b for s in sp_e for b in branches_of.get(s, [])]
                u_e = set(np.unique(np.concatenate([scope["vers"][v] for v in v_e])).tolist())
                born = np.array(sorted(u_e - seen_g), dtype=np.int32)
                seen_g |= u_e
                if len(born) == 0:
                    if ep_digs[e_i] != "empty":
                        return False
                elif not RC.verify_cached_graph_meta(
                    graph_cache_dir, scope["name"], int(scope["dim"]), eff_dfp,
                    born, str(ep_digs[e_i]), M=16, efC=128, threads=threads,
                ):
                    return False
    elif arm_name != "A1s_star":
        seg_digs = row.get("seg_graph_digests")
        arm_dig = row.get("arm_graph_digest")
        if not isinstance(seg_digs, list) or len(seg_digs) == 0 or not arm_dig:
            return False
        if arm_dig != hashlib.sha256("|".join(str(x) for x in seg_digs).encode()).hexdigest()[:24]:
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
                    graph_cache_dir, scope["name"], int(scope["dim"]), eff_dfp,
                    u_gids, str(dig), M=16, efC=128, threads=threads,
                ):
                    return False
    return True


def _validate_r5_complete(
    prev: dict, skip_maint: bool, expected_union_digest: str,
    expected_stream_names: Optional[list[str]] = None,
    expected_stream_vers: Optional[list[str]] = None,
    graph_cache_dir: Optional[str] = None, scope: Optional[dict] = None,
    spine: Optional[list[str]] = None, branches_of: Optional[dict] = None,
    threads: int = 32, data_fp: Optional[str] = None,
    full_streams: Optional[dict] = None,
    real_stream_vers: Optional[list[str]] = None,
    real_stream_weights: Optional[list[float]] = None,
    qsplits: Optional[dict] = None,
    gts_full: Optional[dict] = None,
    n_stream: int = 20000,
    cut_required: bool = True,
) -> bool:
    """Validate EVERY R5 QPS arm row, declared comparison arms vs successful rows, reconstructed qualified
    streams & stream_id binding, artifact digests, peak_memory, and cumulative_maintenance."""
    if not isinstance(prev, dict):
        return False
    if not prev.get("complete") and (cut_required or prev.get("incomplete_reason") != "cut_unpaired"):
        return False
    if prev.get("union_graph_digest") != expected_union_digest:
        return False
    sm = prev.get("recall_qualified_stream_meta")
    if not isinstance(sm, dict) or not sm.get("stream_id"):
        return False
    stream_id = str(sm["stream_id"])
    exp_snames = expected_stream_names or ["uniform"]
    qa = prev.get("qps_arms") or {}
    exp_svers = expected_stream_vers if expected_stream_vers is not None else list((qa.get("A2_inline", {}).get("per_version_cal") or {}).keys())
    if not exp_svers:
        return False

    # Declared comparison arms MUST match the exact set of successful ("ok") arms!
    all_req_arms = ("A2_inline", "Espalier_MM_1.20", "Espalier_WDP_1.20", "D1_best", "A6birth_E8", "A1s_star")
    ok_arms = sorted(
        a for a in all_req_arms
        if isinstance(qa.get(a), dict) and qa[a].get("status") == "ok"
    )
    if not ok_arms:
        return False
    declared_compared = sm.get("compared_arms")
    if (not isinstance(declared_compared, list)
            or len(declared_compared) != len(set(declared_compared))
            or sorted(declared_compared) != ok_arms):
        return False

    # Reconstruct qualified version set directly from per_version_cal of all ok_arms!
    exp_svers_set = set(exp_svers)
    for a in ok_arms:
        pvc = qa[a].get("per_version_cal")
        if not isinstance(pvc, dict) or set(pvc.keys()) != exp_svers_set:
            return False
        for v in exp_svers:
            pv = pvc.get(v)
            if not isinstance(pv, dict) or "miss" not in pv:
                return False
    reconstructed_qual_vers = {
        v for v in exp_svers
        if all(not bool(qa[a]["per_version_cal"][v]["miss"]) for a in ok_arms)
    }
    if int(sm.get("n_stream_versions_total", -1)) != len(exp_svers):
        return False
    if int(sm.get("n_stream_versions_qualified", -1)) != len(reconstructed_qual_vers):
        return False

    # Validate QPS presence against RECONSTRUCTED streams (never trust nonempty_qual_streams alone!)
    if full_streams is not None:
        recon_streams: dict[str, Optional[dict]] = {}
        u_cand = [v for v in full_streams["uniform"]["active_vers"] if v in reconstructed_qual_vers]
        if scope is not None and qsplits is not None and gts_full is not None:
            recon_streams = build_qualified_streams(
                scope, full_streams, reconstructed_qual_vers, real_stream_vers, real_stream_weights,
                qsplits, gts_full, n_stream,
            )
        elif len(u_cand) == len(full_streams["uniform"]["active_vers"]):
            recon_streams["uniform"] = full_streams["uniform"]
        else:
            recon_streams["uniform"] = {"active_vers": u_cand} if u_cand else None
        if "real_weighted" in full_streams and not (scope is not None and qsplits is not None and gts_full is not None):
            rw_v = real_stream_vers if real_stream_vers is not None else list(full_streams["real_weighted"]["active_vers"])
            rw_w = real_stream_weights if real_stream_weights is not None else [1.0] * len(rw_v)
            rw_pairs = [(v, w) for v, w in zip(rw_v, rw_w) if v in reconstructed_qual_vers]
            if len(rw_pairs) == len(rw_v) and len(rw_v) > 0:
                recon_streams["real_weighted"] = full_streams["real_weighted"]
            elif rw_pairs and scope is not None and qsplits is not None and gts_full is not None:
                recon_streams["real_weighted"] = build_mixed_stream(
                    scope, [p[0] for p in rw_pairs], qsplits, gts_full,
                    n_stream=n_stream, weights=[p[1] for p in rw_pairs], seed=2027,
                )
            else:
                recon_streams["real_weighted"] = {"active_vers": [p[0] for p in rw_pairs]} if rw_pairs else None
        exp_nonempty = {sn for sn in exp_snames if recon_streams.get(sn) is not None}
        if (scope is not None and qsplits is not None and gts_full is not None
                and all(st is None or "q_vec_idx" in st for st in recon_streams.values())):
            recon_stream_id = _compute_qual_stream_id(recon_streams, ok_arms, reconstructed_qual_vers)
            if stream_id != recon_stream_id:
                return False
    else:
        # Without full_streams (e.g. minimal unit-test dict): derive required nonempty streams directly
        # from reconstructed_qual_vers so emptying nonempty_qual_streams cannot bypass QPS checks!
        if not reconstructed_qual_vers:
            exp_nonempty = set()
        elif len(reconstructed_qual_vers) == len(exp_svers):
            exp_nonempty = set(exp_snames)
        else:
            # At least uniform MUST be nonempty whenever any version is qualified
            exp_nonempty = {"uniform"} if "uniform" in exp_snames else set()
            if isinstance(sm.get("nonempty_qual_streams"), list):
                exp_nonempty |= (set(sm["nonempty_qual_streams"]) & set(exp_snames))

    saved_nonempty = sm.get("nonempty_qual_streams")
    if not isinstance(saved_nonempty, list) or set(saved_nonempty) != exp_nonempty:
        return False

    for req_a in all_req_arms:
        if not _validate_r5_qps_arm(
            req_a, qa.get(req_a), exp_snames, exp_svers, stream_id,
            graph_cache_dir=graph_cache_dir, scope=scope, spine=spine,
            branches_of=branches_of, threads=threads, data_fp=data_fp,
            nonempty_streams=exp_nonempty,
        ):
            return False
    pm = prev.get("peak_memory") or {}
    cut_d = pm.get("cut")
    if not isinstance(cut_d, dict) or not cut_d.get("retained_vector_convention"):
        return False
    if not cut_required and cut_d.get("status") == "incomplete_counted_replay_diverged":
        # A partial row must carry the saved replay inputs the cut-only retry needs
        if (not cut_d.get("cut_executed") or not isinstance(cut_d.get("rss_replay_transition"), list)
                or not isinstance(cut_d.get("cut_event_index"), int) or not cut_d.get("cut_version")
                or not isinstance(cut_d.get("forced_cut"), bool)):
            print("[R5] partial checkpoint lacks the saved cut replay inputs; full re-run", flush=True)
            return False
    elif cut_d.get("status") == "unavailable_admission_vetoed":
        if cut_d.get("cut_executed") is not False or not cut_d.get("reason"):
            return False
    elif cut_d.get("status") == "ok":
        if (not cut_d.get("cut_executed") or int(cut_d.get("peak_cut_afull_bytes") or 0) <= 0
                or cut_d.get("counted_replay_same_transition") is not True
                or not cut_d.get("counted_replay_transitions")
                or cut_d["counted_replay_transitions"][-1] != cut_d.get("rss_replay_transition")):
            return False
    else:
        return False
    for pk in ("shadow_compaction", "shadow_compaction_packed"):
        cd = pm.get(pk)
        if (not isinstance(cd, dict)
                or cd.get("status") != "ok"
                or not cd.get("retained_vector_convention")
                or not cd.get("survivor_membership_verified")
                or int(cd.get("peak_comp_afull_bytes", 0)) <= 0):
            return False
    if not skip_maint:
        cm = prev.get("cumulative_maintenance")
        if not isinstance(cm, dict):
            return False
        for mk in ("A2_inline", "Espalier_online", "A1s_star"):
            md = cm.get(mk)
            if not isinstance(md, dict) or int(md.get("nodes_inserted", 0)) <= 0 or "total_maint_s" not in md:
                return False
        bm = cm.get("Espalier_online") or {}
        if "n_vis_publications" not in bm or "n_routing_publications" not in bm:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits-dir", required=True)
    ap.add_argument("--scope", required=True)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--n-stream", type=int, default=20000)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--graph-cache-dir", default=None)
    ap.add_argument("--skip-maint", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    graph_cache_dir = args.graph_cache_dir or RC.default_graph_cache_dir(args.out_dir)
    os.makedirs(graph_cache_dir, exist_ok=True)

    scope = RC.load_scope_R(args.data_root, args.scope, dim=args.dim)
    scope_tag = RC.safe_fname(scope["name"])
    out_path = os.path.join(args.out_dir, f"r5_{scope_tag}_d{args.dim}.json")

    L = B2.lib()
    X, vers, order, samp = scope["X"], scope["vers"], scope["order"], scope["samp"]
    if X.dtype != np.float32 or not X.flags["C_CONTIGUOUS"]:
        X = np.ascontiguousarray(X, dtype=np.float32)
        scope["X"] = X
    n_union, dim = int(X.shape[0]), int(scope["dim"])
    data_fp = RC.scope_data_fingerprint(scope)
    if "spine" in scope and "branches_of" in scope:
        spine, branches_of = scope["spine"], scope["branches_of"]
    else:
        spine, branches_of, _ = BS.decompose_dag(scope["name"], order, vers)
    n_sp = len(spine)

    # Real access weights (verified allowlist + manifest SHA256 + version_count_map_sha256)
    full_pop = list(order)
    real_stream_vers: list[str] = []
    real_stream_weights: list[float] = []
    w_meta = None
    if scope["kind"] in ("w1", "w1a"):
        w_info = DL.load_real_access_weights(args.data_root, scope["kind"], scope["repo"], spine)
        w_meta = {
            "workload_kind": scope["kind"],
            "allowlisted_sources": w_info["allowlist"],
            "manifest_sha256": w_info["manifest_sha256"],
            "version_count_map_sha256": w_info["version_count_map_sha256"],
            "total_instances_mapped": w_info["total_instances_mapped"],
            "exact_hits": w_info["exact_hits"],
            "ancestor_hits": w_info["ancestor_hits"],
            "unmapped_excluded": w_info["unmapped_excluded"],
            "duplicate_iids_skipped": w_info["duplicate_iids_skipped"],
            "conflicting_iids_count": w_info["conflicting_iids_count"],
            "n_versions_with_instances": w_info["n_versions_with_instances"],
            "per_source_stats": w_info["per_source_stats"],
            "manifest_sources": w_info["manifest_sources"],
        }
        for sv in spine:
            cnt = int(w_info["counts"].get(sv, 0))
            if cnt > 0:
                real_stream_vers.append(sv)
                real_stream_weights.append(float(cnt))

    # Deterministic pre-scan of stream versions -> exact GT set
    rng_pre_u = np.random.default_rng(2026)
    u_idxs = rng_pre_u.choice(len(full_pop), size=args.n_stream, replace=True)
    needed_vers = set(samp) | {full_pop[int(i)] for i in u_idxs.tolist()}
    if real_stream_vers:
        needed_vers |= set(real_stream_vers)
    needed_vers_list = sorted(needed_vers)

    qsplits = RC.get_or_create_qsplits(args.splits_dir, scope, needed_vers_list)
    gts_full = RC.load_or_compute_gts(scope, needed_vers_list, RC.gt_cache_dir_R(args.data_root))

    # Canonical union denominator from shared persistent graph cache
    u_af = RC.compute_union_denominator(scope, threads=args.threads, graph_cache_dir=graph_cache_dir)
    union_bytes_ref = int(u_af["total_bytes"])
    vec_bytes = int(u_af["vectors_bytes"])
    union_gbytes = int(u_af["graph_bytes"])
    gpn = union_gbytes / max(1, n_union)
    cap_120 = RC.budget_cap_bytes(1.20, union_bytes_ref)

    ref_artifacts = {
        "union_graph_digest": u_af["union_graph_digest"],
        "union_bytes_ref": union_bytes_ref,
        "real_manifest_sha256": w_meta["manifest_sha256"] if w_meta else "",
        "real_version_count_map_sha256": w_meta["version_count_map_sha256"] if w_meta else "",
    }
    manifest = RC.build_run_manifest(
        "R5", scope, qsplits, needed_vers_list,
        {"n_stream": args.n_stream, "threads": args.threads, "skip_maint": args.skip_maint},
        gts_full=gts_full, ref_artifacts=ref_artifacts,
    )
    full_streams = {
        "uniform": build_mixed_stream(scope, full_pop, qsplits, gts_full, n_stream=args.n_stream, seed=2026)
    }
    if real_stream_vers:
        full_streams["real_weighted"] = build_mixed_stream(
            scope, real_stream_vers, qsplits, gts_full,
            n_stream=args.n_stream, weights=real_stream_weights, seed=2027,
        )
    all_stream_vers = sorted(set().union(*(st["active_vers"] for st in full_streams.values())))
    expected_stream_names = ["uniform"] + (["real_weighted"] if real_stream_vers else [])
    expected_all_stream_vers = list(all_stream_vers)
    prev = RC.load_valid_checkpoint(out_path, manifest, no_resume=args.no_resume, invalidate_on_mismatch=True)
    if prev is not None and _validate_r5_complete(
        prev, args.skip_maint, u_af["union_graph_digest"],
        expected_stream_names=expected_stream_names,
        expected_stream_vers=expected_all_stream_vers,
        graph_cache_dir=graph_cache_dir, scope=scope, spine=spine,
        branches_of=branches_of, threads=args.threads, data_fp=data_fp,
        full_streams=full_streams, real_stream_vers=real_stream_vers,
        real_stream_weights=real_stream_weights, qsplits=qsplits,
        gts_full=gts_full, n_stream=args.n_stream,
    ):
        print(f"[R5] SKIP verified complete {out_path}", flush=True)
        return
    _vkw = dict(
        expected_stream_names=expected_stream_names, expected_stream_vers=expected_all_stream_vers,
        graph_cache_dir=graph_cache_dir, scope=scope, spine=spine, branches_of=branches_of, threads=args.threads,
        data_fp=data_fp, full_streams=full_streams, real_stream_vers=real_stream_vers,
        real_stream_weights=real_stream_weights, qsplits=qsplits, gts_full=gts_full, n_stream=args.n_stream,
    )
    if (prev is not None and prev.get("incomplete_reason") == "cut_unpaired"
            and _validate_r5_complete(prev, args.skip_maint, u_af["union_graph_digest"], cut_required=False, **_vkw)):
        # Everything else verified: keep the saved RSS cut row and retry only its counted replay (same event,
        # forced setting and transition signature).
        cut_prev = prev["peak_memory"]["cut"]
        td_cut = tempfile.mkdtemp(prefix="r5_cutonly_")
        try:
            xp, _ = RC.ensure_x_npy(scope, td_cut)
            pm = run_isolated_peak_memory(xp, scope["name"], vers, spine, branches_of, int(u_af["total_bytes"]),
                                          threads=args.threads, only=("cut",),
                                          counted_only={k: cut_prev[k] for k in ("rss_replay_transition", "cut_event_index",
                                                                                 "cut_version", "forced_cut")})
        finally:
            shutil.rmtree(td_cut, ignore_errors=True)
        upd = pm["cut"]
        cut_prev["counted_replay_attempts"] = int(cut_prev.get("counted_replay_attempts", 0)) + int(upd.pop("counted_replay_attempts"))
        cut_prev["counted_replay_transitions"] = list(cut_prev.get("counted_replay_transitions") or []) + upd.pop("counted_replay_transitions")
        cut_prev.update(upd)
        cut_prev["status"] = "ok" if cut_prev["counted_replay_same_transition"] else "incomplete_counted_replay_diverged"
        prev["cut_remeasurements"] = int(prev.get("cut_remeasurements", 0)) + 1
        prev["complete"] = True
        prev.pop("incomplete_reason", None)
        ok = _validate_r5_complete(prev, args.skip_maint, u_af["union_graph_digest"], **_vkw)
        if not ok:
            prev["complete"] = False
            prev["incomplete_reason"] = "cut_unpaired"
        RC.atomic_save_json(out_path, prev)
        print(f"R5_{'DONE' if ok else 'INCOMPLETE_CUT'} {out_path} (cut-only remeasurement)", flush=True)
        if not ok:
            sys.exit(3)
        return

    print(f"[R5] {scope['name']} d={dim}: full_pop={len(full_pop)} stream_unique={len(needed_vers_list)} "
          f"real_nonzero={len(real_stream_vers)} union_digest={u_af['union_graph_digest'][:16]}", flush=True)

    bi = B2.compute_branch_inclusive_inputs(spine, branches_of, vers)

    split_fp_map = {v: RC.qsplits_fingerprint(qsplits, [v]) for v in needed_vers_list}
    gt_fp_map = {v: RC.gts_fingerprint(gts_full, [v]) for v in needed_vers_list}
    all_cores = sorted(os.sched_getaffinity(0))

    def materialize_arm(seg_spans: list[tuple[int, int]]) -> dict:
        """Build or load ONE canonical persisted realization per segment + SegmentVis + RoutingTable."""
        seg_u, r_sp, r_br, v2s = RC.route_versions_to_spans(seg_spans, spine, branches_of, vers)
        built, gp_list, vis_ptr_list, vis_list, seg_digests, vis_digests = [], [], [], [], [], []
        cache_hits = 0
        for s_idx, u_gids in enumerate(seg_u):
            gp, g_gid, gmeta, hit = RC.get_or_build_cached_graph(
                graph_cache_dir, scope["name"], dim, data_fp, X, u_gids, M=16, efC=128, threads=args.threads,
            )
            if hit:
                cache_hits += 1
            meta = B2.build_adaptive_meta(r_sp[s_idx], r_br[s_idx], vers, g_gid)
            vd = meta["vis_sha256"][:24]
            del g_gid
            built.append((gp, meta))
            gp_list.append(gp)
            vis_ptr_list.append(int(meta["vis_ptr"]))
            vis_list.append(int(meta["total_meta_bytes"]))
            seg_digests.append(gmeta["graph_digest"])
            vis_digests.append(vd)
        rt = B2.build_routing_table_cpp(order, v2s, [m for _, m in built])
        af = B2.account_afull_cpp(n_union, dim, 4, gp_list, vis_list, routing_bytes=int(rt["routing_bytes"]))
        af["ratio"] = round(af["total_bytes"] / max(1, union_bytes_ref), 6)
        arm_digest = hashlib.sha256("|".join(seg_digests).encode()).hexdigest()[:24]
        return {
            "seg_spans": [(int(l), int(r)) for l, r in seg_spans],
            "built": built,
            "rt": rt,
            "v2s": v2s,
            "afull": af,
            "total_bytes": int(af["total_bytes"]),
            "mem_ratio": af["ratio"],
            "seg_graph_digests": seg_digests,
            "vis_digests": vis_digests,
            "arm_graph_digest": arm_digest,
            "graph_cache_hits": int(cache_hits),
        }

    def calibrate_mat_versions(mat: dict, ver_list: list[str], measure_qcal_ms: bool = False) -> dict:
        ef_map, rec_map, miss_map = {}, {}, {}
        qcal_ms_list = []
        if measure_qcal_ms:
            os.sched_setaffinity(0, {all_cores[0]})
        try:
            for v in ver_list:
                s = mat["v2s"][v]
                gp, meta = mat["built"][s]
                gd = mat["seg_graph_digests"][s]
                vd = mat["vis_digests"][s]
                Q_cal, _, gt_cal, _ = RC.get_version_queries_and_gt(scope, v, qsplits[v], gts_full[v])
                nq_c = len(Q_cal)
                oi = np.empty((nq_c, 10), dtype=np.int32); od = np.empty((nq_c, 10), dtype=np.float32)
                nd = np.empty(nq_c, dtype=np.uint64); qs = np.empty(nq_c, dtype=np.float64)

                slot_v = int(meta["slot_map"][v]) if meta["mode"] not in ("empty", "unfiltered") else 0
                cpath = RC._cal_cache_path(
                    graph_cache_dir, scope["name"], dim, gd, vd, v,
                    split_fp_map[v], gt_fp_map[v], 0.95, elem_bytes=4,
                    search_impl="espalier_vis_search_slot_fp32", slot=slot_v,
                )
                cached = RC.load_cached_cal(cpath, expected_meta={
                    "graph_digest": gd, "vis_digest": vd, "slot": slot_v,
                    "search_impl": "espalier_vis_search_slot_fp32", "ef_grid_sha": RC.EF_GRID_SHA,
                })
                if cached is not None:
                    ef, rec_cal, is_miss = int(cached["ef"]), float(cached["recall_cal"]), bool(cached["miss"])
                else:
                    ef, rec_cal, is_miss = RC.calibrate_ef_grid(
                        lambda e: (RC.run_segment_search_once(gp, X, Q_cal, meta, v, e, 10, oi, od, nd, qs, 1 if measure_qcal_ms else args.threads),
                                   RC.recall_at_k(oi, gt_cal, 10))[1],
                        target=0.95,
                    )
                    RC.save_cached_cal(
                        cpath, ef, rec_cal, is_miss, gd, vd, v,
                        search_impl="espalier_vis_search_slot_fp32", slot=slot_v,
                    )
                ef_map[v] = int(ef)
                rec_map[v] = round(float(rec_cal), 5)
                miss_map[v] = bool(is_miss)
                if measure_qcal_ms:
                    qcal_ms_list.append(RC.time_qcal_ms(
                        lambda: RC.run_segment_search_once(gp, X, Q_cal, meta, v, ef, 10, oi, od, nd, qs, 1),
                        nq_c,
                    ))
        finally:
            if measure_qcal_ms:
                os.sched_setaffinity(0, set(all_cores))
        return {
            "ef_map": ef_map,
            "rec_map": rec_map,
            "miss_map": miss_map,
            "n_miss": sum(1 for m in miss_map.values() if m),
            "any_miss": any(miss_map.values()),
            "mean_qcal_ms": float(np.mean(qcal_ms_list)) if qcal_ms_list else None,
        }

    # R5 Major: Keep ONLY the winning candidate per arm; free rejected/superseded candidates IMMEDIATELY!
    retained_candidates: dict[str, dict] = {}
    pinned_winner_keys: set[str] = set()

    def _prune_unpinned(keep_extra: set[str]):
        keep = pinned_winner_keys | keep_extra
        for sk in list(retained_candidates.keys()):
            if sk not in keep:
                _free_materialized_arm(L, retained_candidates.pop(sk))

    def eval_candidate_for_selection(seg_spans: list[tuple[int, int]]) -> dict:
        span_key = json.dumps([[int(l), int(r)] for l, r in seg_spans])
        if span_key in retained_candidates:
            mat = retained_candidates[span_key]
        else:
            mat = materialize_arm(seg_spans)
            retained_candidates[span_key] = mat
        cal = calibrate_mat_versions(mat, samp, measure_qcal_ms=True)
        return {
            "span_key": span_key,
            "seg_spans": mat["seg_spans"],
            "n_segs": len(mat["seg_spans"]),
            "afull": mat["afull"],
            "total_bytes": mat["total_bytes"],
            "mem_ratio": mat["mem_ratio"],
            "arm_graph_digest": mat["arm_graph_digest"],
            "seg_graph_digests": mat["seg_graph_digests"],
            "mean_qcal_ms": cal["mean_qcal_ms"],
            "any_cal_miss": cal["any_miss"],
            "n_miss_samp": cal["n_miss"],
        }

    # 1. Exact selection for Espalier_MM_1.20, Espalier_WDP_1.20, and EVERY registered D1 candidate;
    #    release superseded solver candidates IMMEDIATELY during backoff so RAM never accumulates!
    def _make_backoff_pruning_eval():
        state = {"last_key": None, "best_in_cap_key": None, "smallest_key": None, "smallest_b": None}
        def _ev(sol):
            res = eval_candidate_for_selection(sol["segs"])
            sk = res["span_key"]
            tb = int(res["total_bytes"])
            state["last_key"] = sk
            if state["smallest_b"] is None or tb < state["smallest_b"]:
                state["smallest_b"] = tb
                state["smallest_key"] = sk
            if tb <= int(cap_120):
                state["best_in_cap_key"] = sk
            keep_now = {k for k in (state["last_key"], state["best_in_cap_key"], state["smallest_key"]) if k}
            _prune_unpinned(keep_now)
            return res
        return _ev

    mm_sel = RC.solve_within_afull_budget(
        lambda c: B2.solve_minmax_cpp(bi["U_mat"], bi["M_mat"], c),
        1.20, n_union, vec_bytes, union_gbytes, gpn, union_bytes_ref,
        spine, branches_of, vers, _make_backoff_pruning_eval(),
    )
    if int(mm_sel["total_bytes"]) <= int(cap_120):
        pinned_winner_keys.add(mm_sel["span_key"])
    _prune_unpinned(set())

    wdp_sel = RC.solve_within_afull_budget(
        lambda c: B2.solve_weighted_dp_grp_cpp(bi, c, alpha=0.85),
        1.20, n_union, vec_bytes, union_gbytes, gpn, union_bytes_ref,
        spine, branches_of, vers, _make_backoff_pruning_eval(),
    )
    if int(wdp_sel["total_bytes"]) <= int(cap_120):
        pinned_winner_keys.add(wdp_sel["span_key"])
    _prune_unpinned(set())

    # Evaluate EVERY registered D1 candidate under the selection rule (lowest mean Q_cal latency in budget),
    # freeing losers immediately!
    d1_entries = []
    best_d1_key: str | None = None
    best_d1_ms = float("inf")
    for E in RC.D1_E_LIST:
        if E <= n_sp:
            sp_try = RC.build_d1_spans(n_sp, E)
            ev_try = eval_candidate_for_selection(sp_try)
            d1_entries.append((f"E={E}", ev_try))
            if (int(ev_try["total_bytes"]) <= int(cap_120)
                    and ev_try["mean_qcal_ms"] is not None
                    and float(ev_try["mean_qcal_ms"]) < best_d1_ms):
                best_d1_ms = float(ev_try["mean_qcal_ms"])
                best_d1_key = ev_try["span_key"]
            _prune_unpinned({best_d1_key} if best_d1_key else set())
    d1_sel = RC.select_best_in_budget(d1_entries, cap_120) if d1_entries else {
        "status": "no_registered_candidate", "chosen_name": None, "arm": None, "candidates": [],
    }
    if d1_sel.get("status") == "ok" and d1_sel.get("arm") is not None:
        pinned_winner_keys.add(d1_sel["arm"]["span_key"])
    _prune_unpinned(set())

    # Determine which retained realizations are admitted for QPS; free all non-selected candidates immediately!
    admitted_specs: dict[str, tuple[str, dict]] = {}  # arm_name -> (span_key, sel_meta)
    a2_span_key = json.dumps([[0, n_sp - 1]])
    if a2_span_key not in retained_candidates:
        retained_candidates[a2_span_key] = materialize_arm([(0, n_sp - 1)])
    admitted_specs["A2_inline"] = (a2_span_key, {"status": "ok", "in_budget": True})

    d1_candidates_summary = [
        {
            "name": nm,
            "n_segs": ev["n_segs"],
            "total_bytes": int(ev["total_bytes"]),
            "mem_ratio": ev["mem_ratio"],
            "in_budget": bool(int(ev["total_bytes"]) <= int(cap_120)),
            "mean_qcal_ms": round(float(ev["mean_qcal_ms"]), 6) if ev["mean_qcal_ms"] is not None else None,
            "any_cal_miss": bool(ev["any_cal_miss"]),
            "n_miss_samp": int(ev["n_miss_samp"]),
        }
        for nm, ev in d1_entries
    ]

    qps_arms: dict[str, dict] = {}
    if d1_sel.get("status") == "ok" and d1_sel.get("arm") is not None:
        admitted_specs["D1_best"] = (d1_sel["arm"]["span_key"], {
            "status": "ok", "in_budget": True, "chosen_E": d1_sel["chosen_name"],
            "d1_candidates": d1_candidates_summary,
        })
    else:
        qps_arms["D1_best"] = {
            "status": d1_sel.get("status", "no_in_budget_candidate"),
            "in_budget": False,
            "chosen_E": None,
            "d1_candidates": d1_candidates_summary,
        }

    for aname, sel in [("Espalier_MM_1.20", mm_sel), ("Espalier_WDP_1.20", wdp_sel)]:
        if int(sel["total_bytes"]) <= int(cap_120):
            admitted_specs[aname] = (sel["span_key"], {
                "status": "ok", "in_budget": True,
                "solver_calls": sel.get("solver_calls"), "solver_total_ms": sel.get("solver_total_ms"),
            })
        else:
            # Over-cap rows are explicit failures!
            qps_arms[aname] = {
                "status": "budget_exceeded_fail",
                "in_budget": False,
                "within_exact_cap": False,
                "n_segs": sel["n_segs"],
                "afull": sel["afull"],
                "total_bytes": int(sel["total_bytes"]),
                "mem_ratio": sel["mem_ratio"],
                "exact_cap_120_bytes": int(cap_120),
                "arm_graph_digest": sel["arm_graph_digest"],
                "solver_calls": sel.get("solver_calls"),
                "solver_total_ms": sel.get("solver_total_ms"),
            }

    keep_keys = {sk for sk, _ in admitted_specs.values()}
    for sk in list(retained_candidates.keys()):
        if sk not in keep_keys:
            _free_materialized_arm(L, retained_candidates.pop(sk))

    # Build A6birth_E8 via persistent graph cache as well
    E_a6 = min(8, n_sp)
    spans_a6 = RC.build_d1_spans(n_sp, E_a6)
    seen_g: set[int] = set()
    v2ep = {}
    for e_i, (l, r) in enumerate(spans_a6):
        for sv in spine[l : r + 1]:
            v2ep[sv] = e_i
            for bv in branches_of.get(sv, []):
                v2ep[bv] = e_i
    epoch_objs = []
    gp_list_a6, vis_list_a6, ep_digests = [], [], []
    for e_i, (l, r) in enumerate(spans_a6):
        sp_e = spine[l : r + 1]
        v_e = list(sp_e) + [b for s in sp_e for b in branches_of.get(s, [])]
        u_e = set(np.unique(np.concatenate([vers[v] for v in v_e])).tolist())
        born = np.array(sorted(u_e - seen_g), dtype=np.int32)
        seen_g |= u_e
        if len(born) == 0:
            epoch_objs.append((None, None))
            ep_digests.append("empty")
            continue
        gp, g_gid, gmeta, _ = RC.get_or_build_cached_graph(
            graph_cache_dir, scope["name"], dim, data_fp, X, born, M=16, efC=128, threads=args.threads,
        )
        later_sp = [sv for sv in spine if v2ep[sv] >= e_i]
        later_br = {sv: [bv for bv in branches_of.get(sv, []) if v2ep[bv] >= e_i] for sv in later_sp}
        meta_e = B2.build_adaptive_meta(later_sp, later_br, vers, g_gid)
        del g_gid
        epoch_objs.append((gp, meta_e))
        gp_list_a6.append(gp)
        vis_list_a6.append(int(meta_e["total_meta_bytes"]))
        ep_digests.append(gmeta["graph_digest"])
    af_a6 = B2.account_afull_cpp(
        n_union, dim, 4, gp_list_a6, vis_list_a6,
        routing_bytes=B2.routing_table_bytes(len(order), multi_version=(len(order) > 1)),
    )
    af_a6["ratio"] = round(af_a6["total_bytes"] / max(1, union_bytes_ref), 6)

    # 2. Calibrate ALL admitted segment arms + A6birth_E8 on all_stream_vers BEFORE building recall-qualified streams!
    arm_cals: dict[str, dict] = {}
    for aname, (sk, _) in admitted_specs.items():
        mat = retained_candidates[sk]
        arm_cals[aname] = calibrate_mat_versions(mat, all_stream_vers, measure_qcal_ms=False)

    ef_a6, rec_a6, miss_a6 = {}, {}, {}
    for v in all_stream_vers:
        Q_cal, _, gt_cal, _ = RC.get_version_queries_and_gt(scope, v, qsplits[v], gts_full[v])
        nq_c = len(Q_cal)
        em = v2ep[v]
        act_g, act_v, act_s = [], [], []
        for e_i in range(em + 1):
            gp_e, meta_e = epoch_objs[e_i]
            if gp_e is not None and meta_e is not None and v in meta_e["slot_map"]:
                act_g.append(gp_e)
                act_v.append(meta_e["vis_ptr"])
                act_s.append(int(meta_e["slot_map"][v]))
        n_act = len(act_g)
        g_arr = (ctypes.c_void_p * max(1, n_act))(*[ctypes.c_void_p(p) for p in act_g])
        v_arr = (ctypes.c_void_p * max(1, n_act))(*[ctypes.c_void_p(p) for p in act_v])
        s_arr = np.asarray(act_s if act_s else [0], dtype=np.int32)
        oi = np.empty((nq_c, 10), dtype=np.int32); od = np.empty((nq_c, 10), dtype=np.float32)
        nd = np.empty(nq_c, dtype=np.uint64); qs = np.empty(nq_c, dtype=np.float64)
        def eval_a6(ef):
            L.espalier_run_multi_seg_batch(
                g_arr, v_arr, s_arr.ctypes.data_as(c_i32), n_act,
                X.ctypes.data_as(c_f), dim, Q_cal.ctypes.data_as(c_f), nq_c,
                ef, 10, args.threads,
                oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
                nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d),
            )
            return RC.recall_at_k(oi, gt_cal, 10)
        ef_v, rec_v, is_miss = RC.calibrate_ef_grid(eval_a6, 0.95)
        ef_a6[v] = int(ef_v)
        rec_a6[v] = round(float(rec_v), 5)
        miss_a6[v] = bool(is_miss)
    arm_cals["A6birth_E8"] = {
        "ef_map": ef_a6, "rec_map": rec_a6, "miss_map": miss_a6,
        "n_miss": sum(1 for m in miss_a6.values() if m),
        "any_miss": any(miss_a6.values()),
    }

    # 3. Build recall-qualified stream intersection across all valid compared arms
    compared_for_qual = list(admitted_specs.keys()) + ["A6birth_E8"]
    qualified_vers_set = {
        v for v in all_stream_vers
        if all(not arm_cals[a]["miss_map"].get(v, True) for a in compared_for_qual)
    }
    qual_streams: dict[str, dict | None] = build_qualified_streams(
        scope, full_streams, qualified_vers_set, real_stream_vers, real_stream_weights,
        qsplits, gts_full, args.n_stream,
    )
    initial_stream_id = _compute_qual_stream_id(qual_streams, compared_for_qual, qualified_vers_set)

    # 4. Run 32-thread QPS on RETAINED admitted realizations (recall-qualified headline + full-stream diagnostic)
    try:
        for aname, (sk, extra_meta) in admitted_specs.items():
            mat = retained_candidates[sk]
            cal = arm_cals[aname]
            qps_qual = {}
            qps_full = {}
            for sname, st_full in full_streams.items():
                st_q = qual_streams.get(sname)
                if st_q is st_full:
                    res_s = bench_mixed_stream_segments_v2(
                        X, mat["built"], mat["v2s"], cal["ef_map"], cal["miss_map"], st_full, threads=args.threads,
                    )
                    qps_qual[sname] = res_s
                    qps_full[sname] = res_s
                else:
                    qps_full[sname] = bench_mixed_stream_segments_v2(
                        X, mat["built"], mat["v2s"], cal["ef_map"], cal["miss_map"], st_full, threads=args.threads,
                    )
                    if st_q is not None:
                        qps_qual[sname] = bench_mixed_stream_segments_v2(
                            X, mat["built"], mat["v2s"], cal["ef_map"], cal["miss_map"], st_q, threads=args.threads,
                        )
                    else:
                        qps_qual[sname] = None
            miss_vers = [v for v in all_stream_vers if cal["miss_map"][v]]
            per_v_cal = {
                v: {"ef": cal["ef_map"][v], "recall_cal": cal["rec_map"][v], "miss": cal["miss_map"][v]}
                for v in all_stream_vers
            }
            print(f"  [R5-QPS] {aname:14s} segs={len(mat['seg_spans']):3d} mem={mat['mem_ratio']:.4f}x "
                  f"miss_v={cal['n_miss']}/{len(all_stream_vers)} qual_unif_QPS="
                  f"{(qps_qual['uniform']['qps_med'] if qps_qual.get('uniform') else 0.0):.1f} "
                  f"digest={mat['arm_graph_digest'][:12]}", flush=True)
            row = {
                **extra_meta,
                "n_segs": len(mat["seg_spans"]),
                "seg_spans": [[int(l), int(r)] for l, r in mat["seg_spans"]],
                "afull": mat["afull"],
                "total_bytes": mat["total_bytes"],
                "mem_ratio": mat["mem_ratio"],
                "within_exact_cap": bool(mat["total_bytes"] <= cap_120),
                "arm_graph_digest": mat["arm_graph_digest"],
                "seg_graph_digests": mat["seg_graph_digests"],
                "selection_graph_retained": True,
                "n_calibrated_vers": len(all_stream_vers),
                "n_miss_vers": int(cal["n_miss"]),
                "miss_versions": miss_vers,
                "per_version_cal": per_v_cal,
                "qualified_stream_id": initial_stream_id,
                "qps": qps_qual,
                "qps_full_stream_diagnostic": qps_full,
            }
            qps_arms[aname] = row

        # A6birth_E8 QPS
        qps_a6_qual, qps_a6_full = {}, {}
        for sname, st_full in full_streams.items():
            st_q = qual_streams.get(sname)
            if st_q is st_full:
                res_s = bench_mixed_stream_a6_v2(X, epoch_objs, v2ep, ef_a6, miss_a6, st_full, threads=args.threads)
                qps_a6_qual[sname] = res_s
                qps_a6_full[sname] = res_s
            else:
                qps_a6_full[sname] = bench_mixed_stream_a6_v2(X, epoch_objs, v2ep, ef_a6, miss_a6, st_full, threads=args.threads)
                qps_a6_qual[sname] = (
                    bench_mixed_stream_a6_v2(X, epoch_objs, v2ep, ef_a6, miss_a6, st_q, threads=args.threads)
                    if st_q is not None else None
                )
        n_miss_a6 = arm_cals["A6birth_E8"]["n_miss"]
        print(f"  [R5-QPS] {'A6birth_E8':14s} segs={E_a6:3d} mem={af_a6['ratio']:.4f}x "
              f"miss_v={n_miss_a6}/{len(all_stream_vers)} qual_unif_QPS="
              f"{(qps_a6_qual['uniform']['qps_med'] if qps_a6_qual.get('uniform') else 0.0):.1f}", flush=True)
        qps_arms["A6birth_E8"] = {
            "status": "ok",
            "n_segs": E_a6,
            "afull": af_a6,
            "total_bytes": int(af_a6["total_bytes"]),
            "mem_ratio": af_a6["ratio"],
            "epoch_graph_digests": ep_digests,
            "n_calibrated_vers": len(all_stream_vers),
            "n_miss_vers": int(n_miss_a6),
            "miss_versions": [v for v in all_stream_vers if miss_a6[v]],
            "per_version_cal": {
                v: {"ef": ef_a6[v], "recall_cal": rec_a6[v], "miss": miss_a6[v]}
                for v in all_stream_vers
            },
            "qualified_stream_id": initial_stream_id,
            "qps": qps_a6_qual,
            "qps_full_stream_diagnostic": qps_a6_full,
        }
    finally:
        for sk in list(retained_candidates.keys()):
            _free_materialized_arm(L, retained_candidates.pop(sk))
        for gp, meta in epoch_objs:
            if gp is not None:
                L.l3_graph_free(gp)
            if meta is not None:
                B2.free_meta(meta)
        gc.collect()
        RC.malloc_trim_now()

    # 5. A1s_star: isolated child process with cgroup-aware RAM limit & measured HWM operation peak (R5 Major!)
    work_dir = tempfile.mkdtemp(prefix=f"r5_work_{scope_tag}_")
    a1s_new_misses_in_qual: list[str] = []
    try:
        x_npy_path, _ = RC.ensure_x_npy(scope, work_dir)
        q_cal_map_a1s, gt_cal_map_a1s = {}, {}
        for v in all_stream_vers:
            qc, _, gtc, _ = RC.get_version_queries_and_gt(scope, v, qsplits[v], gts_full[v])
            q_cal_map_a1s[v] = qc
            gt_cal_map_a1s[v] = gtc
        a1s_job = {
            "x_npy_path": x_npy_path,
            "order": list(order),
            "vers": vers,
            "scope_name": scope["name"],
            "data_fp": data_fp,
            "union_bytes_ref": union_bytes_ref,
            "threads": args.threads,
            "graph_cache_dir": graph_cache_dir,
            "all_stream_vers": list(all_stream_vers),
            "q_cal_map": q_cal_map_a1s,
            "gt_cal_map": gt_cal_map_a1s,
            "split_fp_map": split_fp_map,
            "gt_fp_map": gt_fp_map,
            "full_streams": full_streams,
            "qual_streams": qual_streams,
            "qualified_vers_set": sorted(qualified_vers_set),
        }
        a1s_jp = os.path.join(work_dir, "a1s_job.pkl")
        a1s_rp = os.path.join(work_dir, "a1s_res.pkl")
        with open(a1s_jp, "wb") as f:
            pickle.dump(a1s_job, f, protocol=pickle.HIGHEST_PROTOCOL)
        del a1s_job, q_cal_map_a1s, gt_cal_map_a1s
        ctx_a1s = mp.get_context("spawn")
        p_a1s = ctx_a1s.Process(target=_child_a1s_qps_worker, args=(a1s_jp, a1s_rp))
        p_a1s.start()
        p_a1s.join()
        if p_a1s.exitcode == 0 and os.path.exists(a1s_rp):
            with open(a1s_rp, "rb") as f:
                a1s_res = pickle.load(f)
            qps_arms["A1s_star"] = a1s_res
            a1s_new_misses_in_qual = list(a1s_res.get("a1s_new_misses_in_main_qual") or [])
            if a1s_res.get("status") == "ok":
                print(f"  [R5-QPS] {'A1s_star':14s} segs={len(order):3d} mem={a1s_res['mem_ratio']:.4f}x "
                      f"miss_v={a1s_res['n_miss_vers']}/{len(all_stream_vers)} qual_unif_QPS="
                      f"{(a1s_res['qps']['uniform']['qps_med'] if a1s_res['qps'].get('uniform') else 0.0):.1f}", flush=True)
            else:
                print(f"  [R5-QPS] {'A1s_star':14s} status={a1s_res.get('status')} reason={a1s_res.get('reason')}", flush=True)
        else:
            qps_arms["A1s_star"] = {
                "status": "isolated_child_failed",
                "fits_in_ram": None,
                "isolated_child_admission": True,
                "exitcode": int(p_a1s.exitcode) if p_a1s.exitcode is not None else -1,
                "reason": f"Isolated A1s_star child exited with code {p_a1s.exitcode}",
            }

        # Finalize A1s_star admission & common qualified population BEFORE re-timing other arms!
        # If pass 2 of A1s_star hits ram_admission_aborted, keep first-pass rows, compared_for_qual (without A1s_star),
        # qualified_vers_set, qual_streams, and initial_stream_id completely intact!
        base_compared_for_qual = list(compared_for_qual)
        base_qualified_vers_set = set(qualified_vers_set)
        base_qual_streams = dict(qual_streams)
        a1s_pass1_ok = (qps_arms["A1s_star"].get("status") == "ok")
        if a1s_pass1_ok and a1s_new_misses_in_qual:
            common_qual_set = base_qualified_vers_set - set(a1s_new_misses_in_qual)
            new_qual_streams: dict[str, dict | None] = build_qualified_streams(
                scope, full_streams, common_qual_set, real_stream_vers, real_stream_weights,
                qsplits, gts_full, args.n_stream,
            )
            # 1) Run pass-2 A1s_star child FIRST to finalize admission on common_qual_set!
            a1s_job2 = {
                "x_npy_path": x_npy_path, "order": list(order), "vers": vers,
                "scope_name": scope["name"], "data_fp": data_fp, "union_bytes_ref": union_bytes_ref,
                "threads": args.threads, "graph_cache_dir": graph_cache_dir,
                "all_stream_vers": list(all_stream_vers),
                "q_cal_map": {v: RC.get_version_queries_and_gt(scope, v, qsplits[v], gts_full[v])[0] for v in all_stream_vers},
                "gt_cal_map": {v: RC.get_version_queries_and_gt(scope, v, qsplits[v], gts_full[v])[2] for v in all_stream_vers},
                "split_fp_map": split_fp_map, "gt_fp_map": gt_fp_map,
                "full_streams": full_streams, "qual_streams": new_qual_streams,
                "qualified_vers_set": sorted(common_qual_set),
            }
            a1s_jp2 = os.path.join(work_dir, "a1s_job2.pkl")
            a1s_rp2 = os.path.join(work_dir, "a1s_res2.pkl")
            with open(a1s_jp2, "wb") as f:
                pickle.dump(a1s_job2, f, protocol=pickle.HIGHEST_PROTOCOL)
            p2 = ctx_a1s.Process(target=_child_a1s_qps_worker, args=(a1s_jp2, a1s_rp2))
            p2.start(); p2.join()
            if p2.exitcode == 0 and os.path.exists(a1s_rp2):
                a1s_res2 = pickle.load(open(a1s_rp2, "rb"))
            else:
                a1s_res2 = {
                    "status": "isolated_child_failed",
                    "fits_in_ram": None,
                    "isolated_child_admission": True,
                    "exitcode": int(p2.exitcode) if p2.exitcode is not None else -1,
                    "reason": f"Second-pass A1s_star child on common_qual_set exited with code {p2.exitcode}",
                }
            qps_arms["A1s_star"] = a1s_res2

            if a1s_res2.get("status") == "ok":
                # Pass 2 admitted! Commit reduced stream and re-time all other arms on common_qual_set.
                compared_for_qual = base_compared_for_qual + ["A1s_star"]
                qualified_vers_set = common_qual_set
                qual_streams = new_qual_streams
                final_stream_id = _compute_qual_stream_id(qual_streams, compared_for_qual, qualified_vers_set)
                qps_arms["A1s_star"]["qualified_stream_id"] = final_stream_id
                for aname in list(admitted_specs.keys()):
                    row = qps_arms[aname]
                    mat_re = materialize_arm([(int(l), int(r)) for l, r in row["seg_spans"]])
                    cal = arm_cals[aname]
                    try:
                        for sname in full_streams:
                            st_q = qual_streams.get(sname)
                            row["qps"][sname] = (
                                bench_mixed_stream_segments_v2(X, mat_re["built"], mat_re["v2s"], cal["ef_map"], cal["miss_map"], st_q, threads=args.threads)
                                if st_q is not None else None
                            )
                        row["qualified_stream_id"] = final_stream_id
                    finally:
                        _free_materialized_arm(L, mat_re)
                epoch_objs_re = []
                try:
                    seen_g_re: set[int] = set()
                    for e_i, (l, r) in enumerate(spans_a6):
                        sp_e = spine[l : r + 1]
                        v_e = list(sp_e) + [b for s in sp_e for b in branches_of.get(s, [])]
                        u_e = set(np.unique(np.concatenate([vers[v] for v in v_e])).tolist())
                        born = np.array(sorted(u_e - seen_g_re), dtype=np.int32)
                        seen_g_re |= u_e
                        if len(born) == 0:
                            epoch_objs_re.append((None, None))
                            continue
                        gp, g_gid, _, _ = RC.get_or_build_cached_graph(
                            graph_cache_dir, scope["name"], dim, data_fp, X, born, M=16, efC=128, threads=args.threads,
                        )
                        later_sp = [sv for sv in spine if v2ep[sv] >= e_i]
                        later_br = {sv: [bv for bv in branches_of.get(sv, []) if v2ep[bv] >= e_i] for sv in later_sp}
                        meta_e = B2.build_adaptive_meta(later_sp, later_br, vers, g_gid)
                        del g_gid
                        epoch_objs_re.append((gp, meta_e))
                    for sname in full_streams:
                        st_q = qual_streams.get(sname)
                        qps_arms["A6birth_E8"]["qps"][sname] = (
                            bench_mixed_stream_a6_v2(X, epoch_objs_re, v2ep, ef_a6, miss_a6, st_q, threads=args.threads)
                            if st_q is not None else None
                        )
                    qps_arms["A6birth_E8"]["qualified_stream_id"] = final_stream_id
                finally:
                    for gp, meta in epoch_objs_re:
                        if gp is not None:
                            L.l3_graph_free(gp)
                        if meta is not None:
                            B2.free_meta(meta)
            else:
                # Pass 2 was RAM-vetoed (or failed): preserve untouched first-pass rows & stream metadata
                # WITHOUT A1s_star in compared_for_qual!
                compared_for_qual = base_compared_for_qual
                qualified_vers_set = base_qualified_vers_set
                qual_streams = base_qual_streams
                final_stream_id = _compute_qual_stream_id(qual_streams, compared_for_qual, qualified_vers_set)
                for aname in list(admitted_specs.keys()) + ["A6birth_E8"]:
                    if aname in qps_arms and qps_arms[aname].get("status") == "ok":
                        qps_arms[aname]["qualified_stream_id"] = final_stream_id
        else:
            compared_for_qual = base_compared_for_qual + (["A1s_star"] if a1s_pass1_ok else [])
            final_stream_id = _compute_qual_stream_id(qual_streams, compared_for_qual, qualified_vers_set)
            for aname in list(admitted_specs.keys()) + ["A6birth_E8"]:
                if aname in qps_arms and qps_arms[aname].get("status") == "ok":
                    qps_arms[aname]["qualified_stream_id"] = final_stream_id
            if a1s_pass1_ok:
                qps_arms["A1s_star"]["qualified_stream_id"] = final_stream_id

        # 6. Isolated Peak Memory over Each REAL Transition's Own Window (cut, dense compaction, packed compaction)
        peak_mem = run_isolated_peak_memory(x_npy_path, scope["name"], vers, spine, branches_of, union_bytes_ref, threads=args.threads)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    cut_pm = peak_mem["cut"]
    print(f"  [R5-peak] cut(status={cut_pm.get('status')}, step={cut_pm.get('cut_step', cut_pm.get('attempted_cut_step'))}, "
          f"nat={cut_pm['natural_cut_triggered']}, exec={cut_pm['cut_executed']}): "
          f"peak_afull={cut_pm.get('peak_cut_afull_ratio')} "
          f"win_hwm_over_pre={cut_pm.get('window_hwm_growth_over_pre_mb')}MB | "
          f"comp({peak_mem['shadow_compaction']['pre_vis_mode']}): peak_afull={peak_mem['shadow_compaction']['peak_comp_afull_ratio']:.5f}x | "
          f"comp_packed({peak_mem['shadow_compaction_packed']['pre_vis_mode']}, surv_ok={peak_mem['shadow_compaction_packed']['survivor_membership_verified']}): "
          f"peak_afull={peak_mem['shadow_compaction_packed']['peak_comp_afull_ratio']:.5f}x", flush=True)

    # 7. Equivalent Cumulative Maintenance Through Publication on Full Event Stream
    maint = None if args.skip_maint else measure_cumulative_maintenance(
        scope, spine, branches_of, beta=0.20, threads=args.threads,
    )

    out = {
        "part": "R5",
        "scope": scope["name"],
        "dim": dim,
        "n_union": n_union,
        "n_versions": len(order),
        "union_bytes_ref": union_bytes_ref,
        "union_graph_digest": u_af["union_graph_digest"],
        "exact_cap_120_bytes": int(cap_120),
        "real_weights_meta": w_meta,
        "recall_qualified_stream_meta": {
            "stream_id": final_stream_id,
            "compared_arms": compared_for_qual,
            "nonempty_qual_streams": sorted(k for k, v in qual_streams.items() if v is not None),
            "n_stream_versions_total": len(all_stream_vers),
            "n_stream_versions_qualified": len(qualified_vers_set),
            "uniform_identical_to_full": (qual_streams.get("uniform") is full_streams["uniform"]),
            "real_weighted_identical_to_full": (
                qual_streams.get("real_weighted") is full_streams.get("real_weighted")
                if "real_weighted" in full_streams else None
            ),
        },
        "qps_arms": qps_arms,
        "peak_memory": peak_mem,
        "cumulative_maintenance": maint,
        "manifest": manifest,
        "complete": True,
    }
    valid_done = _validate_r5_complete(
        out, args.skip_maint, u_af["union_graph_digest"],
        expected_stream_names=expected_stream_names,
        expected_stream_vers=expected_all_stream_vers,
        graph_cache_dir=graph_cache_dir, scope=scope, spine=spine,
        branches_of=branches_of, threads=args.threads, data_fp=data_fp,
        full_streams=full_streams, real_stream_vers=real_stream_vers,
        real_stream_weights=real_stream_weights, qsplits=qsplits,
        gts_full=gts_full, n_stream=args.n_stream,
    )
    out["complete"] = bool(valid_done)
    cut_only_missing = (not valid_done and peak_mem["cut"].get("status") == "incomplete_counted_replay_diverged"
                        and _validate_r5_complete(dict(out, complete=False, incomplete_reason="cut_unpaired"),
                                                  args.skip_maint, u_af["union_graph_digest"], cut_required=False, **_vkw))
    if cut_only_missing:
        out["incomplete_reason"] = "cut_unpaired"
    RC.atomic_save_json(out_path, out)
    if valid_done:
        print(f"R5_DONE {out_path}", flush=True)
    elif cut_only_missing:
        print(f"R5_INCOMPLETE_CUT {out_path} (all else verified; cut counted replay diverged; resume re-measures the cut)", flush=True)
        sys.exit(3)
    else:
        print(f"R5_INCOMPLETE {out_path} (e.g. unclassified child failure or missing arm)", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
