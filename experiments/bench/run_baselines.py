#!/usr/bin/env python3
"""Existing indexes on one history: TANNS, Rewind-HNSW, ACORN and Filtered-DiskANN, all through the authors' code (baselines/).

  - TANNS and Rewind-HNSW support linear histories only and are measured on the spine versions, against a union graph of the spine.
  - Building and evaluation run in their own process group with separate time limits.
  - Memory is counted from allocated capacities in every shim.
"""
from __future__ import annotations
import argparse
import ast
import copy
import ctypes
import hashlib
import heapq
import itertools
import json
import logging
import math
import multiprocessing as mp
import os
import pickle
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
if DIR not in sys.path:
    sys.path.insert(0, DIR)
SRC = os.path.join(os.path.dirname(DIR), "src")
BASELINES = os.path.join(os.path.dirname(DIR), "baselines")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import espalier as B2
import espalier_solver as BS
import common as RC

c_f, c_i32, c_i64, c_u8, c_u32, c_u64, c_d = (
    B2.c_f, B2.c_i32, B2.c_i64, B2.c_u8,
    ctypes.POINTER(ctypes.c_uint32), B2.c_u64, B2.c_d,
)


def dir_tree_bytes(path: str) -> int:
    if os.path.isfile(path):
        return os.path.getsize(path)
    tot = 0
    if os.path.isdir(path):
        for r, _, fs in os.walk(path):
            for fn in fs:
                p = os.path.join(r, fn)
                if os.path.isfile(p):
                    tot += os.path.getsize(p)
    return tot


def collect_ext_commits(ext_root: str) -> dict:
    commits = {}
    if not ext_root or not os.path.isdir(ext_root):
        return commits
    for name in sorted(os.listdir(ext_root)):
        d = os.path.join(ext_root, name)
        if os.path.isdir(os.path.join(d, ".git")):
            p = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True)
            if p.returncode == 0:
                commits[name] = p.stdout.strip()
    return commits


def collect_ext_binary_hashes(dk_bin_dir: str) -> dict:
    bins = {
        "diskann_build_memory_index": os.path.join(dk_bin_dir, "build_memory_index"),
        "diskann_build_stitched_index": os.path.join(dk_bin_dir, "build_stitched_index"),
    }
    return {k: RC.file_sha256(p)[:24] for k, p in bins.items() if os.path.exists(p)}


import re


def _collect_descendant_pids(root_pid: int) -> set[int]:
    """Collect root_pid and all current direct/indirect child PIDs from /proc."""
    pids: set[int] = set()
    if root_pid <= 0:
        return pids
    stack = [int(root_pid)]
    while stack:
        p = stack.pop()
        if p in pids:
            continue
        pids.add(p)
        try:
            for tid in os.listdir(f"/proc/{p}/task"):
                cp = f"/proc/{p}/task/{tid}/children"
                if os.path.exists(cp):
                    for tok in open(cp).read().split():
                        c = int(tok)
                        if c not in pids:
                            stack.append(c)
        except OSError:
            pass
    return pids


def _try_create_own_cgroup() -> Optional[str]:
    """Attempt to create an exclusive per-attempt cgroup v2 directory if delegated to the current user.
    Returns the directory path if writable, else None (never reads a shared host cgroup counter!)."""
    try:
        cg_rel = ""
        with open("/proc/self/cgroup") as f:
            for line in f:
                parts = line.strip().split(":", 2)
                if len(parts) == 3 and parts[0] == "0":
                    cg_rel = parts[2].lstrip("/")
                    break
        if not cg_rel:
            return None
        parent_cg = os.path.join("/sys/fs/cgroup", cg_rel)
        if not os.access(parent_cg, os.W_OK):
            return None
        own = os.path.join(parent_cg, f"espalier_attempt_{os.getpid()}_{int(time.time() * 1000)}")
        os.mkdir(own)
        if os.path.exists(os.path.join(own, "memory.events")) and os.access(os.path.join(own, "cgroup.procs"), os.W_OK):
            return own
        try:
            os.rmdir(own)
        except OSError:
            pass
    except OSError:
        pass
    return None


def _read_own_cgroup_oom_kills(own_cgroup_dir: Optional[str]) -> Optional[int]:
    if not own_cgroup_dir:
        return None
    p = os.path.join(own_cgroup_dir, "memory.events")
    if not os.path.exists(p):
        return None
    try:
        for line in open(p):
            if line.startswith("oom_kill "):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def _check_kernel_oom_victim(attempt_pids: set[int]) -> Optional[int]:
    """Check kernel log for an OOM kill explicitly naming one of `attempt_pids`.
    Returns the matched victim PID, or None if unreadable or no attempt PID was killed by OOM."""
    if not attempt_pids:
        return None
    try:
        proc = subprocess.run(["dmesg"], capture_output=True, text=True, timeout=2)
        if proc.returncode != 0 or not proc.stdout:
            return None
        lines = proc.stdout.splitlines()[-300:]
        for line in reversed(lines):
            m = re.search(r"(?:Out of memory:\s*Killed process|oom-kill:.*pid=)\s*(\d+)", line)
            if m:
                vpid = int(m.group(1))
                if vpid in attempt_pids:
                    return vpid
    except Exception:
        pass
    return None


def _read_pid_hwm_kb(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def _kill_pgroup_safe(pid: int):
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    time.sleep(2.0)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _kill_descendants_tree(pid: int):
    """Terminate a process and any direct/indirect child processes cleanly (without killing the worker pgid)."""
    to_kill = []
    def _collect(p: int):
        try:
            for tid in os.listdir(f"/proc/{p}/task"):
                cp = f"/proc/{p}/task/{tid}/children"
                if os.path.exists(cp):
                    for tok in open(cp).read().split():
                        c = int(tok)
                        _collect(c)
                        to_kill.append(c)
        except OSError:
            pass
    _collect(pid)
    to_kill.append(pid)
    for p in to_kill:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass
    time.sleep(1.5)
    for p in to_kill:
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass


def _run_cmd_in_worker_pgroup(cmd: list[str], timeout_s: int, log_dir: str) -> Tuple[int, str, bool, Optional[int], bool, float]:
    """Run external CLI inside the worker's EXISTING process group (ONE kill boundary over worker + descendants)
    and stream stdout/stderr to files (ZERO PIPE deadlock!).
    Attributes OOM ONLY via attempt's own stderr / own dedicated cgroup / kernel OOM victim PID match!
    Returns (returncode, stderr_tail, own_cg_oom, kernel_victim_pid, high_rss_diag, peak_rss_mb)."""
    os.makedirs(log_dir, exist_ok=True)
    stdout_path = os.path.join(log_dir, "cli_stdout.log")
    stderr_path = os.path.join(log_dir, "cli_stderr.log")
    own_cg = _try_create_own_cgroup()
    oom_before = _read_own_cgroup_oom_kills(own_cg)
    total_ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    peak_rss_kb = 0
    tracked_pids: set[int] = set()
    try:
        with open(stdout_path, "wb") as f_out, open(stderr_path, "wb") as f_err:
            # NOTE: NO start_new_session=True so outer watchdog killpg(worker.pid) kills BOTH worker AND this CLI!
            proc = subprocess.Popen(cmd, stdout=f_out, stderr=f_err)
            tracked_pids.add(proc.pid)
            if own_cg:
                try:
                    with open(os.path.join(own_cg, "cgroup.procs"), "w") as fcg:
                        fcg.write(str(proc.pid))
                except OSError:
                    pass
            t0 = time.perf_counter()
            try:
                while True:
                    rc = proc.poll()
                    tracked_pids |= _collect_descendant_pids(proc.pid)
                    peak_rss_kb = max(peak_rss_kb, _read_pid_hwm_kb(proc.pid))
                    if rc is not None:
                        break
                    if time.perf_counter() - t0 > timeout_s:
                        _kill_descendants_tree(proc.pid)
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                        return -999, f"CLI build timeout after {timeout_s}s", False, None, (peak_rss_kb * 1024 >= int(0.85 * total_ram)), round(peak_rss_kb / 1024.0, 2)
                    time.sleep(0.5)
            except Exception:
                _kill_descendants_tree(proc.pid)
                raise
        stderr_tail = ""
        try:
            with open(stderr_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                sz = f.tell()
                f.seek(max(0, sz - 4096))
                stderr_tail = f.read().decode("utf-8", errors="replace")[-1500:]
        except OSError:
            pass
        oom_after = _read_own_cgroup_oom_kills(own_cg)
        own_cg_oom = bool(own_cg and oom_before is not None and oom_after is not None and oom_after > oom_before)
        victim_pid = _check_kernel_oom_victim(tracked_pids) if int(proc.returncode) in (-9, 137) else None
        high_rss_diag = bool(peak_rss_kb * 1024 >= int(0.85 * total_ram))
        return int(proc.returncode), stderr_tail, own_cg_oom, victim_pid, high_rss_diag, round(peak_rss_kb / 1024.0, 2)
    finally:
        if own_cg:
            try:
                os.rmdir(own_cg)
            except OSError:
                pass


def _classify_subproc_failure(rc: int, stderr_txt: str, own_cgroup_oom: bool = False,
                              kernel_oom_victim_pid: Optional[int] = None) -> Tuple[str, Optional[str]]:
    """Strict attempt-attributed failure classifier: OOM requires allocator failure in this attempt's
    stderr, own dedicated cgroup oom_kill, or kernel OOM killer log naming this attempt's PID."""
    low = (stderr_txt or "").lower()
    if rc == -999:
        return "timeout", None
    if rc in (-11, 139):
        return "crash_segfault", None
    for pat in ("bad_alloc", "out of memory", "cannot allocate memory", "memoryerror", "malloc failed"):
        if pat in low:
            return "oom", f"allocator_error:{pat}"
    if own_cgroup_oom:
        return "oom", "own_cgroup_oom_kill"
    if kernel_oom_victim_pid is not None:
        return "oom", f"kernel_oom_victim_pid:{int(kernel_oom_victim_pid)}"
    if rc in (-9, 137):
        return "killed_sigkill", None
    return "error", None


def _set_phase(phase_file: str, phase: str):
    if not phase_file:
        return
    tmp = phase_file + ".tmp"
    with open(tmp, "w") as f:
        f.write(phase)
    os.replace(tmp, phase_file)


def calibrate_and_interleave_uk(run_cal_fn, run_test_fn, gt_cal: np.ndarray, gt_test: np.ndarray,
                                gp_u: int, uk_ef: int, X: np.ndarray, Q_test: np.ndarray,
                                target: float = 0.95, ndist_available: bool = True) -> dict:
    chosen_ef, rec_cal, is_miss = RC.calibrate_ef_grid(
        lambda ef: RC.recall_at_k(run_cal_fn(ef)[0], gt_cal, 10),
        target=target,
    )
    oi_t, nd_t = run_test_fn(chosen_ef)
    rec_test = RC.recall_at_k(oi_t, gt_test, 10)
    if ndist_available and len(nd_t) and not bool(np.all(nd_t == np.uint64(0xFFFFFFFFFFFFFFFF))):
        nd_med: Optional[float] = float(np.median(nd_t))
    else:
        nd_med = None

    nq_t = len(Q_test)
    oi_u = np.empty((nq_t, 10), dtype=np.int32); od_u = np.empty((nq_t, 10), dtype=np.float32)
    nd_u = np.empty(nq_t, dtype=np.uint64); qs_u = np.empty(nq_t, dtype=np.float64)

    arm_reps, uk_reps, rat_reps = RC.paired_time_arm_vs_ref(
        lambda: run_test_fn(chosen_ef),
        lambda: RC.run_uk_search_once(gp_u, X, Q_test, uk_ef, 10, oi_u, od_u, nd_u, qs_u, 1),
        nq_t,
    )
    return {
        "ef": int(chosen_ef),
        "recall_cal": round(rec_cal, 5),
        "recall_test": round(rec_test, 5),
        "miss": bool(is_miss),
        "ms_med": float(np.median(arm_reps)),
        "ms_reps": [round(x, 6) for x in arm_reps],
        "uk_ms_med": float(np.median(uk_reps)),
        "uk_ms_reps": [round(x, 6) for x in uk_reps],
        "ratio_med": float(np.median(rat_reps)),
        "ratio_reps": [round(x, 6) for x in rat_reps],
        "ndist_med": nd_med,
        "ndist_available": bool(nd_med is not None),
    }


# ----------------------------------------------------------------------------
# Supervised Child Worker Dispatch (Own Process Group, Separate Build/Eval Phase)
# ----------------------------------------------------------------------------
def _ext_arm_worker(job_pkl: str, res_pkl: str):
    # Become process-group leader so parent watchdog kills this worker + ALL grandchild subprocesses!
    try:
        os.setsid()
    except OSError:
        pass

    with open(job_pkl, "rb") as f:
        job = pickle.load(f)
    arm = job["arm"]
    phase_file = job.get("phase_file", "")
    _set_phase(phase_file, "export")

    L = B2.lib()
    X = np.load(job["x_npy_path"], mmap_mode="r")
    if X.dtype != np.float32 or not X.flags["C_CONTIGUOUS"]:
        X = np.ascontiguousarray(X, dtype=np.float32)
    N, dim = int(X.shape[0]), int(X.shape[1])
    step = max(1, 4096 // (dim * 4))
    _ = float(X[::step, 0].sum())

    vers = job["vers"]
    order = job["order"]
    spine = job["spine"]
    branches_of = job["branches_of"]
    samp = job["samp"]
    q_cal_map = job["q_cal_map"]
    q_test_map = job["q_test_map"]
    gt_cal_map = job["gt_cal_map"]
    gt_test_map = job["gt_test_map"]
    uk_paths = job["uk_paths"]
    uk_ef_map = job["uk_ef_map"]
    uk_per_map = job["uk_per_map"]
    union_bytes_ref = int(job["union_bytes_ref"])
    spine_union_bytes_ref = int(job["spine_union_bytes_ref"])
    threads = int(job["threads"])
    build_cap_s = int(job["build_cap_s"])
    work_dir = job["arm_work_dir"]
    shim_hashes = job.get("shim_hashes") or {}
    ext_bin_hashes = job.get("ext_bin_hashes") or {}
    build_manifest = job.get("build_manifest") or {}
    all_cores = sorted(os.sched_getaffinity(0))

    spine_set = set(spine)
    spine_samp = [v for v in samp if v in spine_set]
    excluded_branch_samp = [v for v in samp if v not in spine_set]

    RC.malloc_trim_now()
    rss_before_kb, _ = RC.read_rss_kb()

    try:
        if arm in ("tanns_full", "tanns_comp"):
            variant = 0 if arm == "tanns_full" else 1
            so_path = os.path.join(BASELINES, "shim_tanns.so")
            if not os.path.exists(so_path):
                res = {"arm": arm, "status": "missing_dep", "reason": f"missing {so_path}"}
            else:
                TG = ctypes.CDLL(so_path)
                TG.tg_build.argtypes = [ctypes.c_int, c_f, c_i32, ctypes.c_int, c_i64, ctypes.c_int64,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int, c_d, ctypes.c_int64]
                TG.tg_build.restype = ctypes.c_void_p
                TG.tg_alloc_bytes.argtypes = [ctypes.c_void_p, c_i64]
                TG.tg_run_gid.argtypes = [ctypes.c_void_p, c_f, ctypes.c_int, ctypes.c_int64,
                                          ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i32, c_f, c_u64, c_d]
                TG.tg_free.argtypes = [ctypes.c_void_p]

                _set_phase(phase_file, "export")
                t_exp0 = time.perf_counter()
                elem_gid, ops, alive, ts_of = [], [], {}, {}
                prev = np.zeros(0, dtype=np.int32)
                for v in spine:
                    cur = vers[v]
                    dl = np.setdiff1d(prev, cur)
                    ad = np.setdiff1d(cur, prev)
                    for g in dl.tolist():
                        ops.append(-alive.pop(g) - 1)
                    for g in ad.tolist():
                        alive[g] = len(elem_gid)
                        ops.append(len(elem_gid))
                        elem_gid.append(g)
                    ts_of[v] = len(ops) - 1
                    prev = cur
                elem_arr = np.array(elem_gid, dtype=np.int32)
                ops_arr = np.array(ops, dtype=np.int64)
                export_s = time.perf_counter() - t_exp0

                _set_phase(phase_file, "build")
                secs = (ctypes.c_double * 2)()
                t0 = time.perf_counter()
                h = TG.tg_build(variant, X.ctypes.data_as(c_f), elem_arr.ctypes.data_as(c_i32), len(elem_arr),
                                ops_arr.ctypes.data_as(c_i64), len(ops_arr), dim, 16, 128,
                                ctypes.cast(secs, c_d), max(1, len(ops_arr) // 10))
                build_s = time.perf_counter() - t0

                _set_phase(phase_file, "load")
                t_ld0 = time.perf_counter()
                del elem_gid, ops, alive, elem_arr, ops_arr
                # Warmup one single-thread serving query so VisitedListPool reflects post-warmup serving state!
                if spine_samp:
                    v0 = spine_samp[0]
                    q0 = np.ascontiguousarray(q_cal_map[v0][: min(4, len(q_cal_map[v0]))], dtype=np.float32)
                    if len(q0) > 0:
                        _oi = np.empty((len(q0), 10), dtype=np.int32)
                        _od = np.empty((len(q0), 10), dtype=np.float32)
                        _nd = np.empty(len(q0), dtype=np.uint64)
                        _qs = np.empty(len(q0), dtype=np.float64)
                        TG.tg_run_gid(h, q0.ctypes.data_as(c_f), len(q0), ts_of[v0], 32, 10, 1,
                                      _oi.ctypes.data_as(c_i32), _od.ctypes.data_as(c_f),
                                      _nd.ctypes.data_as(c_u64), _qs.ctypes.data_as(c_d))
                alloc = np.zeros(6, dtype=np.int64)
                TG.tg_alloc_bytes(h, alloc.ctypes.data_as(c_i64))
                RC.malloc_trim_now()
                rss_after_kb, hwm_kb = RC.read_rss_kb()
                load_s = time.perf_counter() - t_ld0

                _set_phase(phase_file, "eval")
                t_ev0 = time.perf_counter()
                per = {}
                os.sched_setaffinity(0, {all_cores[0]})
                try:
                    for v in spine_samp:
                        ts = ts_of[v]
                        Q_cal, Q_test, gt_cal, gt_test = q_cal_map[v], q_test_map[v], gt_cal_map[v], gt_test_map[v]
                        def make_fn(Q_arr):
                            nq = len(Q_arr)
                            oi = np.empty((nq, 10), dtype=np.int32); od = np.empty((nq, 10), dtype=np.float32)
                            nd = np.empty(nq, dtype=np.uint64); qs = np.empty(nq, dtype=np.float64)
                            def fn(ef):
                                TG.tg_run_gid(h, Q_arr.ctypes.data_as(c_f), nq, ts, ef, 10, 1,
                                              oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
                                              nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d))
                                return oi, nd
                            return fn
                        gp_u = L.espalier_graph_load(uk_paths[v].encode())
                        try:
                            per[v] = calibrate_and_interleave_uk(
                                make_fn(Q_cal), make_fn(Q_test), gt_cal, gt_test, gp_u, uk_ef_map[v], X, Q_test,
                                ndist_available=False,
                            )
                        finally:
                            L.l3_graph_free(gp_u)
                    # Re-read serving-boundary retained allocations after warmed eval before free!
                    TG.tg_alloc_bytes(h, alloc.ctypes.data_as(c_i64))
                finally:
                    os.sched_setaffinity(0, set(all_cores))
                    TG.tg_free(h)
                eval_s = time.perf_counter() - t_ev0
                retained_index_bytes = int(alloc[0] + alloc[1] + alloc[2] + alloc[3])
                retained_scratch_bytes = int(alloc[4])
                total_bytes = int(alloc[5])

                assert set(per.keys()) == set(spine_samp), "TANNS missing expected spine versions"
                res = {
                    "arm": ["TANNS-full", "TANNS-comp"][variant],
                    "status": "ok",
                    "linear_only": True,
                    "eval_population": "spine_only",
                    "denominator_used": "spine_only",
                    "excluded_branch_versions": excluded_branch_samp,
                    "population_note": (
                        f"Linear-only system indexed on spine ({len(spine)} vers); excluded {len(excluded_branch_samp)} sampled branch versions"
                        if excluded_branch_samp else "Full scope is linear (spine == all versions)"
                    ),
                    "timing_boundary": "warmed_ctypes_batch_tg_run_gid_single_thread",
                    "ndist_available": False,
                    "build_settings": {
                        "variant": variant, "M": 16, "efC": 128, "threads": 1,
                        "shim_sha256": shim_hashes.get("shim_tanns.so", ""),
                        "compiler_flags": build_manifest.get("cxx_flags", ""),
                    },
                    "accounting_method": "C++ tg_alloc_bytes() measured at post-warmup serving boundary directly from allocated containers (ZERO upstream memory_cost(), ZERO inferred layout): element_store + direct NeighborTree/NeighborsMgr/SpanMgr/PossibleNeighborsMgr capacities & _Hashtable::__node_type + label_lookup_/locks + elem_to_gid; direct VisitedListPool separated as retained_search_scratch_bytes (per-call priority_queue is temporary scratch)",
                    "alloc_parts": {
                        "store_bytes": int(alloc[0]), "graph_bytes": int(alloc[1]),
                        "lookup_locks_bytes": int(alloc[2]), "elem_map_bytes": int(alloc[3]),
                        "retained_search_scratch_bytes": retained_scratch_bytes,
                    },
                    "retained_index_bytes": retained_index_bytes,
                    "retained_search_scratch_bytes": retained_scratch_bytes,
                    "serialized_bytes": None,
                    "total_bytes": total_bytes,
                    "mem_ratio": round(total_bytes / max(1, spine_union_bytes_ref), 6),
                    "mem_ratio_spine": round(total_bytes / max(1, spine_union_bytes_ref), 6),
                    "mem_ratio_dag": round(total_bytes / max(1, union_bytes_ref), 6),
                    "rss_growth_mb": round(max(0, rss_after_kb - rss_before_kb) / 1024.0, 2),
                    "rss_hwm_mb": round(hwm_kb / 1024.0, 2),
                    "stage_times_s": {
                        "export_s": round(export_s, 3), "build_s": round(build_s, 3),
                        "load_s": round(load_s, 3), "eval_s": round(eval_s, 3),
                    },
                    "export_s": round(export_s, 3),
                    "build_s": round(build_s, 3),
                    "load_s": round(load_s, 3),
                    "eval_s": round(eval_s, 3),
                    "summary": RC.summarize_per_version(per, uk_per=uk_per_map),
                    "per": per,
                }

        elif arm == "rewind":
            # Rewind-HNSW, authors' official code (uofc-dsil/rewind-hnsw @ 534c588, header-only, unmodified) behind
            # shim_rewind.so. Linear-only: replays the spine one version per batch, as the authors' driver does
            # (insertions on the build threads, then deletions); a chunk's every lifetime interval is its own label.
            so_path = os.path.join(BASELINES, "shim_rewind.so")
            if not os.path.exists(so_path):
                res = {"arm": "Rewind-HNSW", "status": "missing_dep", "reason": f"missing {so_path}"}
            else:
                RW = ctypes.CDLL(so_path)
                VP = ctypes.c_void_p
                RW.rw_build.restype = VP
                RW.rw_build.argtypes = [VP, VP, ctypes.c_int, VP, VP, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, VP]
                RW.rw_run_gid.argtypes = [VP, VP, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_int, VP, VP, VP, VP, VP]
                RW.rw_alloc_bytes.argtypes = [VP, VP]
                RW.rw_free.argtypes = [VP]

                _set_phase(phase_file, "export")
                t_exp0 = time.perf_counter()
                elem_gid, ops, alive = [], [], {}
                ver_end = np.zeros(len(spine), dtype=np.int64)
                t_of = {}
                prev = np.zeros(0, dtype=np.int32)
                for t_i, v in enumerate(spine):
                    cur = vers[v]
                    dl = np.setdiff1d(prev, cur)
                    ad = np.setdiff1d(cur, prev)
                    for g in ad.tolist():  # the driver's order within a batch: insertions, then deletions
                        alive[g] = len(elem_gid)
                        ops.append(len(elem_gid))
                        elem_gid.append(g)
                    for g in dl.tolist():
                        ops.append(-alive.pop(g) - 1)
                    ver_end[t_i] = len(ops)
                    t_of[v] = t_i
                    prev = cur
                elem_arr = np.array(elem_gid, dtype=np.int32)
                ops_arr = np.array(ops, dtype=np.int64)
                n_labels = int(len(elem_arr))
                n_deletes = int((ops_arr < 0).sum())
                export_s = time.perf_counter() - t_exp0

                _set_phase(phase_file, "build")
                secs = np.zeros(2, dtype=np.float64)
                t0 = time.perf_counter()
                h = RW.rw_build(X.ctypes.data, elem_arr.ctypes.data, n_labels, ops_arr.ctypes.data,
                                ver_end.ctypes.data, len(spine), dim, 16, 128, threads, secs.ctypes.data)
                build_s = time.perf_counter() - t0
                if not h:
                    raise RuntimeError("rw_build failed (HNSW_MAX_VERSIONS too small?)")

                _set_phase(phase_file, "load")
                t_ld0 = time.perf_counter()
                del elem_gid, ops, alive, elem_arr, ops_arr
                bad = np.zeros(1, dtype=np.int64)
                if spine_samp:  # one warm-up serving query, as for TANNS
                    v0 = spine_samp[0]
                    q0 = np.ascontiguousarray(q_cal_map[v0][: min(4, len(q_cal_map[v0]))], dtype=np.float32)
                    if len(q0) > 0:
                        _oi = np.empty((len(q0), 10), dtype=np.int32); _od = np.empty((len(q0), 10), dtype=np.float32)
                        _nd = np.empty(len(q0), dtype=np.uint64); _qs = np.empty(len(q0), dtype=np.float64)
                        RW.rw_run_gid(h, q0.ctypes.data, len(q0), t_of[v0], 32, 10, 1, _oi.ctypes.data,
                                      _od.ctypes.data, _nd.ctypes.data, _qs.ctypes.data, bad.ctypes.data)
                alloc = np.zeros(8, dtype=np.int64)
                RW.rw_alloc_bytes(h, alloc.ctypes.data)
                RC.malloc_trim_now()
                rss_after_kb, hwm_kb = RC.read_rss_kb()
                load_s = time.perf_counter() - t_ld0

                _set_phase(phase_file, "eval")
                t_ev0 = time.perf_counter()
                per = {}
                n_bad = 0
                os.sched_setaffinity(0, {all_cores[0]})
                try:
                    for v in spine_samp:
                        tv = t_of[v]
                        Q_cal, Q_test, gt_cal, gt_test = q_cal_map[v], q_test_map[v], gt_cal_map[v], gt_test_map[v]
                        def make_fn(Q_arr, tv=tv):
                            nq = len(Q_arr)
                            oi = np.empty((nq, 10), dtype=np.int32); od = np.empty((nq, 10), dtype=np.float32)
                            nd = np.empty(nq, dtype=np.uint64); qs = np.empty(nq, dtype=np.float64)
                            def fn(ef):
                                nonlocal n_bad
                                RW.rw_run_gid(h, Q_arr.ctypes.data, nq, tv, ef, 10, 1, oi.ctypes.data,
                                              od.ctypes.data, nd.ctypes.data, qs.ctypes.data, bad.ctypes.data)
                                n_bad += int(bad[0])
                                return oi, nd
                            return fn
                        gp_u = L.espalier_graph_load(uk_paths[v].encode())
                        try:
                            per[v] = calibrate_and_interleave_uk(
                                make_fn(Q_cal), make_fn(Q_test), gt_cal, gt_test, gp_u, uk_ef_map[v], X, Q_test,
                                ndist_available=False,
                            )
                        finally:
                            L.l3_graph_free(gp_u)
                    RW.rw_alloc_bytes(h, alloc.ctypes.data)
                finally:
                    os.sched_setaffinity(0, set(all_cores))
                    RW.rw_free(h)
                eval_s = time.perf_counter() - t_ev0
                if n_bad:
                    raise RuntimeError(f"Rewind-HNSW reported {n_bad} queries on versions no longer kept")
                total_bytes = int(alloc[5])

                assert set(per.keys()) == set(spine_samp), "Rewind-HNSW missing expected spine versions"
                res = {
                    "arm": "Rewind-HNSW",
                    "status": "ok",
                    "linear_only": True,
                    "eval_population": "spine_only",
                    "denominator_used": "spine_only",
                    "excluded_branch_versions": excluded_branch_samp,
                    "population_note": (
                        f"Linear-only system indexed on spine ({len(spine)} vers); excluded {len(excluded_branch_samp)} sampled branch versions"
                        if excluded_branch_samp else "Full scope is linear (spine == all versions)"
                    ),
                    "timing_boundary": "warmed_ctypes_batch_rw_run_gid_single_thread",
                    "ndist_available": False,
                    "build_settings": {
                        "M": 16, "efC": 128, "threads": threads, "seed": 100,
                        "code": "uofc-dsil/rewind-hnsw@534c588 (unmodified, header-only)",
                        "HNSW_MAX_VERSIONS": 32768, "HNSW_ENABLE_METRICS": 0,
                        "shim_sha256": shim_hashes.get("shim_rewind.so", ""),
                        "compiler_flags": "-O3 -std=c++20 -march=native -fopenmp -shared -fPIC",
                    },
                    "replay": {"versions": len(spine), "labels": n_labels, "deletes": n_deletes,
                               "physical_nodes": int(alloc[6]), "retained_deltas": int(alloc[7])},
                    "accounting_method": "rw_alloc_bytes(): level-0 block (max_elements x size_data_per_element_, vectors inline) + upper lists (malloc sizes) + pointer array + reverse-delta histories at allocated capacity (header + offset table + arena) + element levels + link/label locks + label map + elem->gid map; visited-list pool separate as scratch",
                    "alloc_parts": {
                        "level0_bytes": int(alloc[0]), "upper_bytes": int(alloc[1]),
                        "history_bytes": int(alloc[2]), "meta_bytes": int(alloc[3]),
                        "retained_search_scratch_bytes": int(alloc[4]),
                    },
                    "retained_index_bytes": total_bytes,
                    "retained_search_scratch_bytes": int(alloc[4]),
                    "serialized_bytes": None,
                    "total_bytes": total_bytes,
                    "mem_ratio": round(total_bytes / max(1, spine_union_bytes_ref), 6),
                    "mem_ratio_spine": round(total_bytes / max(1, spine_union_bytes_ref), 6),
                    "mem_ratio_dag": round(total_bytes / max(1, union_bytes_ref), 6),
                    "rss_growth_mb": round(max(0, rss_after_kb - rss_before_kb) / 1024.0, 2),
                    "rss_hwm_mb": round(hwm_kb / 1024.0, 2),
                    "stage_times_s": {
                        "export_s": round(export_s, 3), "build_s": round(build_s, 3),
                        "build_insert_s": round(float(secs[0]), 3), "build_delete_s": round(float(secs[1]), 3),
                        "load_s": round(load_s, 3), "eval_s": round(eval_s, 3),
                    },
                    "export_s": round(export_s, 3),
                    "build_s": round(build_s, 3),
                    "load_s": round(load_s, 3),
                    "eval_s": round(eval_s, 3),
                    "summary": RC.summarize_per_version(per, uk_per=uk_per_map),
                    "per": per,
                }

        elif arm.startswith("acorn_g"):
            gamma = int(arm.split("acorn_g", 1)[1])
            so_path = os.path.join(BASELINES, "shim_acorn.so")
            if not os.path.exists(so_path):
                res = {"arm": f"ACORN-g{gamma}", "status": "missing_dep", "reason": f"missing {so_path}"}
            else:
                AC = ctypes.CDLL(so_path)
                AC.ac_build.argtypes = [c_f, c_i32, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int, c_d]
                AC.ac_build.restype = ctypes.c_void_p
                AC.ac_alloc_bytes.argtypes = [ctypes.c_void_p, c_i64]
                AC.ac_free.argtypes = [ctypes.c_void_p]
                AC.ac_run_i32.argtypes = [ctypes.c_void_p, c_f, ctypes.c_int, c_u8, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_int, c_i32, c_f, c_u64, c_d]

                M, M_beta = 32, min(64, 2 * 32 * gamma)
                efC_derived = M * gamma  # Pinned ACORN constructor derives efConstruction = M * gamma
                _set_phase(phase_file, "export")
                t_exp0 = time.perf_counter()
                lid = np.arange(N, dtype=np.int32)
                export_s = time.perf_counter() - t_exp0

                _set_phase(phase_file, "build")
                secs = ctypes.c_double()
                h = AC.ac_build(X.ctypes.data_as(c_f), lid.ctypes.data_as(c_i32), N, dim, M, gamma, M_beta,
                                threads, N + 10, ctypes.byref(secs))
                build_s = float(secs.value)

                _set_phase(phase_file, "load")
                t_ld0 = time.perf_counter()
                alloc = np.zeros(5, dtype=np.int64)
                AC.ac_alloc_bytes(h, alloc.ctypes.data_as(c_i64))
                # Build resident SegmentVis* + ACTUAL compact int32 ver_to_slot lookup array + reusable uint8 filter buffer
                # (NO modeled RoutingTable that ACORN never builds! Drop Python slot_map before RSS read!)
                vis_meta = B2.build_adaptive_meta(spine, branches_of, vers, lid)
                ver_to_vid = {vn: i for i, vn in enumerate(order)}
                ver_to_slot_arr = np.asarray(
                    [int(vis_meta["slot_map"][vn]) if vis_meta["mode"] not in ("empty", "unfiltered") else 0
                     for vn in order],
                    dtype=np.int32,
                )
                vis_meta["slot_map"].clear()
                filt = np.zeros(N, dtype=np.uint8)
                actual_wrapper_route_bytes = int(ver_to_slot_arr.nbytes)
                filter_vis_bytes = int(vis_meta["total_meta_bytes"]) + actual_wrapper_route_bytes
                retained_scratch_bytes = int(filt.nbytes)
                del lid
                RC.malloc_trim_now()
                rss_after_kb, hwm_kb = RC.read_rss_kb()
                retained_index_bytes = int(alloc[4]) + filter_vis_bytes
                total_bytes = retained_index_bytes + retained_scratch_bytes
                load_s = time.perf_counter() - t_ld0

                _set_phase(phase_file, "eval")
                t_ev0 = time.perf_counter()
                per = {}
                os.sched_setaffinity(0, {all_cores[0]})
                try:
                    for v in samp:
                        slot_v = int(ver_to_slot_arr[ver_to_vid[v]])
                        rc_f = int(L.espalier_vis_fill_u8_filter(
                            ctypes.c_void_p(vis_meta["vis_ptr"]), slot_v, filt.ctypes.data_as(c_u8), N,
                        ))
                        assert rc_f == 0, f"espalier_vis_fill_u8_filter failed for {v}: rc={rc_f}"
                        # Verify exact mask membership against vers[v]!
                        nz_ids = np.flatnonzero(filt).astype(np.int32)
                        assert np.array_equal(nz_ids, vers[v]), (
                            f"ACORN filter mask mismatch for {v}: got {len(nz_ids)} != expected {len(vers[v])}"
                        )
                        Q_cal, Q_test, gt_cal, gt_test = q_cal_map[v], q_test_map[v], gt_cal_map[v], gt_test_map[v]
                        def make_fn(Q_arr):
                            nq = len(Q_arr)
                            oi = np.empty((nq, 10), dtype=np.int32); od = np.empty((nq, 10), dtype=np.float32)
                            nd = np.empty(nq, dtype=np.uint64); qs = np.empty(nq, dtype=np.float64)
                            def fn(ef):
                                AC.ac_run_i32(h, Q_arr.ctypes.data_as(c_f), nq, filt.ctypes.data_as(c_u8), ef, 10, 1,
                                              oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
                                              nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d))
                                return oi, nd
                            return fn
                        gp_u = L.espalier_graph_load(uk_paths[v].encode())
                        try:
                            per[v] = calibrate_and_interleave_uk(
                                make_fn(Q_cal), make_fn(Q_test), gt_cal, gt_test, gp_u, uk_ef_map[v], X, Q_test,
                            )
                        finally:
                            L.l3_graph_free(gp_u)
                finally:
                    os.sched_setaffinity(0, set(all_cores))
                    B2.free_meta(vis_meta)
                    AC.ac_free(h)
                eval_s = time.perf_counter() - t_ev0

                assert set(per.keys()) == set(samp), "ACORN missing expected samp versions"
                res = {
                    "arm": f"ACORN-g{gamma}",
                    "status": "ok",
                    "denominator_used": "full_union",
                    "gamma": gamma, "M": M, "M_beta": M_beta,
                    "filter_membership_verified": True,
                    "timing_boundary": "warmed_ctypes_batch_ac_run_i32_with_pre_materialized_version_filter_single_thread",
                    "build_settings": {
                        "M": M, "gamma": gamma, "M_beta": M_beta,
                        "efConstruction_derived_by_ctor": efC_derived,
                        "author_example_M_beta": 32,
                        "configured_M_beta_note": "M_beta=64 configured uniformly across gamma in {4,8,12}; ACORN ctor sets efConstruction=M*gamma",
                        "threads": threads,
                        "shim_sha256": shim_hashes.get("shim_acorn.so", ""),
                        "compiler_flags": build_manifest.get("cxx_flags", ""),
                    },
                    "accounting_method": "C++ ac_alloc_bytes() + resident SegmentVis* + actual int32 ver_to_slot array (no unbuilt RoutingTable); reusable uint8[N] filter separated as retained_search_scratch_bytes (faiss::VisitedTable is temporary per call)",
                    "alloc_parts": {
                        "vec_bytes": int(alloc[0]), "graph_bytes": int(alloc[1]),
                        "acorn_meta_bytes": int(alloc[2]),
                        "vis_bytes": int(vis_meta["total_meta_bytes"]),
                        "wrapper_slot_lut_bytes": actual_wrapper_route_bytes,
                        "retained_search_scratch_bytes": retained_scratch_bytes,
                    },
                    "retained_index_bytes": retained_index_bytes,
                    "retained_search_scratch_bytes": retained_scratch_bytes,
                    "serialized_bytes": None,
                    "total_bytes": total_bytes,
                    "mem_ratio": round(total_bytes / max(1, union_bytes_ref), 6),
                    "rss_growth_mb": round(max(0, rss_after_kb - rss_before_kb) / 1024.0, 2),
                    "rss_hwm_mb": round(hwm_kb / 1024.0, 2),
                    "stage_times_s": {
                        "export_s": round(export_s, 3), "build_s": round(build_s, 3),
                        "load_s": round(load_s, 3), "eval_s": round(eval_s, 3),
                    },
                    "export_s": round(export_s, 3),
                    "build_s": round(build_s, 3),
                    "load_s": round(load_s, 3),
                    "eval_s": round(eval_s, 3),
                    "summary": RC.summarize_per_version(per, uk_per=uk_per_map),
                    "per": per,
                }

        elif arm.startswith("diskann_"):
            mode = "filt" if "filt" in arm else "stitch"
            R = int(arm.split("R", 1)[1])
            so_path = os.path.join(BASELINES, "shim_diskann.so")
            dk_bin_dir = job["dk_bin_dir"]
            bin_name = "build_memory_index" if mode == "filt" else "build_stitched_index"
            bin_key = "diskann_build_memory_index" if mode == "filt" else "diskann_build_stitched_index"
            bin_path = os.path.join(dk_bin_dir, bin_name)
            if not (os.path.exists(so_path) and os.path.exists(bin_path)):
                res = {"arm": f"DiskANN-{mode}-R{R}", "status": "missing_dep", "reason": f"missing {so_path} or {bin_path}"}
            else:
                DK = ctypes.CDLL(so_path)
                DK.dk_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
                DK.dk_load.restype = ctypes.c_void_p
                DK.dk_alloc_bytes.argtypes = [ctypes.c_void_p, c_i64]
                DK.dk_free.argtypes = [ctypes.c_void_p]
                DK.dk_run_i32.argtypes = [ctypes.c_void_p, c_f, ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
                                          ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i32, c_f, c_u64, c_d]

                _set_phase(phase_file, "export")
                t_exp0 = time.perf_counter()
                shutil.rmtree(work_dir, ignore_errors=True)
                os.makedirs(work_dir, exist_ok=True)
                data_bin = os.path.join(work_dir, "data.bin")
                labels_txt = os.path.join(work_dir, "labels.txt")
                vidx = {v: i + 1 for i, v in enumerate(order)}
                with open(data_bin, "wb") as f:
                    np.array([N, dim], dtype=np.int32).tofile(f)
                    np.ascontiguousarray(X, dtype=np.float32).tofile(f)
                labs = [[] for _ in range(N)]
                for v in order:
                    lab = str(vidx[v])
                    for p_id in vers[v].tolist():
                        labs[p_id].append(lab)
                with open(labels_txt, "w") as f:
                    for l_ in labs:
                        f.write(",".join(l_) + "\n")
                del labs
                export_s = time.perf_counter() - t_exp0

                pre = os.path.join(work_dir, "idx", "index")
                os.makedirs(os.path.dirname(pre), exist_ok=True)
                if mode == "filt":
                    cmd = [bin_path, "--data_type", "float", "--dist_fn", "l2",
                           "--data_path", data_bin, "--index_path_prefix", pre, "--label_file", labels_txt,
                           "-R", str(R), "-L", "100", "--FilteredLbuild", "100", "--alpha", "1.2", "-T", str(threads)]
                    bset = {"mode": mode, "R": R, "L": 100, "FilteredLbuild": 100, "alpha": 1.2, "threads": threads}
                else:
                    cmd = [bin_path, "--data_type", "float",
                           "--data_path", data_bin, "--index_path_prefix", pre, "--label_file", labels_txt,
                           "-R", "32", "-L", "100", "--alpha", "1.2", "--stitched_R", str(R), "-T", str(threads)]
                    bset = {"mode": mode, "R": 32, "stitched_R": R, "L": 100, "alpha": 1.2, "threads": threads}
                bset["shim_sha256"] = shim_hashes.get("shim_diskann.so", "")
                bset["cli_binary_sha256"] = ext_bin_hashes.get(bin_key, "")

                _set_phase(phase_file, "build")
                t0 = time.perf_counter()
                rc, stderr_tail, own_cg_oom, victim_pid, high_rss_diag, cli_pk_mb = _run_cmd_in_worker_pgroup(cmd, build_cap_s, work_dir)
                build_s = time.perf_counter() - t0
                if rc != 0 or not os.path.exists(pre):
                    st_fail, oom_reason = _classify_subproc_failure(
                        rc, stderr_tail, own_cgroup_oom=own_cg_oom, kernel_oom_victim_pid=victim_pid,
                    )
                    res = {
                        "arm": f"DiskANN-{mode}-R{R}",
                        "status": st_fail,
                        "timeout_stage": "build" if rc == -999 else None,
                        "build_cap_s": int(build_cap_s),
                        "build_settings": bset,
                        "export_s": round(export_s, 3), "build_s": round(build_s, 3), "build_rc": rc,
                        "oom_evidence": bool(st_fail == "oom"), "oom_reason": oom_reason,
                        "high_rss_diagnostic": bool(high_rss_diag), "cli_peak_rss_mb": cli_pk_mb,
                        "stderr_tail": stderr_tail,
                    }
                else:
                    _set_phase(phase_file, "load")
                    t_ld0 = time.perf_counter()
                    ser_bytes = dir_tree_bytes(os.path.dirname(pre))
                    RC.malloc_trim_now()
                    rss_pre_load_kb, _ = RC.read_rss_kb()
                    h = DK.dk_load(pre.encode(), dim, 1, max(RC.R_EF_GRID))
                    alloc_pre_warmup = np.zeros(6, dtype=np.int64)
                    DK.dk_alloc_bytes(h, alloc_pre_warmup.ctypes.data_as(c_i64))
                    # Warmup DiskANN at serving boundary before counting retained scratch!
                    if samp:
                        v0 = samp[0]
                        q0 = np.ascontiguousarray(q_cal_map[v0][: min(4, len(q_cal_map[v0]))], dtype=np.float32)
                        if len(q0) > 0:
                            _oi = np.empty((len(q0), 10), dtype=np.int32)
                            _od = np.empty((len(q0), 10), dtype=np.float32)
                            _nd = np.empty(len(q0), dtype=np.uint64)
                            _qs = np.empty(len(q0), dtype=np.float64)
                            DK.dk_run_i32(h, q0.ctypes.data_as(c_f), len(q0), dim, str(vidx[v0]).encode(),
                                          128, 10, N, 1, _oi.ctypes.data_as(c_i32), _od.ctypes.data_as(c_f),
                                          _nd.ctypes.data_as(c_u64), _qs.ctypes.data_as(c_d))
                    alloc = np.zeros(6, dtype=np.int64)
                    DK.dk_alloc_bytes(h, alloc.ctypes.data_as(c_i64))
                    RC.malloc_trim_now()
                    rss_after_kb, hwm_kb = RC.read_rss_kb()
                    load_s = time.perf_counter() - t_ld0

                    _set_phase(phase_file, "eval")
                    t_ev0 = time.perf_counter()
                    per = {}
                    os.sched_setaffinity(0, {all_cores[0]})
                    try:
                        for v in samp:
                            lab_b = str(vidx[v]).encode()
                            Q_cal, Q_test, gt_cal, gt_test = q_cal_map[v], q_test_map[v], gt_cal_map[v], gt_test_map[v]
                            def make_fn(Q_arr):
                                nq = len(Q_arr)
                                oi = np.empty((nq, 10), dtype=np.int32); od = np.empty((nq, 10), dtype=np.float32)
                                nd = np.empty(nq, dtype=np.uint64); qs = np.empty(nq, dtype=np.float64)
                                def fn(Lc):
                                    DK.dk_run_i32(h, Q_arr.ctypes.data_as(c_f), nq, dim, lab_b, max(Lc, 10), 10, N, 1,
                                                  oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
                                                  nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d))
                                    return oi, nd
                                return fn
                            gp_u = L.espalier_graph_load(uk_paths[v].encode())
                            try:
                                per[v] = calibrate_and_interleave_uk(
                                    make_fn(Q_cal), make_fn(Q_test), gt_cal, gt_test, gp_u, uk_ef_map[v], X, Q_test,
                                )
                            finally:
                                L.l3_graph_free(gp_u)
                        # Re-measure serving-boundary retained allocations AFTER warmed benchmark (before free!)
                        DK.dk_alloc_bytes(h, alloc.ctypes.data_as(c_i64))
                    finally:
                        os.sched_setaffinity(0, set(all_cores))
                        DK.dk_free(h)
                    eval_s = time.perf_counter() - t_ev0
                    retained_index_bytes = int(alloc[0] + alloc[1] + alloc[2] + alloc[3])
                    retained_scratch_bytes = int(alloc[4])
                    total_bytes = int(alloc[5])
                    assert total_bytes > 0, "DiskANN dk_alloc_bytes returned 0!"

                    assert set(per.keys()) == set(samp), "DiskANN missing expected samp versions"
                    res = {
                        "arm": f"DiskANN-{mode}-R{R}",
                        "status": "ok",
                        "denominator_used": "full_union",
                        "mode": mode, "R": R,
                        "timing_boundary": "warmed_ctypes_batch_dk_run_i32_single_thread",
                        "build_settings": bset,
                        "accounting_method": "C++ dk_alloc_bytes() measured AFTER warmup at serving boundary: exact InMemDataStore + InMemGraphStore + direct _Hashtable::__node_type label maps + locks; post-warmup retained InMemQueryScratch (exact tsl::robin_set m_buckets capacity) separated as retained_search_scratch_bytes (per-query tmp_i is temporary scratch)",
                        "alloc_parts": {
                            "data_store_bytes": int(alloc[0]), "graph_store_bytes": int(alloc[1]),
                            "label_bytes": int(alloc[2]), "locks_fixed_bytes": int(alloc[3]),
                            "retained_search_scratch_bytes": retained_scratch_bytes,
                            "pre_warmup_scratch_bytes_diag": int(alloc_pre_warmup[4]),
                        },
                        "retained_index_bytes": retained_index_bytes,
                        "retained_search_scratch_bytes": retained_scratch_bytes,
                        "serialized_bytes": int(ser_bytes),
                        "total_bytes": total_bytes,
                        "mem_ratio": round(total_bytes / max(1, union_bytes_ref), 6),
                        "rss_growth_mb": round(max(0, rss_after_kb - rss_pre_load_kb) / 1024.0, 2),
                        "rss_hwm_mb": round(hwm_kb / 1024.0, 2),
                        "stage_times_s": {
                            "export_s": round(export_s, 3), "build_s": round(build_s, 3),
                            "load_s": round(load_s, 3), "eval_s": round(eval_s, 3),
                        },
                        "export_s": round(export_s, 3),
                        "build_s": round(build_s, 3),
                        "load_s": round(load_s, 3),
                        "eval_s": round(eval_s, 3),
                        "summary": RC.summarize_per_version(per, uk_per=uk_per_map),
                        "per": per,
                    }

        else:
            res = {"arm": arm, "status": "error", "reason": f"unknown external arm: {arm}"}
    except MemoryError as e:
        res = {
            "arm": arm, "status": "oom", "oom_evidence": True,
            "oom_reason": "python_memory_error", "reason": str(e),
        }
    except Exception as e:
        import traceback
        res = {"arm": arm, "status": "error", "reason": str(e), "traceback": traceback.format_exc()[-2000:]}

    with open(res_pkl, "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)


def run_arm_supervised(job: dict, build_cap_s: int, eval_cap_s: int,
                       export_cap_s: Optional[int] = None, load_cap_s: Optional[int] = None) -> dict:
    """Supervise worker + ALL descendants under ONE process-group kill boundary via clean subprocess exec
    (zero multiprocessing.spawn <stdin> fragility).
    Applies ONE deadline per stage (build_cap_s strictly to build stage only; export/load/eval each use
    their own stage clock). Only registered build timeout and attempt-attributed OOM are terminal failure outcomes;
    operational interruptions (export/load deadlines, eval cutoffs) are recorded as incomplete!"""
    eff_export_cap = int(export_cap_s) if export_cap_s is not None else max(1800, int(build_cap_s))
    eff_load_cap = int(load_cap_s) if load_cap_s is not None else max(1800, int(build_cap_s))
    with tempfile.TemporaryDirectory(prefix=f"ext_{job['arm']}_") as td:
        job_pkl = os.path.join(td, "job.pkl")
        res_pkl = os.path.join(td, "res.pkl")
        phase_file = os.path.join(td, "phase.txt")
        w_stderr_path = os.path.join(td, "worker_stderr.log")
        job["phase_file"] = phase_file
        with open(phase_file, "w") as f:
            f.write("export")
        with open(job_pkl, "wb") as f:
            pickle.dump(job, f, protocol=pickle.HIGHEST_PROTOCOL)

        own_cg = _try_create_own_cgroup()
        oom_before = _read_own_cgroup_oom_kills(own_cg)
        total_ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        env = os.environ.copy()
        extra_pp = f"{DIR}:{SRC}"
        env["PYTHONPATH"] = f"{extra_pp}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else extra_pp
        cmd = [sys.executable, os.path.abspath(__file__), "--internal-worker", job_pkl, res_pkl]
        t_start = time.perf_counter()
        t_export_start: float = t_start
        t_build_start: Optional[float] = None
        t_load_start: Optional[float] = None
        t_eval_start: Optional[float] = None
        cur_phase = "export"
        peak_rss_kb = 0
        tracked_pids: set[int] = set()
        try:
            with open(w_stderr_path, "wb") as f_werr:
                proc = subprocess.Popen(cmd, start_new_session=True, stderr=f_werr, env=env)
                tracked_pids.add(proc.pid)
                if own_cg:
                    try:
                        with open(os.path.join(own_cg, "cgroup.procs"), "w") as fcg:
                            fcg.write(str(proc.pid))
                    except OSError:
                        pass
                while proc.poll() is None:
                    tracked_pids |= _collect_descendant_pids(proc.pid)
                    peak_rss_kb = max(peak_rss_kb, _read_pid_hwm_kb(proc.pid))
                    try:
                        ph = open(phase_file).read().strip()
                        if ph and ph != cur_phase:
                            now_tr = time.perf_counter()
                            cur_phase = ph
                            if ph == "export":
                                t_export_start = now_tr
                            elif ph.startswith("build") and t_build_start is None:
                                t_build_start = now_tr
                            elif ph == "load" and t_load_start is None:
                                t_load_start = now_tr
                            elif ph == "eval" and t_eval_start is None:
                                t_eval_start = now_tr
                    except OSError:
                        pass
                    now = time.perf_counter()
                    # 1. Registered build cap applies STRICTLY to the build stage!
                    if cur_phase.startswith("build") and t_build_start is not None and (now - t_build_start) > build_cap_s:
                        _kill_pgroup_safe(proc.pid)
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                        return {
                            "arm": job["arm"], "status": "timeout",
                            "timeout_stage": "build", "timeout_substage": cur_phase,
                            "build_cap_s": int(build_cap_s),
                            "build_stage_elapsed_s": round(now - t_build_start, 2),
                            "total_elapsed_s": round(now - t_start, 2),
                            "elapsed_s": round(now - t_build_start, 2),
                            "child_peak_rss_mb": round(peak_rss_kb / 1024.0, 2),
                            "high_rss_diagnostic": bool(peak_rss_kb * 1024 >= int(0.85 * total_ram)),
                        }
                    # 2. Eval cutoff is NOT a terminal outcome -> record as incomplete!
                    if eval_cap_s > 0 and cur_phase == "eval" and t_eval_start is not None and (now - t_eval_start) > eval_cap_s:
                        _kill_pgroup_safe(proc.pid)
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                        return {
                            "arm": job["arm"], "status": "incomplete_eval_cutoff",
                            "cutoff_stage": "eval",
                            "eval_cap_s": int(eval_cap_s),
                            "eval_stage_elapsed_s": round(now - t_eval_start, 2),
                            "total_elapsed_s": round(now - t_start, 2),
                            "elapsed_s": round(now - t_eval_start, 2),
                            "child_peak_rss_mb": round(peak_rss_kb / 1024.0, 2),
                            "high_rss_diagnostic": bool(peak_rss_kb * 1024 >= int(0.85 * total_ram)),
                            "reason": f"Operational eval cutoff ({eval_cap_s}s) exceeded; the arm remains incomplete",
                        }
                    # 3. Export / load per-stage operational guards (measured from STAGE start, NOT worker start; non-terminal!)
                    if cur_phase == "export" and (now - t_export_start) > eff_export_cap:
                        _kill_pgroup_safe(proc.pid)
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                        return {
                            "arm": job["arm"], "status": "interrupted_stage_deadline",
                            "interrupted_stage": "export",
                            "stage_cap_s": int(eff_export_cap),
                            "stage_elapsed_s": round(now - t_export_start, 2),
                            "total_elapsed_s": round(now - t_start, 2),
                            "child_peak_rss_mb": round(peak_rss_kb / 1024.0, 2),
                            "reason": f"Operational export stage deadline ({eff_export_cap}s) exceeded; non-terminal",
                        }
                    if cur_phase == "load" and t_load_start is not None and (now - t_load_start) > eff_load_cap:
                        _kill_pgroup_safe(proc.pid)
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                        return {
                            "arm": job["arm"], "status": "interrupted_stage_deadline",
                            "interrupted_stage": "load",
                            "stage_cap_s": int(eff_load_cap),
                            "stage_elapsed_s": round(now - t_load_start, 2),
                            "total_elapsed_s": round(now - t_start, 2),
                            "child_peak_rss_mb": round(peak_rss_kb / 1024.0, 2),
                            "reason": f"Operational load stage deadline ({eff_load_cap}s) exceeded; non-terminal",
                        }
                    time.sleep(0.5)

            rc = int(proc.returncode if proc.returncode is not None else -1)
            elapsed = time.perf_counter() - t_start
            w_stderr_tail = ""
            try:
                with open(w_stderr_path, "rb") as f:
                    f.seek(0, os.SEEK_END)
                    sz = f.tell()
                    f.seek(max(0, sz - 4096))
                    w_stderr_tail = f.read().decode("utf-8", errors="replace")[-1500:]
            except OSError:
                pass
            oom_after = _read_own_cgroup_oom_kills(own_cg)
            own_cg_oom = bool(own_cg and oom_before is not None and oom_after is not None and oom_after > oom_before)
            victim_pid = _check_kernel_oom_victim(tracked_pids) if rc in (-9, 137) else None
            high_rss_diag = bool(peak_rss_kb * 1024 >= int(0.85 * total_ram))
            if rc != 0:
                st, oom_reason = _classify_subproc_failure(
                    rc, w_stderr_tail, own_cgroup_oom=own_cg_oom, kernel_oom_victim_pid=victim_pid,
                )
                return {
                    "arm": job["arm"], "status": st, "exitcode": rc,
                    "oom_evidence": bool(st == "oom"),
                    "oom_reason": oom_reason,
                    "high_rss_diagnostic": high_rss_diag,
                    "child_peak_rss_mb": round(peak_rss_kb / 1024.0, 2),
                    "stage_at_exit": cur_phase,
                    "elapsed_s": round(elapsed, 2),
                    "stderr_tail": w_stderr_tail,
                }
            if not os.path.exists(res_pkl):
                return {"arm": job["arm"], "status": "error", "reason": "child exited 0 without result", "stderr_tail": w_stderr_tail}
            res = pickle.load(open(res_pkl, "rb"))
            return res
        finally:
            if own_cg:
                try:
                    os.rmdir(own_cg)
                except OSError:
                    pass


def validate_ext_arm_row(arm: str, row: Optional[dict], expected_vers: List[str],
                         expected_build_cap: int, expected_eval_cap: int = 0) -> bool:
    """ONE authoritative terminal external-arm validator used at BOTH resume AND finalization.
    Accepts only these terminal outcomes:
      - 'ok' with complete per-version rows & summary & positive bytes
      - 'timeout' strictly at timeout_stage == 'build' with matching build_cap_s (eval/export/load cutoffs are NOT terminal!)
      - 'oom' with both oom_evidence=True and non-empty attempt-attributed oom_reason"""
    if not isinstance(row, dict):
        return False
    st = row.get("status")
    if st == "ok":
        if int(row.get("total_bytes", 0)) <= 0:
            return False
        per = row.get("per")
        if not isinstance(per, dict) or set(per.keys()) != set(expected_vers):
            return False
        for v in expected_vers:
            pv = per.get(v)
            if not isinstance(pv, dict):
                return False
            for k in ("ef", "recall_cal", "recall_test", "miss", "ms_med"):
                if k not in pv:
                    return False
        return isinstance(row.get("summary"), dict)
    if st == "timeout":
        # Only build-stage timeout matching expected_build_cap is terminal.
        return row.get("timeout_stage") == "build" and int(row.get("build_cap_s", -1)) == int(expected_build_cap)
    if st == "oom":
        return bool(row.get("oom_evidence")) and bool(row.get("oom_reason"))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--graph-cache-dir", default=None)
    ap.add_argument("--ext-root", default=os.path.join(os.path.dirname(DIR), "third_party"))
    ap.add_argument("--dk-bin-dir", default="")
    ap.add_argument("--r1-json", default="")
    ap.add_argument("--scope", required=True)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--arms", default="tanns_comp,rewind,acorn_g8,diskann_filt_R64")
    ap.add_argument("--cap-s", type=int, default=10800)
    ap.add_argument("--eval-cap-s", type=int, default=3600, help="Separate evaluation cap after build completes")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    dk_bin_dir = args.dk_bin_dir or os.path.join(args.ext_root, "DiskANN-cpp", "build", "apps")

    os.makedirs(args.out_dir, exist_ok=True)
    graph_cache_dir = args.graph_cache_dir or RC.default_graph_cache_dir(args.out_dir)
    os.makedirs(graph_cache_dir, exist_ok=True)

    scope = RC.load_scope_R(args.data_root, args.scope, dim=args.dim)
    scope_tag = RC.safe_fname(scope["name"])
    out_path = os.path.join(args.out_dir, f"r1_ext_{scope_tag}_d{args.dim}.json")

    X, vers, order, samp = scope["X"], scope["vers"], scope["order"], scope["samp"]
    if "spine" in scope and "branches_of" in scope:
        spine, branches_of = scope["spine"], scope["branches_of"]
    else:
        spine, branches_of, _ = BS.decompose_dag(scope["name"], order, vers)

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    qsplits = RC.get_or_create_qsplits(args.splits_dir, scope, samp)
    gts_full = RC.load_or_compute_gts(scope, samp, RC.gt_cache_dir_R(args.data_root))

    # Canonical union + spine denominators and persisted U_k from shared graph_cache_dir
    u_af = RC.compute_union_denominator(scope, threads=args.threads, elem_bytes=4, graph_cache_dir=graph_cache_dir)
    union_bytes_ref = int(u_af["total_bytes"])
    spine_u = np.unique(np.concatenate([vers[sv] for sv in spine])).astype(np.int32)
    if len(spine_u) == len(X):
        spine_union_bytes_ref = union_bytes_ref
        spine_union_digest = u_af["union_graph_digest"]
    else:
        sp_af = RC.compute_union_denominator(
            scope, threads=args.threads, elem_bytes=4, gids_override=spine_u, graph_cache_dir=graph_cache_dir,
        )
        spine_union_bytes_ref = int(sp_af["total_bytes"])
        spine_union_digest = sp_af["union_graph_digest"]

    uk_info = RC.prepare_uk_and_uh(
        scope, samp, qsplits, gts_full, graph_cache_dir=graph_cache_dir,
        threads=args.threads, need_uh=False,
    )

    # Cross-check R1's REAL reference fields (manifest.ref_artifacts / union_afull_denom)!
    if args.r1_json and os.path.exists(args.r1_json):
        r1_d = json.load(open(args.r1_json))
        r1_ref = ((r1_d.get("manifest") or {}).get("ref_artifacts") or {})
        r1_u_dig = (
            r1_ref.get("union_graph_digest")
            or (r1_d.get("union_afull_denom") or {}).get("union_graph_digest")
            or r1_d.get("union_graph_digest")
        )
        if not r1_u_dig:
            raise RuntimeError(f"R1 JSON {args.r1_json} missing union_graph_digest reference field!")
        if r1_u_dig != u_af["union_graph_digest"]:
            raise RuntimeError(
                f"R1_ext union_graph_digest ({u_af['union_graph_digest']}) != R1 ({r1_u_dig})"
            )
        r1_sp_dig = (
            r1_ref.get("spine_union_graph_digest")
            or (r1_d.get("spine_union_afull_denom") or {}).get("union_graph_digest")
        )
        if r1_sp_dig and r1_sp_dig != spine_union_digest:
            raise RuntimeError(
                f"R1_ext spine_union_graph_digest ({spine_union_digest}) != R1 ({r1_sp_dig})"
            )
        r1_uk_digs = r1_ref.get("uk_digests") or {}
        for v in samp:
            if v in r1_uk_digs and r1_uk_digs[v] != uk_info["uk_digests"][v]:
                raise RuntimeError(
                    f"R1_ext U_k digest for {v} ({uk_info['uk_digests'][v]}) != R1 ({r1_uk_digs[v]})"
                )

    ext_commits = collect_ext_commits(args.ext_root)
    shim_hashes = {fn: RC.file_sha256(os.path.join(BASELINES, fn))[:24]
                   for fn in ("shim_tanns.so", "shim_acorn.so", "shim_diskann.so", "shim_rewind.so")
                   if os.path.exists(os.path.join(BASELINES, fn))}
    ext_bin_hashes = collect_ext_binary_hashes(dk_bin_dir)
    build_manifest_path = os.path.join(BASELINES, "build_manifest.json")
    build_manifest = json.load(open(build_manifest_path)) if os.path.exists(build_manifest_path) else {}

    spine_samp = [v for v in samp if v in set(spine)]

    ref_artifacts = {
        "union_graph_digest": u_af["union_graph_digest"],
        "union_bytes_ref": union_bytes_ref,
        "spine_union_graph_digest": spine_union_digest,
        "spine_union_bytes_ref": spine_union_bytes_ref,
        "uk_digests": uk_info["uk_digests"],
        "ext_commits": ext_commits,
        "shim_hashes": shim_hashes,
        "ext_bin_hashes": ext_bin_hashes,
    }
    manifest = RC.build_run_manifest(
        "R1_ext", scope, qsplits, samp,
        config={"arms": arm_list, "cap_s": args.cap_s,
                "eval_cap_s": args.eval_cap_s, "threads": args.threads},
        gts_full=gts_full, ref_artifacts=ref_artifacts,
    )

    def _arm_valid(arm_name: str, row: Optional[dict]) -> bool:
        exp_v = spine_samp if arm_name in ("tanns_full", "tanns_comp", "rewind") else samp
        return validate_ext_arm_row(arm_name, row, exp_v, args.cap_s, args.eval_cap_s)

    out = RC.load_valid_checkpoint(out_path, manifest, no_resume=args.no_resume, invalidate_on_mismatch=True)
    if (out and out.get("complete")
            and all(_arm_valid(a, (out.get("arms") or {}).get(a)) for a in arm_list)):
        print(f"[R1-EXT] SKIP verified complete {out_path}", flush=True)
        return

    if not out:
        out = {
            "part": "R1_ext",
            "manifest": manifest,
            "scope": scope["name"],
            "dim": args.dim,
            "ext_root": os.path.abspath(args.ext_root),
            "ext_commits": ext_commits,
            "shim_hashes": shim_hashes,
            "ext_bin_hashes": ext_bin_hashes,
            "union_bytes_ref": union_bytes_ref,
            "union_graph_digest": u_af["union_graph_digest"],
            "spine_union_bytes_ref": spine_union_bytes_ref,
            "spine_union_graph_digest": spine_union_digest,
            "n_union_dag": int(len(X)),
            "n_union_spine": int(len(spine_u)),
            "arms": {},
            "complete": False,
        }

    out["U_k"] = uk_info["U_k"]
    out["U_k_digests"] = uk_info["uk_digests"]
    out["U_k_summary"] = RC.summarize_per_version(uk_info["U_k"])
    out["U_k_spine_summary"] = RC.summarize_per_version({v: uk_info["U_k"][v] for v in spine_samp})
    work_tmp = tempfile.mkdtemp(prefix=f"r1ext_{scope_tag}_d{args.dim}_")
    x_npy_path, _ = RC.ensure_x_npy(scope, work_tmp)
    uk_mkey = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]

    try:
        q_cal_map, q_test_map, gt_cal_map, gt_test_map = {}, {}, {}, {}
        for v in samp:
            qc, qt, gc_, gt_ = RC.get_version_queries_and_gt(scope, v, qsplits[v], gts_full[v])
            q_cal_map[v] = qc; q_test_map[v] = qt
            gt_cal_map[v] = gc_; gt_test_map[v] = gt_

        # Run EVERY requested arm independently — preserve validated terminal rows ('ok', 'timeout', 'oom') on resume!
        for arm in arm_list:
            prev_r = out["arms"].get(arm)
            if _arm_valid(arm, prev_r):
                print(f"[R1-EXT] SKIP {arm} (validated terminal status={prev_r.get('status')})", flush=True)
                continue
            arm_build_cap = args.cap_s
            arm_wdir = os.path.join(args.work_dir, f"{scope_tag}_d{args.dim}_{arm}_{uk_mkey[:8]}")
            print(f"[R1-EXT] {scope_tag}_d{args.dim} running {arm} (build_cap={arm_build_cap}s, eval_cap={args.eval_cap_s}s)...", flush=True)
            job = {
                "arm": arm, "x_npy_path": x_npy_path,
                "vers": vers, "order": order, "spine": spine, "branches_of": branches_of, "samp": samp,
                "q_cal_map": q_cal_map, "q_test_map": q_test_map,
                "gt_cal_map": gt_cal_map, "gt_test_map": gt_test_map,
                "uk_paths": uk_info["uk_paths"],
                "uk_ef_map": {v: uk_info["U_k"][v]["ef"] for v in samp},
                "uk_per_map": uk_info["U_k"],
                "union_bytes_ref": union_bytes_ref,
                "spine_union_bytes_ref": spine_union_bytes_ref,
                "threads": args.threads,
                "build_cap_s": arm_build_cap,
                "arm_work_dir": arm_wdir,
                "dk_bin_dir": dk_bin_dir,
                "shim_hashes": shim_hashes,
                "ext_bin_hashes": ext_bin_hashes,
                "build_manifest": build_manifest,
            }
            r = run_arm_supervised(job, build_cap_s=arm_build_cap, eval_cap_s=args.eval_cap_s)
            shutil.rmtree(arm_wdir, ignore_errors=True)
            out["arms"][arm] = r
            RC.atomic_save_json(out_path, out)
            print(f"  [R1-EXT] {arm:20s} status={r.get('status')} mem={r.get('mem_ratio')} "
                  f"med/Uk={(r.get('summary') or {}).get('ratio_med')} build_s={r.get('build_s')}", flush=True)

        # Use the EXACT SAME terminal validator at finalization as on resume!
        all_term = all(_arm_valid(a, out["arms"].get(a)) for a in arm_list)
        out["complete"] = bool(all_term)
        out["incomplete_arms"] = [a for a in arm_list if not _arm_valid(a, out["arms"].get(a))]
        RC.atomic_save_json(out_path, out)
        if all_term:
            print(f"R1_EXT_DONE {out_path}", flush=True)
        else:
            print(f"R1_EXT_INCOMPLETE {out_path} incomplete={out['incomplete_arms']}", flush=True)
            sys.exit(2)
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--internal-worker":
        _ext_arm_worker(sys.argv[2], sys.argv[3])
    else:
        main()
