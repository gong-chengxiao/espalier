#!/usr/bin/env python3
"""Shared engine of the experiments: scope loading, graph building and caching, query splits, exact ground truth,
ef calibration, paired latency measurement, memory accounting, layout solvers under a byte cap, and the online manager.

  - Memory is counted from allocated C++ capacities (graphs, visibility, routing), and byte caps are exact integers.
  - LiveOnlineManager keeps graphs and visibility only, and tracks its peak memory during every operation.
  - Graphs, ground truth, query splits and checkpoints are bound to fingerprints of the data, code and configuration.
"""
from __future__ import annotations
import ctypes
from decimal import Decimal, ROUND_FLOOR
import fcntl
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple
import uuid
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

# Constants of the experiments
R_EF_GRID = [
    16, 24, 32, 48, 64, 96, 128, 192, 256, 384,
    512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192,
]
REPS = 3
MIN_REP_S = float(os.environ.get("ESPALIER_MIN_REP_S", 0.25))  # shortest timed repetition; only the smoke test lowers it
D1_E_LIST = [2, 4, 8, 16, 32]
D2_S_LIST = [0.3, 0.4, 0.5, 0.6, 0.7]
BUDGETS = [1.10, 1.20, 1.35]
QSPLIT_SEED = 20261208

c_f, c_i32, c_i64, c_u8, c_u16, c_u64, c_d = (
    B2.c_f, B2.c_i32, B2.c_i64, B2.c_u8, B2.c_u16, B2.c_u64, B2.c_d
)


def budget_cap_bytes(budget: float, union_bytes_ref: int) -> int:
    """Exact integer byte cap = floor(Decimal(str(budget)) * union_bytes_ref)."""
    d = Decimal(f"{budget:.6f}") * Decimal(int(union_bytes_ref))
    return int(d.to_integral_value(rounding=ROUND_FLOOR))


def p95_linear(xs: List[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(float(x) for x in xs)
    idx = 0.95 * (len(s) - 1)
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (idx - lo) * (s[hi] - s[lo])


def weighted_mean_and_p95(vals: List[float], weights: List[float]) -> Tuple[float, float]:
    """Instance-weighted mean and linear-interpolated order-statistic p95.
    For integer multiplicities w_i >= 1, equals exact p95_linear on the expanded multiset of size W = sum(w_i)."""
    if not vals:
        return 0.0, 0.0
    arr_v = np.asarray(vals, dtype=np.float64)
    arr_w = np.asarray(weights, dtype=np.float64)
    mask = arr_w > 0
    arr_v = arr_v[mask]
    arr_w = arr_w[mask]
    wsum = float(arr_w.sum())
    if len(arr_v) == 0 or wsum <= 0:
        return float(np.mean(vals)), p95_linear(vals)
    wmean = float(np.sum(arr_v * arr_w) / wsum)
    order = np.argsort(arr_v, kind="mergesort")
    sv = arr_v[order]
    sw = arr_w[order]
    if wsum <= 1.0 + 1e-12:
        return wmean, float(sv[-1])

    # Linear interpolation at position pos = 0.95 * (W - 1) in 0-indexed sorted multiset [0 .. W-1]
    pos = 0.95 * (wsum - 1.0)
    lo_rank = math.floor(pos)
    hi_rank = min(math.ceil(pos), math.floor(wsum - 1.0 + 1e-9))
    frac = pos - lo_rank
    cum = np.cumsum(sw)

    def val_at_rank(r: float) -> float:
        # Element i covers ranks [cum[i-1], cum[i])
        idx = int(np.searchsorted(cum, r, side="right"))
        return float(sv[min(idx, len(sv) - 1)])

    v_lo = val_at_rank(lo_rank)
    v_hi = val_at_rank(hi_rank)
    return wmean, float(v_lo + frac * (v_hi - v_lo))


def read_rss_kb() -> Tuple[int, int]:
    rss, hwm = 0, 0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1])
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1])
    except Exception:
        pass
    return rss, hwm


def malloc_trim_now():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def atomic_save_json(path: str, obj: dict):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def is_valid_json_file(path: str) -> bool:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    try:
        with open(path) as f:
            json.load(f)
        return True
    except Exception:
        return False


def safe_fname(s: str) -> str:
    return s.replace(":", "_").replace("/", "_").replace("|", "__")


def file_sha256(path: str) -> str:
    if not path or not os.path.exists(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def default_graph_cache_dir(out_dir: str = "") -> str:
    """Shared persistent-disk graph & calibration cache across R1, R1-ext, R2, R3, R5, R6."""
    env = os.environ.get("ESPALIER_GRAPH_CACHE_DIR", "").strip()
    if env:
        return env
    if out_dir:
        return os.path.join(os.path.dirname(os.path.abspath(out_dir)), "graph_cache")
    return os.path.abspath("graph_cache")


def gids_digest(gids: np.ndarray) -> str:
    """Exact SHA256 digest of ordered int32 segment membership."""
    arr = np.ascontiguousarray(gids, dtype=np.int32)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:24]


def gts_fingerprint(gts_full: Dict[str, np.ndarray], vers_list: List[str]) -> str:
    h = hashlib.sha256()
    for v in sorted(vers_list):
        arr = np.ascontiguousarray(gts_full[v], dtype=np.int32)
        h.update(f"{v}:{arr.shape}:".encode())
        h.update(arr.tobytes())
    return h.hexdigest()[:24]


def scope_data_fingerprint(scope: dict) -> str:
    """Full-input deterministic fingerprint of scope data:
    full SHA-256 of X (no sampling) + full membership bytes for EVERY version in scope['order']."""
    h = hashlib.sha256()
    X = scope["X"]
    xd = DL.corpus_x_digest(X)
    h.update(f"{scope['name']}:{scope['dim']}:{X.shape[0]}:{X.shape[1]}:{len(scope['order'])}:{xd}\0".encode())
    for v in scope["order"]:
        arr = np.ascontiguousarray(scope["vers"][v], dtype=np.int32)
        h.update(f"{v}:{len(arr)}:".encode())
        h.update(arr.tobytes())
        h.update(b"\0")
    return h.hexdigest()[:32]


def qsplits_fingerprint(qsplits: Dict[str, dict], vers_list: List[str]) -> str:
    h = hashlib.sha256()
    for v in sorted(vers_list):
        s = qsplits[v]
        h.update(f"{v}:{s['nq']}:{s.get('query_pool_sha256','')}:{s['cal_idx']}:{s['test_idx']};".encode())
    return h.hexdigest()[:24]


def build_run_manifest(part: str, scope: dict, qsplits: Optional[Dict[str, dict]],
                       eval_vers: List[str], config: dict,
                       gts_full: Optional[Dict[str, np.ndarray]] = None,
                       ref_artifacts: Optional[dict] = None) -> dict:
    """Build strict checkpoint identity manifest bound to code, binary, dependency bundle, platform,
    threads, full data, splits, GT, and reference graph digests."""
    snap_sha = os.environ.get("ESPALIER_SNAPSHOT_SHA256", "")
    cpu_plat = os.environ.get("ESPALIER_CPU_PLATFORM", "")
    dep_sha = os.environ.get("ESPALIER_DEP_BUNDLE_SHA256", "")
    if not snap_sha:
        h = hashlib.sha256()
        for d in (DIR, SRC):
            if os.path.isdir(d):
                for fn in sorted(os.listdir(d)):
                    if fn.endswith((".cc", ".h", ".py", ".sh")):
                        p = os.path.join(d, fn)
                        if os.path.isfile(p):
                            h.update(f"{os.path.basename(d)}/{fn}\0".encode())
                            h.update(open(p, "rb").read() + b"\0")
        snap_sha = "live:" + h.hexdigest()[:32]
    core_so_sha = file_sha256(B2.CORE_PATH)[:24]
    return {
        "schema_version": 4,
        "part": part,
        "scope": scope["name"],
        "dim": int(scope["dim"]),
        "snapshot_sha256": snap_sha,
        "core_so_sha256": core_so_sha,
        "dep_bundle_sha256": dep_sha,
        "cpu_platform": cpu_plat,
        "data_fingerprint": scope_data_fingerprint(scope),
        "split_fingerprint": qsplits_fingerprint(qsplits, eval_vers) if (qsplits and eval_vers) else "",
        "gt_fingerprint": gts_fingerprint(gts_full, eval_vers) if (gts_full and eval_vers) else "",
        "ref_artifacts": ref_artifacts or {},
        "config": config,
    }


def _verify_cached_graph_meta_and_file(
    sdir: str, key: str, data_fp: str, core_sha: str, gd: str,
    M: int, efC: int, threads: int, seed: int = 100,
    expected_digest: Optional[str] = None,
) -> Optional[dict]:
    """Shared strict graph-cache validator: checks metadata fields, build config,
    persisted .bgraph existence/non-emptiness, AND actual on-disk file SHA256 digest."""
    mpath = os.path.join(sdir, f"g_{key}.meta.json")
    if not os.path.exists(mpath):
        return None
    try:
        meta = json.load(open(mpath))
        bcfg = meta.get("build_cfg") or {}
        gpath = meta.get("graph_path", "")
        meta_dig = meta.get("graph_digest")
        if not (
            meta.get("key") == key
            and meta.get("data_fingerprint") == data_fp
            and meta.get("core_so_sha256") == core_sha
            and meta.get("gids_sha256") == gd
            and int(bcfg.get("M", -1)) == int(M)
            and int(bcfg.get("efC", -1)) == int(efC)
            and int(bcfg.get("threads", -1)) == int(threads)
            and int(bcfg.get("seed", -1)) == int(seed)
            and bool(meta_dig)
            and (expected_digest is None or meta_dig == expected_digest)
            and gpath and os.path.exists(gpath)
            and os.path.getsize(gpath) > 0
            and file_sha256(gpath) == meta_dig
        ):
            return None
        return meta
    except Exception:
        return None


def verify_cached_graph_meta(
    graph_cache_dir: str, scope_name: str, dim: int, data_fp: str,
    gids: np.ndarray, expected_digest: str, M: int = 16, efC: int = 128,
    threads: int = 32, seed: int = 100,
) -> bool:
    """Verify that `expected_digest` matches a real persisted graph artifact in `graph_cache_dir`
    (including its actual on-disk file SHA256 digest) for the exact (scope, dim, data_fp, ordered gids,
    M, efC, threads, seed, core_so_sha)."""
    if not graph_cache_dir or not expected_digest:
        return False
    gids_c = np.ascontiguousarray(gids, dtype=np.int32)
    gd = gids_digest(gids_c)
    key, core_sha = _graph_cache_key(scope_name, dim, data_fp, gd, M=M, efC=efC, threads=threads, seed=seed)
    sdir = os.path.join(graph_cache_dir, f"{safe_fname(scope_name)}_d{dim}")
    return _verify_cached_graph_meta_and_file(
        sdir, key, data_fp, core_sha, gd, M=M, efC=efC, threads=threads, seed=seed,
        expected_digest=expected_digest,
    ) is not None


def validate_internal_arm_row(arm_name: str, row: Optional[dict], expected_vers: List[str],
                              n_versions: Optional[int] = None,
                              require_graph_digest: bool = True,
                              require_weighted: bool = False,
                              graph_cache_dir: Optional[str] = None,
                              scope: Optional[dict] = None,
                              spine: Optional[List[str]] = None,
                              branches_of: Optional[Dict[str, List[str]]] = None,
                              threads: int = 32,
                              data_fp: Optional[str] = None) -> bool:
    """Validate that a checkpointed internal arm row is complete, terminal, and matches expected versions
    and verified artifact identities (including arm/segment digests checked against graph_cache_dir)
    before any resume skip or finalization."""
    if not isinstance(row, dict):
        return False
    if row.get("inapplicable") is True:
        return bool(row.get("reason"))
    if arm_name in ("D1_best", "D2_tuned") and row.get("status") == "no_in_budget_candidate":
        return "cap_bytes" in row
    if int(row.get("total_bytes", 0)) <= 0 or not isinstance(row.get("afull"), dict):
        return False
    per = row.get("per")
    if not isinstance(per, dict) or set(per.keys()) != set(expected_vers):
        return False
    for v in expected_vers:
        pv = per.get(v)
        if not isinstance(pv, dict):
            return False
        for req_k in ("ef", "recall_cal", "recall_test", "miss", "ms_med"):
            if req_k not in pv:
                return False
    if not isinstance(row.get("summary"), dict):
        return False
    if require_weighted and not isinstance(row.get("weighted_metrics"), dict):
        return False
    if arm_name == "SIEVE_greedy" and not isinstance(row.get("cost_model_validation"), dict):
        return False

    eff_dfp = data_fp or (scope_data_fingerprint(scope) if scope is not None else None)
    if arm_name == "A1s_star":
        if row.get("upper_is_estimated", True):
            return False
        if n_versions is not None and int(row.get("n_measured_graphs", -1)) != int(n_versions):
            return False
        if graph_cache_dir and scope is not None and eff_dfp:
            # Verify sampled U_k graphs exist in graph_cache_dir with intact file digests
            sdir = os.path.join(graph_cache_dir, f"{safe_fname(scope['name'])}_d{int(scope['dim'])}")
            for v in expected_vers:
                gids_v = np.ascontiguousarray(scope["vers"][v], dtype=np.int32)
                gd_v = gids_digest(gids_v)
                key, core_sha = _graph_cache_key(
                    scope["name"], int(scope["dim"]), eff_dfp, gd_v,
                    M=16, efC=128, threads=threads, seed=100,
                )
                if _verify_cached_graph_meta_and_file(
                    sdir, key, eff_dfp, core_sha, gd_v, M=16, efC=128, threads=threads, seed=100,
                ) is None:
                    return False
        return True

    if require_graph_digest:
        if arm_name.startswith("A6birth"):
            ep_digs = row.get("epoch_graph_digests")
            if not isinstance(ep_digs, list) or len(ep_digs) == 0:
                return False
            if graph_cache_dir and scope is not None and spine is not None and branches_of is not None and eff_dfp:
                try:
                    E_val = int(row.get("E") or arm_name.split("E", 1)[1])
                except Exception:
                    return False
                spans_a6 = build_d1_spans(len(spine), min(E_val, len(spine)))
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
                    else:
                        if not verify_cached_graph_meta(
                            graph_cache_dir, scope["name"], int(scope["dim"]), eff_dfp,
                            born, str(ep_digs[e_i]), M=16, efC=128, threads=threads,
                        ):
                            return False
        else:
            arm_dig = row.get("arm_graph_digest")
            seg_digs = row.get("seg_graph_digests")
            if not arm_dig or not isinstance(seg_digs, list) or len(seg_digs) == 0:
                return False
            # Segment metadata (`segs`) is REQUIRED so arm_graph_digest cannot be bypassed!
            segs_meta = row.get("segs")
            if not isinstance(segs_meta, list) or len(segs_meta) != len(seg_digs):
                return False
            if any(
                (not isinstance(s, dict))
                or s.get("graph_digest") != d
                or not s.get("vis_digest")
                for s, d in zip(segs_meta, seg_digs)
            ):
                return False
            rt_b = int((row.get("afull") or {}).get("routing_bytes", 0))
            exp_arm_dig = hashlib.sha256(
                json.dumps(
                    {"segs": seg_digs, "vis": [s.get("vis_digest", "") for s in segs_meta], "rt_b": rt_b},
                    sort_keys=True,
                ).encode()
            ).hexdigest()[:24]
            if arm_dig != exp_arm_dig:
                return False
            if graph_cache_dir and scope is not None and spine is not None and branches_of is not None and eff_dfp:
                spans = row.get("seg_spans")
                if not isinstance(spans, list) or len(spans) != len(seg_digs):
                    return False
                is_sp_only = arm_name.endswith("_spine") or (row.get("indexed_population") == "spine_only")
                eff_br = ({sv: [] for sv in spine} if is_sp_only else branches_of)
                seg_u, _, _, _ = route_versions_to_spans([(int(l), int(r)) for l, r in spans], spine, eff_br, scope["vers"])
                if len(seg_u) != len(seg_digs):
                    return False
                for u_gids, dig in zip(seg_u, seg_digs):
                    if not verify_cached_graph_meta(
                        graph_cache_dir, scope["name"], int(scope["dim"]), eff_dfp,
                        u_gids, str(dig), M=16, efC=128, threads=threads,
                    ):
                        return False
    return True


def load_valid_checkpoint(path: str, expected_manifest: dict, no_resume: bool = False,
                          invalidate_on_mismatch: bool = False) -> Optional[dict]:
    """Load checkpoint ONLY if manifest matches strictly on code, binary, data, split, GT, ref artifacts,
    config, and platform. Refuses (raises RuntimeError) or invalidates on mismatch."""
    if no_resume or not os.path.exists(path):
        return None
    if not is_valid_json_file(path):
        if invalidate_on_mismatch:
            return None
        raise RuntimeError(f"Corrupted/invalid checkpoint JSON at {path}; pass --no-resume or use an empty out_dir.")
    data = json.load(open(path))
    saved = data.get("manifest")
    if saved != expected_manifest:
        diffs = []
        for k in sorted(set(expected_manifest.keys()) | set((saved or {}).keys())):
            if (saved or {}).get(k) != expected_manifest.get(k):
                diffs.append(f"{k}: saved={(saved or {}).get(k)!r} != expected={expected_manifest.get(k)!r}")
        if invalidate_on_mismatch:
            print(f"[CHECKPOINT INVALIDATED] {path} due to manifest change:\n  " + "\n  ".join(diffs), flush=True)
            return None
        raise RuntimeError(
            f"Checkpoint manifest mismatch at {path}; refusing to mix runs!\n  " + "\n  ".join(diffs)
        )
    return data


def recall_at_k(res: np.ndarray, gt: np.ndarray, k: int = 10) -> float:
    """Exact recall@k excluding -1 padding from BOTH res and gt."""
    hits = 0
    denom = 0
    for i in range(res.shape[0]):
        gset = {int(x) for x in gt[i, :k].tolist() if int(x) >= 0}
        if not gset:
            continue
        rset = {int(x) for x in res[i, :k].tolist() if int(x) >= 0}
        hits += len(rset & gset)
        denom += len(gset)
    return hits / float(max(1, denom))


def calibrate_ef_grid(eval_rec_fn, target: float = 0.95) -> Tuple[int, float, bool]:
    """Return (ef, recall_cal, miss) scanning the discrete ef grid in ascending order."""
    best_ef = R_EF_GRID[0]
    best_rec = -1.0
    for ef in R_EF_GRID:
        rec = float(eval_rec_fn(ef))
        if rec > best_rec:
            best_rec = rec
            best_ef = ef
        if rec >= target:
            return int(ef), float(rec), False
    return int(best_ef), float(best_rec), True


def iso_fine_step(ef_lo: int) -> int:
    """Fine step between two coarse grid points (native mirror: espalier_iso_fine_step)."""
    return 8 if ef_lo <= 0 else max(8, 8 * ((int(ef_lo) + 255) // 256))


def calibrate_ef_iso(eval_rec_fn, target: float = 0.95) -> Tuple[int, float, bool, List[Tuple[int, float]]]:
    """Equal-recall rule, identical to the native calibrate_shadow_ef_iso: first coarse grid point
    reaching `target`; if it is not the first point, rescan upward from the previous point in iso_fine_step steps
    and take the first ef reaching `target`. Returns (ef, recall_cal, miss, evaluated (ef, recall) pairs)."""
    seen: List[Tuple[int, float]] = []
    best_ef, best_rec, hit, hit_rec = R_EF_GRID[0], -1.0, -1, 0.0
    for i, ef in enumerate(R_EF_GRID):
        rec = float(eval_rec_fn(ef))
        seen.append((int(ef), rec))
        if rec > best_rec:
            best_rec, best_ef = rec, ef
        if rec >= target:
            hit, hit_rec = i, rec
            break
    if hit < 0:
        return int(best_ef), float(best_rec), True, seen
    if hit == 0:
        return int(R_EF_GRID[0]), float(hit_rec), False, seen
    lo, hi = R_EF_GRID[hit - 1], R_EF_GRID[hit]
    step = iso_fine_step(lo)
    for ef in range(lo + step, hi, step):
        rec = float(eval_rec_fn(ef))
        seen.append((int(ef), rec))
        if rec >= target:
            return int(ef), rec, False, seen
    return int(hi), float(hit_rec), False, seen


# ----------------------------------------------------------------------------
# Scope Loading & Common Union Denominator
# ----------------------------------------------------------------------------
def load_scope_R(data_root: str, scope_arg: str, dim: int = 384) -> dict:
    if scope_arg.startswith("w1:"):
        return DL.load_w1_or_w1a_scope(data_root, "w1", scope_arg.split(":", 1)[1], dim=dim)
    if scope_arg.startswith("w1a_dag:") or scope_arg.startswith("w1a:"):
        repo = scope_arg.split(":", 1)[1]
        return DL.load_w1a_full_dag_scope(data_root, repo, dim=dim, n_sample=14)
    if scope_arg == "w2":
        return DL.load_w2_full_scope(data_root, dim=dim)
    if scope_arg == "w3":
        return DL.load_w3_longeval_scope(data_root, dim=dim)
    raise ValueError(f"Unknown scope: {scope_arg}")


def gt_cache_dir_R(data_root: str) -> str:
    """Directory of the fingerprinted ground-truth cache."""
    return os.path.join(data_root, "..", "gt_cache_R")


# ----------------------------------------------------------------------------
# Unified Persistent Graph Realization & Q_cal Calibration Cache
# - Key includes threads + full-input data_fp + ordered gids digest + M + efC + seed + core_so_sha
# - Per-key flock + immutable digest-addressed .bgraph path (zero overwrite race on concurrent cold miss!)
# - Calibration key includes search_impl + core_so_sha + ef_grid + actual vis_sha256 + slot + sq8_id
# ----------------------------------------------------------------------------
EF_GRID_SHA = hashlib.sha256(",".join(str(x) for x in R_EF_GRID).encode()).hexdigest()[:16]


def _graph_cache_key(scope_name: str, dim: int, data_fp: str, g_digest: str,
                     M: int = 16, efC: int = 128, threads: int = 32, seed: int = 100) -> Tuple[str, str]:
    core_sha = file_sha256(B2.CORE_PATH)[:24]
    raw = f"{scope_name}|d={dim}|dfp={data_fp}|g={g_digest}|M={M}|efC={efC}|th={threads}|seed={seed}|so={core_sha}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24], core_sha


def _try_load_cached_graph(L, sdir: str, key: str, data_fp: str, core_sha: str, gd: str,
                           M: int, efC: int, threads: int, seed: int = 100):
    meta = _verify_cached_graph_meta_and_file(
        sdir, key, data_fp, core_sha, gd, M=M, efC=efC, threads=threads, seed=seed,
    )
    if meta is None:
        return None
    try:
        gpath = meta["graph_path"]
        gp = L.espalier_graph_load(gpath.encode())
        if gp:
            n = int(L.l3_graph_n(gp))
            g_gid = np.empty(n, dtype=np.int32)
            g_del = np.empty(n, dtype=np.uint8)
            L.l3_graph_info(gp, g_gid.ctypes.data_as(c_i32), g_del.ctypes.data_as(c_u8))
            parts = B2.graph_afull_parts_cpp(gp)
            if parts == meta.get("afull_parts"):
                return gp, g_gid, meta
            L.l3_graph_free(gp)
    except Exception:
        pass
    return None


def get_or_build_cached_graph(
    graph_cache_dir: Optional[str], scope_name: str, dim: int, data_fp: str,
    X: np.ndarray, gids: np.ndarray, M: int = 16, efC: int = 128, threads: int = 32,
) -> Tuple[int, np.ndarray, dict, bool]:
    """Build or load ONE canonical persisted Graph* per (ordered segment membership, build config, threads).
    Uses per-key flock and immutable digest-addressed .bgraph files so concurrent cold misses publish
    exactly once and readers never observe a mutated path."""
    L = B2.lib()
    gids_c = np.ascontiguousarray(gids, dtype=np.int32)
    gd = gids_digest(gids_c)
    key, core_sha = _graph_cache_key(scope_name, dim, data_fp, gd, M=M, efC=efC, threads=threads, seed=100)

    if not graph_cache_dir:
        ix, gp, g_gid, parts, bs, dc = build_graph_cpp(X, gids_c, M=M, efC=efC, threads=threads)
        L.l3_hnsw_free(ix)
        meta = {
            "key": key, "scope": scope_name, "dim": int(dim),
            "data_fingerprint": data_fp, "core_so_sha256": core_sha,
            "build_cfg": {"M": int(M), "efC": int(efC), "threads": int(threads), "seed": 100},
            "n_nodes": int(len(gids_c)), "gids_sha256": gd,
            "graph_digest": f"mem:{key}", "afull_parts": parts,
            "build_s": round(bs, 4), "build_dist_comps": int(dc), "graph_path": "",
        }
        return gp, g_gid, meta, False

    sdir = os.path.join(graph_cache_dir, f"{safe_fname(scope_name)}_d{dim}")
    os.makedirs(sdir, exist_ok=True)
    # Fast path (lock-free check against immutable digest-addressed file)
    loaded = _try_load_cached_graph(L, sdir, key, data_fp, core_sha, gd, M, efC, threads, seed=100)
    if loaded is not None:
        return loaded[0], loaded[1], loaded[2], True

    lock_path = os.path.join(sdir, f"g_{key}.lock")
    with open(lock_path, "a+") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            # Re-check inside exclusive lock so concurrent cold miss hits the winner's immutable artifact!
            loaded = _try_load_cached_graph(L, sdir, key, data_fp, core_sha, gd, M, efC, threads, seed=100)
            if loaded is not None:
                return loaded[0], loaded[1], loaded[2], True

            ix, gp, g_gid, parts, bs, dc = build_graph_cpp(X, gids_c, M=M, efC=efC, threads=threads)
            L.l3_hnsw_free(ix)
            tmp_gp = os.path.join(sdir, f"g_{key}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}.bgraph")
            rc = L.espalier_graph_save(gp, tmp_gp.encode())
            assert rc == 0, f"espalier_graph_save failed: rc={rc}"
            graph_sha = file_sha256(tmp_gp)
            gpath_imm = os.path.join(sdir, f"g_{key}_{graph_sha[:24]}.bgraph")
            if os.path.exists(gpath_imm):
                os.unlink(tmp_gp)
            else:
                os.replace(tmp_gp, gpath_imm)
            mpath_out = os.path.join(sdir, f"g_{key}.meta.json")
            meta = {
                "key": key,
                "scope": scope_name,
                "dim": int(dim),
                "data_fingerprint": data_fp,
                "core_so_sha256": core_sha,
                "build_cfg": {"M": int(M), "efC": int(efC), "threads": int(threads), "seed": 100},
                "n_nodes": int(len(gids_c)),
                "gids_sha256": gd,
                "graph_digest": graph_sha,
                "afull_parts": parts,
                "build_s": round(bs, 4),
                "build_dist_comps": int(dc),
                "graph_path": gpath_imm,
            }
            atomic_save_json(mpath_out, meta)
            return gp, g_gid, meta, False
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)


def _cal_cache_path(graph_cache_dir: Optional[str], scope_name: str, dim: int,
                    graph_digest: str, vis_digest: str, v: str, split_fp: str,
                    gt_fp: str, target: float, elem_bytes: int = 4,
                    search_impl: str = "espalier_vis_fp32", slot: int = 0,
                    sq8_id: str = "", ef_grid_sha: str = EF_GRID_SHA) -> Optional[str]:
    if not graph_cache_dir or not graph_digest or graph_digest.startswith("mem:"):
        return None
    core_sha = file_sha256(B2.CORE_PATH)[:24]
    raw = (
        f"{graph_digest}|{vis_digest}|sl={slot}|impl={search_impl}|so={core_sha}|"
        f"grid={ef_grid_sha}|{v}|{split_fp}|{gt_fp}|t={target:.4f}|eb={elem_bytes}|sq8={sq8_id}"
    )
    ck = hashlib.sha256(raw.encode()).hexdigest()[:28]
    cdir = os.path.join(graph_cache_dir, f"{safe_fname(scope_name)}_d{dim}", "cal")
    os.makedirs(cdir, exist_ok=True)
    return os.path.join(cdir, f"cal_{ck}.json")


def load_cached_cal(cpath: Optional[str], expected_meta: Optional[dict] = None) -> Optional[dict]:
    if cpath and os.path.exists(cpath):
        try:
            d = json.load(open(cpath))
            if "ef" in d and "recall_cal" in d and "miss" in d:
                if expected_meta:
                    for k, val in expected_meta.items():
                        if d.get(k) != val:
                            return None
                return d
        except Exception:
            pass
    return None


def save_cached_cal(cpath: Optional[str], ef: int, recall_cal: float, miss: bool,
                    graph_digest: str, vis_digest: str, v: str,
                    search_impl: str = "espalier_vis_fp32", slot: int = 0,
                    sq8_id: str = "", ef_grid_sha: str = EF_GRID_SHA):
    if not cpath:
        return
    atomic_save_json(cpath, {
        "ef": int(ef),
        "recall_cal": float(recall_cal),
        "miss": bool(miss),
        "graph_digest": graph_digest,
        "vis_digest": vis_digest,
        "slot": int(slot),
        "search_impl": search_impl,
        "ef_grid_sha": ef_grid_sha,
        "sq8_id": sq8_id,
        "version": v,
    })


def compute_union_denominator(scope: dict, threads: int = 32, elem_bytes: int = 4,
                              gids_override: Optional[np.ndarray] = None,
                              extra_state_bytes: int = 0,
                              graph_cache_dir: Optional[str] = None) -> dict:
    """Build or load ONE canonical union HNSW (M=16, efC=128) per (scope, dim, membership) and return exact A_full denom."""
    L = B2.lib()
    X = scope["X"]
    if X.dtype != np.float32 or not X.flags["C_CONTIGUOUS"]:
        X = np.ascontiguousarray(X, dtype=np.float32)
    if gids_override is None:
        gids = np.arange(len(X), dtype=np.int32)
        n_u = len(X)
    else:
        gids = np.ascontiguousarray(np.unique(gids_override), dtype=np.int32)
        n_u = len(gids)
    data_fp = scope_data_fingerprint(scope)
    gp, _, meta, hit = get_or_build_cached_graph(
        graph_cache_dir, scope["name"], int(scope["dim"]), data_fp, X, gids,
        M=16, efC=128, threads=threads,
    )
    af = B2.account_afull_cpp(n_u, int(scope["dim"]), elem_bytes, [gp], [0],
                              routing_bytes=0, extra_state_bytes=extra_state_bytes)
    L.l3_graph_free(gp)
    af["build_s"] = meta["build_s"]
    af["build_dist_comps"] = meta["build_dist_comps"]
    af["n_union_vecs"] = int(n_u)
    af["union_graph_digest"] = meta["graph_digest"]
    af["union_graph_path"] = meta["graph_path"]
    af["cache_hit"] = bool(hit)
    return af


def ensure_x_npy(scope: dict, work_dir: str) -> Tuple[str, bool]:
    existing = scope.get("x_npy_path")
    if existing and os.path.exists(existing):
        arr = np.load(existing, mmap_mode="r")
        if arr.dtype == np.float32 and arr.flags["C_CONTIGUOUS"]:
            return existing, False
    os.makedirs(work_dir, exist_ok=True)
    tmp_path = os.path.join(work_dir, f"x_{safe_fname(scope['name'])}_d{scope['dim']}.npy")
    X_c = np.ascontiguousarray(scope["X"], dtype=np.float32)
    np.save(tmp_path, X_c)
    return tmp_path, True


# ----------------------------------------------------------------------------
# Persisted Seeded Q_cal / Q_test Split with Integrity Validation
# ----------------------------------------------------------------------------
def _query_pool_sha256(qv: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(qv, dtype=np.float32).tobytes()).hexdigest()[:24]


def get_or_create_qsplits(splits_dir: str, scope: dict, versions: List[str],
                          seed: int = QSPLIT_SEED) -> Dict[str, dict]:
    """Locked read-validate-merge-publish of persisted Q_cal/Q_test splits."""
    os.makedirs(splits_dir, exist_ok=True)
    scope_tag = safe_fname(scope["name"])
    split_path = os.path.join(splits_dir, f"{scope_tag}_d{scope['dim']}_qsplit.json")
    lock_path = split_path + ".lock"
    with open(lock_path, "a+") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            data = {}
            if os.path.exists(split_path):
                with open(split_path) as f:
                    data = json.load(f)
            changed = False
            for v in versions:
                qv = scope["Q_by_month"][v][:500] if "Q_by_month" in scope else scope["Q"]
                nq = int(qv.shape[0])
                qsha = _query_pool_sha256(qv)
                expected_ncal = nq // 2 if nq < 100 else int(round(0.40 * nq))
                expected_ntest = nq - expected_ncal
                if v in data:
                    ent = data[v]
                    cal_list = ent.get("cal_idx", [])
                    test_list = ent.get("test_idx", [])
                    cal_s, test_s = set(cal_list), set(test_list)
                    valid = (
                        ent.get("seed") == seed
                        and ent.get("nq") == nq
                        and ent.get("query_pool_sha256") == qsha
                        and len(cal_list) == len(cal_s) == expected_ncal
                        and len(test_list) == len(test_s) == expected_ntest
                        and cal_list == sorted(cal_list)
                        and test_list == sorted(test_list)
                        and len(cal_s & test_s) == 0
                        and len(cal_s) + len(test_s) == nq
                        and sorted(cal_s | test_s) == list(range(nq))
                    )
                    if valid:
                        continue
                    raise RuntimeError(
                        f"Saved query split validation failed for {scope_tag}:{v} in {split_path} "
                        f"(saved_sha={ent.get('query_pool_sha256')} vs cur={qsha}, saved_nq={ent.get('nq')} vs {nq}, "
                        f"lens=({len(cal_list)},{len(test_list)}) vs expected=({expected_ncal},{expected_ntest}))"
                    )
                h = hashlib.sha256(f"{seed}:{scope_tag}:{v}".encode()).digest()
                s_int = int.from_bytes(h[:8], "little")
                rng = np.random.default_rng(s_int)
                perm = rng.permutation(nq)
                n_cal = nq // 2 if nq < 100 else int(round(0.40 * nq))
                cal_idx = sorted(int(x) for x in perm[:n_cal].tolist())
                test_idx = sorted(int(x) for x in perm[n_cal:].tolist())
                assert len(set(cal_idx) & set(test_idx)) == 0
                assert len(cal_idx) + len(test_idx) == nq
                data[v] = {
                    "seed": int(seed),
                    "nq": nq,
                    "query_pool_sha256": qsha,
                    "n_cal": len(cal_idx),
                    "n_test": len(test_idx),
                    "cal_idx": cal_idx,
                    "test_idx": test_idx,
                }
                changed = True
            if changed or not os.path.exists(split_path):
                atomic_save_json(split_path, data)
            return data
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)


def get_version_queries_and_gt(scope: dict, v: str, qsplit: dict, gt_full: np.ndarray):
    qv = scope["Q_by_month"][v][:500] if "Q_by_month" in scope else scope["Q"]
    cal_idx = np.asarray(qsplit["cal_idx"], dtype=np.int64)
    test_idx = np.asarray(qsplit["test_idx"], dtype=np.int64)
    Q_cal = np.ascontiguousarray(qv[cal_idx], dtype=np.float32)
    Q_test = np.ascontiguousarray(qv[test_idx], dtype=np.float32)
    gt_cal = np.ascontiguousarray(gt_full[cal_idx], dtype=np.int32)
    gt_test = np.ascontiguousarray(gt_full[test_idx], dtype=np.int32)
    return Q_cal, Q_test, gt_cal, gt_test


def load_or_compute_gts(scope: dict, versions: List[str], gt_cache_root: str) -> Dict[str, np.ndarray]:
    X = scope["X"]
    dim = scope["dim"]
    vers = scope["vers"]
    x_digest = DL.corpus_x_digest(X)
    gt_dir = os.path.join(gt_cache_root, f"{safe_fname(scope['name'])}_d{dim}")
    gts = {}
    for v in versions:
        qv = scope["Q_by_month"][v][:500] if "Q_by_month" in scope else scope["Q"]
        cpath = os.path.join(gt_dir, f"{safe_fname(v)}.npy")
        gts[v] = DL.compute_exact_gt(X, qv, vers[v], k=10, cache_path=cpath, x_digest=x_digest)
    return gts


# ----------------------------------------------------------------------------
# Low-Level Graph Build, Unified Search & Balanced Paired Timing
# ----------------------------------------------------------------------------
def build_graph_cpp(X: np.ndarray, gids: np.ndarray, M: int = 16, efC: int = 128, threads: int = 32):
    L = B2.lib()
    gids_c = np.ascontiguousarray(gids, dtype=np.int32)
    secs = ctypes.c_double()
    ix = L.l3_hnsw_build(
        X.ctypes.data_as(c_f), gids_c.ctypes.data_as(c_i32), len(gids_c), int(X.shape[1]),
        M, efC, threads, max(len(gids_c), 16), ctypes.byref(secs),
    )
    dist_comps = int(L.l3_hnsw_last_dist_comps(ix))
    gp = L.l3_convert(ix)
    n = int(L.l3_graph_n(gp))
    g_gid = np.empty(n, dtype=np.int32)
    g_del = np.empty(n, dtype=np.uint8)
    L.l3_graph_info(gp, g_gid.ctypes.data_as(c_i32), g_del.ctypes.data_as(c_u8))
    parts = B2.graph_afull_parts_cpp(gp)
    return ix, gp, g_gid, parts, float(secs.value), dist_comps


def run_segment_search_once(gp: int, X: np.ndarray, Q: np.ndarray, meta: dict, v_name: str,
                            ef: int, k: int, oi: np.ndarray, od: np.ndarray,
                            nd: np.ndarray, qs: np.ndarray, threads: int = 1):
    L = B2.lib()
    slot = int(meta["slot_map"][v_name]) if meta["mode"] not in ("empty", "unfiltered") else 0
    L.espalier_vis_search_slot(
        ctypes.c_void_p(gp), ctypes.c_void_p(meta["vis_ptr"]),
        X.ctypes.data_as(c_f), slot, Q.ctypes.data_as(c_f),
        int(Q.shape[0]), int(ef), int(k), int(threads),
        oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
        nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d),
    )


def run_uk_search_once(gp_u: int, X: np.ndarray, Q: np.ndarray, ef: int, k: int,
                       oi: np.ndarray, od: np.ndarray, nd: np.ndarray, qs: np.ndarray,
                       threads: int = 1):
    L = B2.lib()
    nq = int(Q.shape[0])
    L.l3_run(0, gp_u, X.ctypes.data_as(c_f), None, Q.ctypes.data_as(c_f),
             nq, ef, k, threads, oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
             nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d), None, None, None, 0)


def run_exact_once(X: np.ndarray, gids_c: np.ndarray, Q: np.ndarray, k: int,
                   oi: np.ndarray, od: np.ndarray, nd: np.ndarray, qs: np.ndarray,
                   threads: int = 1):
    L = B2.lib()
    L.espalier_run_exact_subset(
        X.ctypes.data_as(c_f), int(X.shape[1]), gids_c.ctypes.data_as(c_i32), len(gids_c),
        Q.ctypes.data_as(c_f), int(Q.shape[0]), k, threads,
        oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
        nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d),
    )


def time_loop_ms(fn, nq: int, min_rep_s: float = MIN_REP_S) -> float:
    t0 = time.perf_counter()
    n_loops = 0
    while True:
        fn()
        n_loops += 1
        elapsed = time.perf_counter() - t0
        if elapsed >= min_rep_s:
            return (elapsed / (n_loops * nq)) * 1e3


def paired_time_arm_vs_ref(arm_fn, ref_fn, nq: int, reps: int = REPS,
                           min_rep_s: float = MIN_REP_S) -> Tuple[List[float], List[float], List[float]]:
    """Unified paired timing harness with warmup and balanced alternating starting order:
      rep 0: (ref, arm), rep 1: (arm, ref), rep 2: (ref, arm)."""
    # 1 warmup call each
    ref_fn()
    arm_fn()
    arm_reps, ref_reps, rat_reps = [], [], []
    for rep in range(reps):
        if rep % 2 == 0:
            r_ms = time_loop_ms(ref_fn, nq, min_rep_s=min_rep_s)
            a_ms = time_loop_ms(arm_fn, nq, min_rep_s=min_rep_s)
        else:
            a_ms = time_loop_ms(arm_fn, nq, min_rep_s=min_rep_s)
            r_ms = time_loop_ms(ref_fn, nq, min_rep_s=min_rep_s)
        ref_reps.append(r_ms)
        arm_reps.append(a_ms)
        rat_reps.append(a_ms / max(1e-9, r_ms))
    return arm_reps, ref_reps, rat_reps


def time_qcal_ms(fn, nq: int, reps: int = REPS, min_rep_s: float = min(0.10, MIN_REP_S)) -> float:
    """Repeated median Q_cal latency used identically by D1_best and D2_tuned selection."""
    fn()  # warmup
    rs = [time_loop_ms(fn, nq, min_rep_s=min_rep_s) for _ in range(reps)]
    return float(np.median(rs))


# ----------------------------------------------------------------------------
# Reference U_k (Espalier kernel) & U_h (uncounted hnswlib::searchKnn) Preparation
# One canonical U_k graph per (scope, dim, version) persisted in graph_cache_dir!
# ----------------------------------------------------------------------------
def prepare_uk_and_uh(scope: dict, samp_vers: List[str], qsplits: Dict[str, dict],
                      gts_full: Dict[str, np.ndarray], uk_dir: str = "",
                      threads: int = 32, target: float = 0.95,
                      manifest_key: str = "",
                      graph_cache_dir: Optional[str] = None,
                      need_uh: bool = True) -> dict:
    """Build or load ONE canonical dedicated U_k graph per (scope, dim, version) in graph_cache_dir,
    calibrate ef on Q_cal keyed by graph_digest, and time U_k (and optionally U_h) pinned on Q_test."""
    L = B2.lib()
    cache_root = graph_cache_dir or uk_dir
    os.makedirs(cache_root, exist_ok=True)

    X, vers = scope["X"], scope["vers"]
    if X.dtype != np.float32 or not X.flags["C_CONTIGUOUS"]:
        X = np.ascontiguousarray(X, dtype=np.float32)
    dim = int(X.shape[1])
    data_fp = scope_data_fingerprint(scope)
    all_cores = sorted(os.sched_getaffinity(0))

    uk_res = {}
    uh_res = {}
    uk_paths = {}
    uk_digests = {}
    uk_parts = {}

    for v in samp_vers:
        Q_cal, Q_test, gt_cal, gt_test = get_version_queries_and_gt(scope, v, qsplits[v], gts_full[v])
        nq_c, nq_t = len(Q_cal), len(Q_test)
        gids = np.ascontiguousarray(vers[v], dtype=np.int32)
        split_fp_v = qsplits_fingerprint(qsplits, [v])
        gt_fp_v = gts_fingerprint(gts_full, [v])

        # 1. Load or build canonical persisted U_k Graph* (shared across R1, R1-ext, R2, R3, R5!)
        gp, _, gmeta, cache_hit = get_or_build_cached_graph(
            cache_root, scope["name"], dim, data_fp, X, gids, M=16, efC=128, threads=threads,
        )
        uk_parts[v] = gmeta["afull_parts"]
        uk_paths[v] = gmeta["graph_path"]
        uk_digests[v] = gmeta["graph_digest"]
        bs = float(gmeta["build_s"])
        dc = int(gmeta["build_dist_comps"])

        # For U_h (hnswlib::searchKnn reference), only build hnswlib index if requested (R1)
        ix_uh = None
        if need_uh:
            ix_uh, gp_tmp, _, _, _, _ = build_graph_cpp(X, gids, M=16, efC=128, threads=threads)
            L.l3_graph_free(gp_tmp)

        os.sched_setaffinity(0, {all_cores[0]})
        try:
            # --- U_k calibration keyed to (graph_digest, search_impl, ef_grid, split_fp_v, gt_fp_v, target) ---
            cal_path = _cal_cache_path(
                cache_root, scope["name"], dim, gmeta["graph_digest"],
                "unfiltered", v, split_fp_v, gt_fp_v, target, elem_bytes=4,
                search_impl="l3_run_unfiltered_fp32", slot=0,
            )
            cached_cal = load_cached_cal(cal_path, expected_meta={
                "graph_digest": gmeta["graph_digest"], "vis_digest": "unfiltered",
                "search_impl": "l3_run_unfiltered_fp32", "slot": 0, "ef_grid_sha": EF_GRID_SHA,
            })
            if cached_cal is not None:
                ef_k = int(cached_cal["ef"])
                rec_cal_k = float(cached_cal["recall_cal"])
                miss_k = bool(cached_cal["miss"])
            else:
                oi_c = np.empty((nq_c, 10), dtype=np.int32); od_c = np.empty((nq_c, 10), dtype=np.float32)
                nd_c = np.empty(nq_c, dtype=np.uint64); qs_c = np.empty(nq_c, dtype=np.float64)
                ef_k, rec_cal_k, miss_k = calibrate_ef_grid(
                    lambda ef: (run_uk_search_once(gp, X, Q_cal, ef, 10, oi_c, od_c, nd_c, qs_c, 1),
                                recall_at_k(oi_c, gt_cal, 10))[1],
                    target=target,
                )
                save_cached_cal(
                    cal_path, ef_k, rec_cal_k, miss_k, gmeta["graph_digest"], "unfiltered", v,
                    search_impl="l3_run_unfiltered_fp32", slot=0,
                )

            oi_t = np.empty((nq_t, 10), dtype=np.int32); od_t = np.empty((nq_t, 10), dtype=np.float32)
            nd_t = np.empty(nq_t, dtype=np.uint64); qs_t = np.empty(nq_t, dtype=np.float64)
            run_uk_search_once(gp, X, Q_test, ef_k, 10, oi_t, od_t, nd_t, qs_t, 1)
            rec_test_k = recall_at_k(oi_t, gt_test, 10)
            nd_med_k = float(np.median(nd_t))

            if need_uh and ix_uh is not None:
                oi_hc = np.empty((nq_c, 10), dtype=np.int32); od_hc = np.empty((nq_c, 10), dtype=np.float32)
                qs_hc = np.empty(nq_c, dtype=np.float64)
                ef_h, rec_cal_h, miss_h = calibrate_ef_grid(
                    lambda ef: (L.l3hs_native_search(ix_uh, Q_cal.ctypes.data_as(c_f), nq_c, dim, ef, 10,
                                                     oi_hc.ctypes.data_as(c_i32), od_hc.ctypes.data_as(c_f), qs_hc.ctypes.data_as(c_d)),
                                recall_at_k(oi_hc, gt_cal, 10))[1],
                    target=target,
                )
                oi_ht = np.empty((nq_t, 10), dtype=np.int32); od_ht = np.empty((nq_t, 10), dtype=np.float32)
                qs_ht = np.empty(nq_t, dtype=np.float64)
                L.l3hs_native_search(ix_uh, Q_test.ctypes.data_as(c_f), nq_t, dim, ef_h, 10,
                                     oi_ht.ctypes.data_as(c_i32), od_ht.ctypes.data_as(c_f), qs_ht.ctypes.data_as(c_d))
                rec_test_h = recall_at_k(oi_ht, gt_test, 10)
                reps_h, reps_k, _ = paired_time_arm_vs_ref(
                    lambda: L.l3hs_native_search(ix_uh, Q_test.ctypes.data_as(c_f), nq_t, dim, ef_h, 10,
                                                 oi_ht.ctypes.data_as(c_i32), od_ht.ctypes.data_as(c_f), qs_ht.ctypes.data_as(c_d)),
                    lambda: run_uk_search_once(gp, X, Q_test, ef_k, 10, oi_t, od_t, nd_t, qs_t, 1),
                    nq_t,
                )
                uh_res[v] = {
                    "ef": int(ef_h), "recall_cal": round(rec_cal_h, 5), "recall_test": round(rec_test_h, 5),
                    "miss": bool(miss_h), "ms_med": float(np.median(reps_h)),
                    "ms_reps": [round(x, 6) for x in reps_h],
                }
            else:
                run_uk_search_once(gp, X, Q_test, ef_k, 10, oi_t, od_t, nd_t, qs_t, 1)  # warmup
                reps_k = [time_loop_ms(
                    lambda: run_uk_search_once(gp, X, Q_test, ef_k, 10, oi_t, od_t, nd_t, qs_t, 1),
                    nq_t,
                ) for _ in range(REPS)]

            uk_res[v] = {
                "ef": int(ef_k), "recall_cal": round(rec_cal_k, 5), "recall_test": round(rec_test_k, 5),
                "miss": bool(miss_k), "ms_med": float(np.median(reps_k)),
                "ms_reps": [round(x, 6) for x in reps_k], "ndist_med": nd_med_k,
                "build_s": round(bs, 4), "build_dist_comps": int(dc),
                "graph_parts": gmeta["afull_parts"],
                "graph_digest": gmeta["graph_digest"],
                "cache_hit": bool(cache_hit),
            }
        finally:
            os.sched_setaffinity(0, set(all_cores))
            L.l3_graph_free(gp)
            if ix_uh is not None:
                L.l3_hnsw_free(ix_uh)

    return {
        "manifest_key": manifest_key,
        "samp_vers": list(samp_vers),
        "U_k": uk_res,
        "U_h": uh_res,
        "uk_paths": uk_paths,
        "uk_digests": uk_digests,
        "uk_parts": uk_parts,
    }


def compute_a1s_afull(scope: dict, uk_parts: Dict[str, dict], union_bytes_ref: int,
                      threads: int = 32, elem_bytes: int = 4,
                      graph_cache_dir: Optional[str] = None,
                      uk_digests: Optional[Dict[str, str]] = None) -> dict:
    """Compute EXACT A1s* A_full breakdown by building EVERY missing version graph sequentially.
    Ties per-version cached parts to (data_fp, core_sha, threads, gids_digest, graph_digest) so a changed
    realization cannot survive in cache; reports RSS as unavailable when full layout is not resident."""
    L = B2.lib()
    order, vers, X = scope["order"], scope["vers"], scope["X"]
    n_union, dim = int(X.shape[0]), int(scope["dim"])
    data_fp = scope_data_fingerprint(scope)
    core_sha = file_sha256(B2.CORE_PATH)[:24]
    ver_gd = {v: gids_digest(vers[v]) for v in order}

    cache_path = None
    measured_parts: Dict[str, dict] = {}
    measured_gds: Dict[str, str] = {}
    measured_uk_digests: Dict[str, str] = {}
    if graph_cache_dir:
        sdir = os.path.join(graph_cache_dir, f"{safe_fname(scope['name'])}_d{dim}")
        os.makedirs(sdir, exist_ok=True)
        cache_path = os.path.join(sdir, f"a1s_measured_parts_th{threads}.json")
        if os.path.exists(cache_path):
            try:
                saved = json.load(open(cache_path))
                if (saved.get("data_fingerprint") == data_fp
                        and saved.get("core_so_sha256") == core_sha
                        and int(saved.get("threads", -1)) == int(threads)):
                    s_parts = saved.get("parts", {})
                    s_gds = saved.get("ver_gids_digests", {})
                    s_ukd = saved.get("uk_digests", {})
                    for v, pts in s_parts.items():
                        if v in ver_gd and s_gds.get(v) == ver_gd[v]:
                            if uk_digests and v in uk_digests and s_ukd.get(v) != uk_digests[v]:
                                continue
                            measured_parts[v] = pts
                            measured_gds[v] = s_gds[v]
                            if v in s_ukd:
                                measured_uk_digests[v] = s_ukd[v]
            except Exception:
                pass
    for v, pts in uk_parts.items():
        # Always bind sampled U_k versions to current canonical uk_parts / uk_digests
        measured_parts[v] = pts
        measured_gds[v] = ver_gd[v]
        if uk_digests and v in uk_digests:
            measured_uk_digests[v] = uk_digests[v]

    missing = [v for v in order if v not in measured_parts]
    t0 = time.perf_counter()
    if missing:
        X_c = np.ascontiguousarray(X, dtype=np.float32) if not (X.dtype == np.float32 and X.flags["C_CONTIGUOUS"]) else X
        for idx_m, v in enumerate(missing):
            ix, gp, _, parts, _, _ = build_graph_cpp(X_c, vers[v], M=16, efC=128, threads=threads)
            L.l3_hnsw_free(ix)
            L.l3_graph_free(gp)
            measured_parts[v] = parts
            measured_gds[v] = ver_gd[v]
            if cache_path and ((idx_m + 1) % 64 == 0 or (idx_m + 1) == len(missing)):
                atomic_save_json(cache_path, {
                    "data_fingerprint": data_fp,
                    "core_so_sha256": core_sha,
                    "threads": int(threads),
                    "n_measured": len(measured_parts),
                    "ver_gids_digests": measured_gds,
                    "uk_digests": measured_uk_digests,
                    "parts": measured_parts,
                })
    elif cache_path:
        atomic_save_json(cache_path, {
            "data_fingerprint": data_fp,
            "core_so_sha256": core_sha,
            "threads": int(threads),
            "n_measured": len(measured_parts),
            "ver_gids_digests": measured_gds,
            "uk_digests": measured_uk_digests,
            "parts": measured_parts,
        })
    build_all_s = time.perf_counter() - t0

    vec_b = int(n_union) * int(dim) * int(elem_bytes)
    routing_b = B2.routing_table_bytes(len(order), multi_version=(len(order) > 1))
    tot_nodes = 0
    l0_b = 0
    up_b = 0
    nm_b = 0
    fx_b = 0

    for v in order:
        pts = measured_parts[v]
        tot_nodes += len(vers[v])
        l0_b += int(pts["level0_bytes"])
        up_b += int(pts["upper_bytes"])
        nm_b += int(pts["node_meta_bytes"])
        fx_b += int(pts["fixed_bytes"])

    tot_b = vec_b + l0_b + up_b + nm_b + fx_b + routing_b
    return {
        "n_segs": len(order),
        "total_nodes": int(tot_nodes),
        "upper_is_estimated": False,
        "n_measured_graphs": len(order),
        "n_estimated_graphs": 0,
        "n_newly_built_graphs": len(missing),
        "a1s_measure_s": round(build_all_s, 3),
        "measured_exact_bytes": int(tot_b),
        "estimated_unsampled_upper_variable_bytes": 0,
        "rss_growth_mb": None,
        "rss_note": "unavailable_sequential_accounting_not_simultaneously_resident",
        "afull": {
            "vectors_bytes": vec_b,
            "level0_bytes": int(l0_b),
            "upper_bytes": int(up_b),
            "node_meta_bytes": int(nm_b),
            "fixed_bytes": int(fx_b),
            "visibility_bytes": int(routing_b),
            "routing_bytes": int(routing_b),
            "graph_bytes": int(l0_b + up_b + nm_b + fx_b),
            "total_bytes": int(tot_b),
            "ratio": round(tot_b / max(1, union_bytes_ref), 6),
        },
        "total_bytes": int(tot_b),
        "mem_ratio": round(tot_b / max(1, union_bytes_ref), 6),
    }


# ----------------------------------------------------------------------------
# Routing Helper (Handles Disjoint Partitions & SIEVE Covering Spans)
# ----------------------------------------------------------------------------
def route_versions_to_spans(seg_spans: List[Tuple[int, int]], spine: List[str],
                            branches_of: Dict[str, List[str]], vers: Dict[str, np.ndarray]):
    seg_union_gids: List[np.ndarray] = []
    for l, r in seg_spans:
        sp = spine[l : r + 1]
        all_v = list(sp)
        for sv in sp:
            all_v.extend(branches_of.get(sv, []))
        u_gids = np.unique(np.concatenate([vers[v] for v in all_v])).astype(np.int32)
        seg_union_gids.append(u_gids)

    routed_spine: List[List[str]] = [[] for _ in seg_spans]
    routed_branches: List[Dict[str, List[str]]] = [{} for _ in seg_spans]
    ver_to_seg: Dict[str, int] = {}

    for i, sv in enumerate(spine):
        best_s = -1
        best_key = (1 << 60, 1 << 60, 1 << 60)
        for s_idx, (l, r) in enumerate(seg_spans):
            if l <= i <= r:
                key = (len(seg_union_gids[s_idx]), r - l + 1, s_idx)
                if key < best_key:
                    best_key = key
                    best_s = s_idx
        assert best_s >= 0, f"Version index {i} ({sv}) not covered by any span!"
        routed_spine[best_s].append(sv)
        brs = list(branches_of.get(sv, []))
        routed_branches[best_s][sv] = brs
        ver_to_seg[sv] = best_s
        for bv in brs:
            ver_to_seg[bv] = best_s

    return seg_union_gids, routed_spine, routed_branches, ver_to_seg


# ----------------------------------------------------------------------------
# Child-Process Arm Evaluator (Identical Prefaulted RSS Boundary + Paired U_k)
# ----------------------------------------------------------------------------
def _child_eval_arm_worker(job_pkl: str, res_pkl: str):
    with open(job_pkl, "rb") as f:
        job = pickle.load(f)

    L = B2.lib()
    X = np.load(job["x_npy_path"], mmap_mode="r")
    if X.dtype != np.float32 or not X.flags["C_CONTIGUOUS"]:
        X = np.ascontiguousarray(X, dtype=np.float32)
    n_union, dim = int(X.shape[0]), int(X.shape[1])

    # Prefault X BEFORE reading rss_before_kb (identical boundary across ALL workers!)
    step = max(1, 4096 // (dim * 4))
    _ = float(X[::step, 0].sum())

    vers = job["vers"]
    spine = job["spine"]
    branches_of = job["branches_of"]
    seg_spans = job["seg_spans"]
    samp = job["samp"]
    q_cal_map = job["q_cal_map"]
    q_test_map = job["q_test_map"]
    gt_cal_map = job["gt_cal_map"]
    gt_test_map = job["gt_test_map"]
    uk_paths = job["uk_paths"]
    uk_ef_map = job["uk_ef_map"]
    uk_miss_map = job.get("uk_miss_map") or {}
    union_bytes_ref = int(job["union_bytes_ref"])
    n_union_acct = int(job.get("n_union_vecs") or n_union)
    threads = int(job["threads"])
    target = float(job["target"])
    bf_versions = set(job.get("bf_versions") or [])
    graph_cache_dir = job.get("graph_cache_dir")
    scope_name = job.get("scope_name", "")
    data_fp = job.get("data_fp", "")
    split_fp_map = job.get("split_fp_map") or {}
    gt_fp_map = job.get("gt_fp_map") or {}

    all_vers_order = list(spine) + [bv for sv in spine for bv in branches_of.get(sv, [])]
    n_total_vers = len(all_vers_order)

    # Take clean RSS baseline BEFORE creating span-union build arrays
    malloc_trim_now()
    rss_before_kb, _ = read_rss_kb()

    seg_union_gids, routed_spine, routed_branches, ver_to_seg = route_versions_to_spans(
        seg_spans, spine, branches_of, vers
    )

    built_segs = []
    gp_list = []
    vis_ptr_list = []
    vis_list = []
    seg_info = []
    seg_graph_digests = []
    cache_hits = 0
    total_build_s = 0.0
    total_meta_build_s = 0.0
    total_build_dists = 0

    for s_idx, (l, r) in enumerate(seg_spans):
        u_gids = seg_union_gids[s_idx]
        gp, g_gid, gmeta, hit = get_or_build_cached_graph(
            graph_cache_dir, scope_name, dim, data_fp, X, u_gids, M=16, efC=128, threads=threads,
        )
        if hit:
            cache_hits += 1
        t_m0 = time.perf_counter()
        meta = B2.build_adaptive_meta(routed_spine[s_idx], routed_branches[s_idx], vers, g_gid)
        m_s = time.perf_counter() - t_m0
        vis_digest = meta["vis_sha256"][:24]
        del g_gid
        bs = float(gmeta["build_s"])
        dc = int(gmeta["build_dist_comps"])
        gparts = gmeta["afull_parts"]
        total_build_s += bs
        total_meta_build_s += m_s
        total_build_dists += dc
        built_segs.append((gp, meta, int(len(u_gids)), gmeta["graph_digest"], vis_digest))
        gp_list.append(gp)
        vis_ptr_list.append(int(meta["vis_ptr"]))
        vis_list.append(int(meta["total_meta_bytes"]))
        seg_graph_digests.append(gmeta["graph_digest"])
        seg_info.append({
            "l": int(l), "r": int(r),
            "n_nodes": int(len(u_gids)),
            "n_routed_vers": int(meta["n_versions"]),
            "meta_mode": meta["mode"],
            "graph_digest": gmeta["graph_digest"],
            "vis_digest": vis_digest,
            "cache_hit": bool(hit),
            "graph_parts": gparts,
            "visibility_bytes": int(meta["total_meta_bytes"]),
            "build_s": round(bs, 4),
            "build_dist_comps": int(dc),
        })
        del u_gids

    # Materialize real flat C++ RoutingTable* BEFORE RSS read and drop Python slot_map dicts
    rt_obj = B2.build_routing_table_cpp(all_vers_order, ver_to_seg, [m for _, m, _, _, _ in built_segs])
    ver_to_vid = rt_obj["ver_to_vid"]
    samp_slot_map = {
        v: (int(built_segs[ver_to_seg[v]][1]["slot_map"][v])
            if built_segs[ver_to_seg[v]][1]["mode"] not in ("empty", "unfiltered") else 0)
        for v in samp
    }
    routing_b = int(rt_obj["routing_bytes"])
    for _, meta, _, _, _ in built_segs:
        meta["slot_map"].clear()

    # Release ALL build-only state (including loop locals) before reading resident RSS
    del seg_union_gids, routed_spine, routed_branches
    malloc_trim_now()
    rss_after_kb, hwm_kb = read_rss_kb()
    rss_growth_bytes = max(0, (rss_after_kb - rss_before_kb) * 1024)

    afull = B2.account_afull_cpp(n_union_acct, dim, 4, gp_list, vis_list, routing_bytes=routing_b)
    denom = union_bytes_ref if union_bytes_ref > 0 else afull["total_bytes"]
    afull["ratio"] = round(afull["total_bytes"] / max(1, denom), 6)

    arm_graph_digest = hashlib.sha256(
        json.dumps({"segs": seg_graph_digests, "vis": [s["vis_digest"] for s in seg_info], "rt_b": routing_b},
                   sort_keys=True).encode()
    ).hexdigest()[:24]

    n_g = len(gp_list)
    g_arr = (ctypes.c_void_p * max(1, n_g))(*[ctypes.c_void_p(p) for p in gp_list])
    v_arr = (ctypes.c_void_p * max(1, n_g))(*[ctypes.c_void_p(p) for p in vis_ptr_list])
    rt_ptr = ctypes.c_void_p(rt_obj["rt_ptr"])

    def run_routed(vid_i: int, Q_arr: np.ndarray, ef_v: int, oi, od, nd, qs):
        L.espalier_routing_search_vid(
            g_arr, v_arr, rt_ptr, X.ctypes.data_as(c_f), int(vid_i),
            Q_arr.ctypes.data_as(c_f), int(len(Q_arr)), int(ef_v), 10, 1,
            oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
            nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d),
        )

    all_cores = sorted(os.sched_getaffinity(0))
    per_ver = {}
    os.sched_setaffinity(0, {all_cores[0]})
    try:
        for v in samp:
            s_idx = ver_to_seg[v]
            vid_i = ver_to_vid[v]
            gp, meta, n_u, seg_gd, seg_vd = built_segs[s_idx]
            Q_cal = q_cal_map[v]
            Q_test = q_test_map[v]
            gt_cal = gt_cal_map[v]
            gt_test = gt_test_map[v]
            nq_c, nq_t = len(Q_cal), len(Q_test)
            gids_v = np.ascontiguousarray(vers[v], dtype=np.int32)
            use_sieve_bf = (v in bf_versions)

            gp_u = L.espalier_graph_load(uk_paths[v].encode())
            assert gp_u, f"Failed to load U_k graph {uk_paths[v]}"
            uk_ef = int(uk_ef_map[v])
            oi_u = np.empty((nq_t, 10), dtype=np.int32); od_u = np.empty((nq_t, 10), dtype=np.float32)
            nd_u = np.empty(nq_t, dtype=np.uint64); qs_u = np.empty(nq_t, dtype=np.float64)

            try:
                if use_sieve_bf:
                    oi_c = np.empty((nq_c, 10), dtype=np.int32); od_c = np.empty((nq_c, 10), dtype=np.float32)
                    nd_c = np.empty(nq_c, dtype=np.uint64); qs_c = np.empty(nq_c, dtype=np.float64)
                    run_exact_once(X, gids_v, Q_cal, 10, oi_c, od_c, nd_c, qs_c, 1)
                    rec_cal = recall_at_k(oi_c, gt_cal, 10)
                    is_miss = bool(rec_cal < target)
                    qcal_ms = time_qcal_ms(lambda: run_exact_once(X, gids_v, Q_cal, 10, oi_c, od_c, nd_c, qs_c, 1), nq_c)
                    oi_t = np.empty((nq_t, 10), dtype=np.int32); od_t = np.empty((nq_t, 10), dtype=np.float32)
                    nd_t = np.empty(nq_t, dtype=np.uint64); qs_t = np.empty(nq_t, dtype=np.float64)
                    run_exact_once(X, gids_v, Q_test, 10, oi_t, od_t, nd_t, qs_t, 1)
                    rec_test = recall_at_k(oi_t, gt_test, 10)
                    nd_med = float(np.median(nd_t))
                    arm_reps, uk_reps, rat_reps = paired_time_arm_vs_ref(
                        lambda: run_exact_once(X, gids_v, Q_test, 10, oi_t, od_t, nd_t, qs_t, 1),
                        lambda: run_uk_search_once(gp_u, X, Q_test, uk_ef, 10, oi_u, od_u, nd_u, qs_u, 1),
                        nq_t,
                    )
                    chosen_ef = 0
                else:
                    oi_c = np.empty((nq_c, 10), dtype=np.int32); od_c = np.empty((nq_c, 10), dtype=np.float32)
                    nd_c = np.empty(nq_c, dtype=np.uint64); qs_c = np.empty(nq_c, dtype=np.float64)
                    slot_v = int(samp_slot_map[v])
                    cpath = _cal_cache_path(
                        graph_cache_dir, scope_name, dim, seg_gd, seg_vd, v,
                        split_fp_map.get(v, ""), gt_fp_map.get(v, ""), target, elem_bytes=4,
                        search_impl="espalier_routing_search_vid_fp32", slot=slot_v,
                    )
                    ccal = load_cached_cal(cpath, expected_meta={
                        "graph_digest": seg_gd, "vis_digest": seg_vd, "slot": slot_v,
                        "search_impl": "espalier_routing_search_vid_fp32", "ef_grid_sha": EF_GRID_SHA,
                    })
                    if ccal is not None:
                        chosen_ef = int(ccal["ef"])
                        rec_cal = float(ccal["recall_cal"])
                        is_miss = bool(ccal["miss"])
                    else:
                        chosen_ef, rec_cal, is_miss = calibrate_ef_grid(
                            lambda ef: (run_routed(vid_i, Q_cal, ef, oi_c, od_c, nd_c, qs_c),
                                        recall_at_k(oi_c, gt_cal, 10))[1],
                            target=target,
                        )
                        save_cached_cal(
                            cpath, chosen_ef, rec_cal, is_miss, seg_gd, seg_vd, v,
                            search_impl="espalier_routing_search_vid_fp32", slot=slot_v,
                        )
                    qcal_ms = time_qcal_ms(
                        lambda: run_routed(vid_i, Q_cal, chosen_ef, oi_c, od_c, nd_c, qs_c),
                        nq_c,
                    )
                    oi_t = np.empty((nq_t, 10), dtype=np.int32); od_t = np.empty((nq_t, 10), dtype=np.float32)
                    nd_t = np.empty(nq_t, dtype=np.uint64); qs_t = np.empty(nq_t, dtype=np.float64)
                    run_routed(vid_i, Q_test, chosen_ef, oi_t, od_t, nd_t, qs_t)
                    rec_test = recall_at_k(oi_t, gt_test, 10)
                    nd_med = float(np.median(nd_t))
                    arm_reps, uk_reps, rat_reps = paired_time_arm_vs_ref(
                        lambda: run_routed(vid_i, Q_test, chosen_ef, oi_t, od_t, nd_t, qs_t),
                        lambda: run_uk_search_once(gp_u, X, Q_test, uk_ef, 10, oi_u, od_u, nd_u, qs_u, 1),
                        nq_t,
                    )
            finally:
                L.l3_graph_free(gp_u)

            per_ver[v] = {
                "ef": int(chosen_ef),
                "recall_cal": round(rec_cal, 5),
                "recall_test": round(rec_test, 5),
                "miss": bool(is_miss),
                "uk_miss": bool(uk_miss_map.get(v, False)),
                "qcal_ms": round(qcal_ms, 6),
                "ms_med": float(np.median(arm_reps)),
                "ms_reps": [round(x, 6) for x in arm_reps],
                "uk_ms_med": float(np.median(uk_reps)),
                "uk_ms_reps": [round(x, 6) for x in uk_reps],
                "ratio_med": float(np.median(rat_reps)),
                "ratio_reps": [round(x, 6) for x in rat_reps],
                "ndist_med": nd_med,
                "seg_idx": int(s_idx),
                "seg_graph_digest": seg_gd,
                "seg_share": round(len(gids_v) / max(1, n_u), 5),
                "meta_mode": meta["mode"],
                "sieve_bf_routed": bool(use_sieve_bf),
            }
    finally:
        os.sched_setaffinity(0, set(all_cores))
        B2.free_routing_table(rt_obj)
        for gp, meta, _, _, _ in built_segs:
            L.l3_graph_free(gp)
            B2.free_meta(meta)
        built_segs.clear()

    res = {
        "n_segs": len(seg_spans),
        "seg_spans": [[int(l), int(r)] for l, r in seg_spans],
        "arm_graph_digest": arm_graph_digest,
        "seg_graph_digests": seg_graph_digests,
        "graph_cache_hits": int(cache_hits),
        "afull": afull,
        "total_bytes": int(afull["total_bytes"]),
        "mem_ratio": float(afull["ratio"]),
        "build_s": round(total_build_s, 4),
        "meta_build_s": round(total_meta_build_s, 4),
        "build_dist_comps": int(total_build_dists),
        "rss_baseline_note": "prefaulted_shared_corpus_X_in_baseline",
        "rss_before_mb": round(rss_before_kb / 1024.0, 2),
        "rss_after_mb": round(rss_after_kb / 1024.0, 2),
        "rss_growth_bytes": int(rss_growth_bytes),
        "rss_growth_mb": round(rss_growth_bytes / (1024.0 * 1024.0), 2),
        "rss_hwm_mb": round(hwm_kb / 1024.0, 2),
        "segs": seg_info,
        "per": per_ver,
        "mean_qcal_ms": round(float(np.mean([p["qcal_ms"] for p in per_ver.values()])), 6) if per_ver else 0.0,
    }
    with open(res_pkl, "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)


def eval_arm_in_child(
    x_npy_path: str, scope: dict, seg_spans: List[Tuple[int, int]],
    spine: List[str], branches_of: Dict[str, List[str]], samp_vers: List[str],
    qsplits: Dict[str, dict], gts_full: Dict[str, np.ndarray],
    uk_info: dict, union_bytes_ref: int, threads: int = 32, target: float = 0.95,
    n_union_vecs: Optional[int] = None, bf_versions: Optional[List[str]] = None,
    graph_cache_dir: Optional[str] = None,
) -> dict:
    q_cal_map, q_test_map, gt_cal_map, gt_test_map = {}, {}, {}, {}
    split_fp_map, gt_fp_map = {}, {}
    for v in samp_vers:
        qc, qt, gc_, gt_ = get_version_queries_and_gt(scope, v, qsplits[v], gts_full[v])
        q_cal_map[v] = qc; q_test_map[v] = qt
        gt_cal_map[v] = gc_; gt_test_map[v] = gt_
        split_fp_map[v] = qsplits_fingerprint(qsplits, [v])
        gt_fp_map[v] = gts_fingerprint(gts_full, [v])
    job = {
        "x_npy_path": x_npy_path,
        "vers": scope["vers"],
        "spine": spine,
        "branches_of": branches_of,
        "seg_spans": [(int(l), int(r)) for l, r in seg_spans],
        "samp": list(samp_vers),
        "q_cal_map": q_cal_map, "q_test_map": q_test_map,
        "gt_cal_map": gt_cal_map, "gt_test_map": gt_test_map,
        "split_fp_map": split_fp_map, "gt_fp_map": gt_fp_map,
        "uk_paths": uk_info["uk_paths"],
        "uk_ef_map": {v: uk_info["U_k"][v]["ef"] for v in samp_vers},
        "uk_miss_map": {v: bool(uk_info["U_k"][v].get("miss", False)) for v in samp_vers},
        "union_bytes_ref": int(union_bytes_ref),
        "n_union_vecs": int(n_union_vecs) if n_union_vecs is not None else None,
        "threads": int(threads),
        "target": float(target),
        "bf_versions": list(bf_versions) if bf_versions else [],
        "graph_cache_dir": graph_cache_dir,
        "scope_name": scope["name"],
        "data_fp": scope_data_fingerprint(scope),
    }
    with tempfile.TemporaryDirectory(prefix="espalier_child_") as td:
        job_pkl = os.path.join(td, "job.pkl")
        res_pkl = os.path.join(td, "res.pkl")
        with open(job_pkl, "wb") as f:
            pickle.dump(job, f, protocol=pickle.HIGHEST_PROTOCOL)
        ctx = mp.get_context("spawn")
        p = ctx.Process(target=_child_eval_arm_worker, args=(job_pkl, res_pkl))
        p.start()
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Child arm evaluation failed with exitcode={p.exitcode}")
        with open(res_pkl, "rb") as f:
            return pickle.load(f)


# ----------------------------------------------------------------------------
# Child-Process A6birth Evaluator (Fixed n_union_acct + Native C++ Multi-Epoch!)
# ----------------------------------------------------------------------------
def _child_eval_a6birth_worker(job_pkl: str, res_pkl: str):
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
    samp = job["samp"]
    E = int(job["E"])
    threads = int(job["threads"])
    target = float(job["target"])
    union_bytes_ref = int(job["union_bytes_ref"])
    n_union_acct = int(job.get("n_union_vecs") or n_union)
    n_total_vers = len(spine) + sum(len(branches_of.get(sv, [])) for sv in spine)

    n_sp = len(spine)
    cuts = np.linspace(0, n_sp, min(E, n_sp) + 1, dtype=int)
    spans = [(int(cuts[i]), int(cuts[i + 1]) - 1) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]

    # Identical RSS baseline boundary
    malloc_trim_now()
    rss_before_kb, _ = read_rss_kb()

    seen_global: set[int] = set()
    ver_to_epoch: Dict[str, int] = {}
    for e_idx, (l, r) in enumerate(spans):
        for sv in spine[l : r + 1]:
            ver_to_epoch[sv] = e_idx
            for bv in branches_of.get(sv, []):
                ver_to_epoch[bv] = e_idx

    epoch_objs = []
    gp_list = []
    vis_list = []
    ep_digests = []
    tot_bs = 0.0
    tot_dc = 0
    graph_cache_dir = job.get("graph_cache_dir")
    scope_name = job.get("scope_name", "")
    data_fp = job.get("data_fp", "")
    uk_miss_map = job.get("uk_miss_map") or {}

    for e_idx, (l, r) in enumerate(spans):
        sp_e = spine[l : r + 1]
        vers_e = list(sp_e) + [bv for sv in sp_e for bv in branches_of.get(sv, [])]
        u_e = set(np.unique(np.concatenate([vers[v] for v in vers_e])).tolist())
        born_e = np.array(sorted(u_e - seen_global), dtype=np.int32)
        seen_global |= u_e
        if len(born_e) == 0:
            epoch_objs.append((None, None))
            del born_e, u_e, vers_e
            continue
        gp, g_gid, gmeta, _ = get_or_build_cached_graph(
            graph_cache_dir, scope_name, dim, data_fp, X, born_e, M=16, efC=128, threads=threads,
        )
        sp_after = spine[l:]
        br_after = {sv: branches_of.get(sv, []) for sv in sp_after}
        meta = B2.build_adaptive_meta(sp_after, br_after, vers, g_gid)
        del g_gid, born_e, u_e, vers_e
        gp_list.append(gp)
        vis_list.append(int(meta["total_meta_bytes"]))
        ep_digests.append(gmeta["graph_digest"])
        tot_bs += float(gmeta["build_s"])
        tot_dc += int(gmeta["build_dist_comps"])
        epoch_objs.append((gp, meta))

    # Release ALL build-only state before reading resident RSS
    del seen_global
    malloc_trim_now()
    rss_after_kb, hwm_kb = read_rss_kb()
    rss_growth_bytes = max(0, (rss_after_kb - rss_before_kb) * 1024)

    routing_b = B2.routing_table_bytes(n_total_vers, multi_version=(n_total_vers > 1))
    afull = B2.account_afull_cpp(n_union_acct, dim, 4, gp_list, vis_list, routing_bytes=routing_b)
    afull["ratio"] = round(afull["total_bytes"] / max(1, union_bytes_ref), 6)

    all_cores = sorted(os.sched_getaffinity(0))
    per_ver = {}
    os.sched_setaffinity(0, {all_cores[0]})
    try:
        for v in samp:
            Q_cal = job["q_cal_map"][v]
            Q_test = job["q_test_map"][v]
            gt_cal = job["gt_cal_map"][v]
            gt_test = job["gt_test_map"][v]
            nq_c, nq_t = len(Q_cal), len(Q_test)

            e_max = ver_to_epoch[v]
            active_eps = [(gp, meta) for (gp, meta) in epoch_objs[: e_max + 1] if gp is not None and meta is not None]
            n_p = len(active_eps)
            gp_arr = (ctypes.c_void_p * max(1, n_p))(*[ctypes.c_void_p(gp) for gp, _ in active_eps])
            vp_arr = (ctypes.c_void_p * max(1, n_p))(*[ctypes.c_void_p(m["vis_ptr"]) for _, m in active_eps])
            slots_arr = np.asarray(
                [int(m["slot_map"][v]) if m["mode"] not in ("empty", "unfiltered") else 0 for _, m in active_eps],
                dtype=np.int32,
            )

            # Native C++ multi-epoch batch search (skips proven-empty epochs, C++ top-k merge)
            oi_c = np.empty((nq_c, 10), dtype=np.int32); od_c = np.empty((nq_c, 10), dtype=np.float32)
            nd_c = np.empty(nq_c, dtype=np.uint64); qs_c = np.empty(nq_c, dtype=np.float64)
            def run_a6(Q_arr, ef, oi, od, nd, qs):
                L.espalier_run_multi_seg_batch(
                    gp_arr, vp_arr, slots_arr.ctypes.data_as(c_i32), n_p,
                    X.ctypes.data_as(c_f), dim, Q_arr.ctypes.data_as(c_f), len(Q_arr),
                    int(ef), 10, 1, oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f),
                    nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d),
                )

            chosen_ef, rec_cal, is_miss = calibrate_ef_grid(
                lambda ef: (run_a6(Q_cal, ef, oi_c, od_c, nd_c, qs_c), recall_at_k(oi_c, gt_cal, 10))[1],
                target=target,
            )
            oi_t = np.empty((nq_t, 10), dtype=np.int32); od_t = np.empty((nq_t, 10), dtype=np.float32)
            nd_t = np.empty(nq_t, dtype=np.uint64); qs_t = np.empty(nq_t, dtype=np.float64)
            run_a6(Q_test, chosen_ef, oi_t, od_t, nd_t, qs_t)
            rec_test = recall_at_k(oi_t, gt_test, 10)
            nd_med = float(np.median(nd_t))

            gp_u = L.espalier_graph_load(job["uk_paths"][v].encode())
            uk_ef = int(job["uk_ef_map"][v])
            oi_u = np.empty((nq_t, 10), dtype=np.int32); od_u = np.empty((nq_t, 10), dtype=np.float32)
            nd_u = np.empty(nq_t, dtype=np.uint64); qs_u = np.empty(nq_t, dtype=np.float64)
            try:
                arm_reps, uk_reps, rat_reps = paired_time_arm_vs_ref(
                    lambda: run_a6(Q_test, chosen_ef, oi_t, od_t, nd_t, qs_t),
                    lambda: run_uk_search_once(gp_u, X, Q_test, uk_ef, 10, oi_u, od_u, nd_u, qs_u, 1),
                    nq_t,
                )
            finally:
                L.l3_graph_free(gp_u)

            per_ver[v] = {
                "ef": int(chosen_ef), "recall_cal": round(rec_cal, 5), "recall_test": round(rec_test, 5),
                "miss": bool(is_miss), "uk_miss": bool(uk_miss_map.get(v, False)),
                "ms_med": float(np.median(arm_reps)),
                "ms_reps": [round(x, 6) for x in arm_reps],
                "uk_ms_med": float(np.median(uk_reps)), "uk_ms_reps": [round(x, 6) for x in uk_reps],
                "ratio_med": float(np.median(rat_reps)), "ratio_reps": [round(x, 6) for x in rat_reps],
                "ndist_med": nd_med, "n_epochs_active": n_p,
            }
    finally:
        os.sched_setaffinity(0, set(all_cores))
        for gp, meta in epoch_objs:
            if gp is not None:
                L.l3_graph_free(gp)
            B2.free_meta(meta)

    res = {
        "n_segs": len(spans),
        "epoch_graph_digests": ep_digests,
        "afull": afull,
        "total_bytes": int(afull["total_bytes"]),
        "mem_ratio": float(afull["ratio"]),
        "build_s": round(tot_bs, 4),
        "build_dist_comps": int(tot_dc),
        "rss_baseline_note": "prefaulted_shared_corpus_X_in_baseline",
        "rss_before_mb": round(rss_before_kb / 1024.0, 2),
        "rss_after_mb": round(rss_after_kb / 1024.0, 2),
        "rss_growth_bytes": int(rss_growth_bytes),
        "rss_growth_mb": round(rss_growth_bytes / (1024.0 * 1024.0), 2),
        "rss_hwm_mb": round(hwm_kb / 1024.0, 2),
        "per": per_ver,
    }
    with open(res_pkl, "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)


def eval_a6birth_in_child(
    x_npy_path: str, scope: dict, spine: List[str], branches_of: Dict[str, List[str]],
    samp_vers: List[str], qsplits: Dict[str, dict], gts_full: Dict[str, np.ndarray],
    uk_info: dict, union_bytes_ref: int, E: int = 4, threads: int = 32, target: float = 0.95,
    n_union_vecs: Optional[int] = None, graph_cache_dir: Optional[str] = None,
) -> dict:
    q_cal_map, q_test_map, gt_cal_map, gt_test_map = {}, {}, {}, {}
    for v in samp_vers:
        qc, qt, gc_, gt_ = get_version_queries_and_gt(scope, v, qsplits[v], gts_full[v])
        q_cal_map[v] = qc; q_test_map[v] = qt
        gt_cal_map[v] = gc_; gt_test_map[v] = gt_
    job = {
        "x_npy_path": x_npy_path, "vers": scope["vers"], "spine": spine, "branches_of": branches_of,
        "samp": list(samp_vers), "E": int(E), "threads": int(threads), "target": float(target),
        "union_bytes_ref": int(union_bytes_ref),
        "n_union_vecs": int(n_union_vecs) if n_union_vecs is not None else None,
        "q_cal_map": q_cal_map, "q_test_map": q_test_map, "gt_cal_map": gt_cal_map, "gt_test_map": gt_test_map,
        "uk_paths": uk_info["uk_paths"],
        "uk_ef_map": {v: uk_info["U_k"][v]["ef"] for v in samp_vers},
        "uk_miss_map": {v: bool(uk_info["U_k"][v].get("miss", False)) for v in samp_vers},
        "graph_cache_dir": graph_cache_dir,
        "scope_name": scope["name"],
        "data_fp": scope_data_fingerprint(scope),
    }
    with tempfile.TemporaryDirectory(prefix="espalier_a6_") as td:
        job_pkl = os.path.join(td, "job.pkl")
        res_pkl = os.path.join(td, "res.pkl")
        with open(job_pkl, "wb") as f:
            pickle.dump(job, f, protocol=pickle.HIGHEST_PROTOCOL)
        ctx = mp.get_context("spawn")
        p = ctx.Process(target=_child_eval_a6birth_worker, args=(job_pkl, res_pkl))
        p.start()
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Child A6birth failed with exitcode={p.exitcode}")
        with open(res_pkl, "rb") as f:
            return pickle.load(f)


# ----------------------------------------------------------------------------
# Exact Integer-Byte Budget Enforcement, D1 / D2 Selection, & SIEVE Correlation
# ----------------------------------------------------------------------------
def estimate_afull_bytes(
    seg_spans: List[Tuple[int, int]],
    spine: List[str],
    branches_of: Dict[str, List[str]],
    vers: Dict[str, np.ndarray],
    vec_bytes: int,
    graph_bytes_per_node: float,
    extra_state_bytes: int = 0,
) -> int:
    """Proposal-only estimator for A_full bytes (NEVER used as a final cap check!)."""
    L = B2.lib()
    sizeof_g = int(L.l3_graph_sizeof())
    sizeof_v = int(L.espalier_vis_sizeof())
    seg_union_gids, routed_spine, routed_branches, _ = route_versions_to_spans(
        seg_spans, spine, branches_of, vers
    )
    n_tot_vers = len(spine) + sum(len(branches_of.get(sv, [])) for sv in spine)
    tot_graph = 0
    tot_meta = B2.routing_table_bytes(n_tot_vers, multi_version=(n_tot_vers > 1))
    for s_idx, u_gids in enumerate(seg_union_gids):
        u_n = len(u_gids)
        tot_graph += int(math.ceil(u_n * graph_bytes_per_node)) + sizeof_g
        nv = len(routed_spine[s_idx]) + sum(len(routed_branches[s_idx].get(sv, [])) for sv in routed_spine[s_idx])
        if nv <= 1:
            tot_meta += 0
        elif nv <= 64:
            tot_meta += sizeof_v + nv * ((u_n + 63) // 64) * 8 + nv
        else:
            # Estimate packed twotier16; final admission is strictly checked on measured C++ allocated bytes
            tot_meta += sizeof_v + u_n * 5 + nv * 32
    return int(vec_bytes + tot_graph + tot_meta + extra_state_bytes)


def build_d1_spans(n_sp: int, E: int) -> List[Tuple[int, int]]:
    E_eff = min(E, n_sp)
    cuts = np.linspace(0, n_sp, E_eff + 1, dtype=int)
    return [(int(cuts[i]), int(cuts[i + 1]) - 1) for i in range(E_eff) if cuts[i + 1] > cuts[i]]


def build_d2_spans(grp_union_sets: List[np.ndarray], grp_min_sizes: np.ndarray, s_thresh: float) -> List[Tuple[int, int]]:
    """Branch-inclusive D2 greedy share-threshold segmentation."""
    n = len(grp_union_sets)
    spans: List[Tuple[int, int]] = []
    l = 0
    cur_u = set(grp_union_sets[0].tolist())
    cur_min = int(grp_min_sizes[0])
    for r in range(1, n):
        s_r = set(grp_union_sets[r].tolist())
        cand_u = cur_u | s_r
        cand_min = min(cur_min, int(grp_min_sizes[r]))
        if cand_min / max(1, len(cand_u)) < s_thresh:
            spans.append((l, r - 1))
            l = r
            cur_u = s_r
            cur_min = int(grp_min_sizes[r])
        else:
            cur_u = cand_u
            cur_min = cand_min
    spans.append((l, n - 1))
    return spans


def fit_sieve_cor_exp(scope: dict, samp_vers: List[str], qsplits: Dict[str, dict],
                      max_sample_vecs: int = 10000) -> dict:
    """Fit SIEVE Def. 4.7 query-level correlation exponent cor(w, f, h) over ALL samp_vers & ALL Q_cal queries:
    mean over (v, q in Q_cal[v]) of (mean_L2_dist(q, passing) / mean_L2_dist(q, non_passing))."""
    X = scope["X"]
    vers = scope["vers"]
    n_union = X.shape[0]
    rng = np.random.default_rng(42)
    per_query_ratios: List[float] = []
    for v in samp_vers:
        qv = scope["Q_by_month"][v][:500] if "Q_by_month" in scope else scope["Q"]
        cal_idx = np.asarray(qsplits[v]["cal_idx"], dtype=np.int64)
        Q_c = np.ascontiguousarray(qv[cal_idx], dtype=np.float32)
        live = vers[v]
        if len(live) == 0 or len(live) >= n_union:
            continue
        live_sub = live if len(live) <= max_sample_vecs else rng.choice(live, size=max_sample_vecs, replace=False)
        live_mask = np.zeros(n_union, dtype=bool)
        live_mask[live] = True
        non_live = np.flatnonzero(~live_mask)
        if len(non_live) == 0:
            continue
        non_sub = non_live if len(non_live) <= max_sample_vecs else rng.choice(non_live, size=max_sample_vecs, replace=False)
        Xl = np.ascontiguousarray(X[live_sub], dtype=np.float32)
        Xn = np.ascontiguousarray(X[non_sub], dtype=np.float32)
        x2l = np.sum(Xl * Xl, axis=1)[None, :]
        x2n = np.sum(Xn * Xn, axis=1)[None, :]
        q2 = np.sum(Q_c * Q_c, axis=1, keepdims=True)
        # Per-query mean L2 distance to passing vs non-passing vectors (Def. 4.7)
        dl = np.sqrt(np.maximum(0.0, q2 + x2l - 2.0 * (Q_c @ Xl.T))).mean(axis=1)
        dn = np.sqrt(np.maximum(0.0, q2 + x2n - 2.0 * (Q_c @ Xn.T))).mean(axis=1)
        valid = dn > 1e-9
        per_query_ratios.extend((dl[valid] / dn[valid]).tolist())
    if not per_query_ratios:
        return {"cor_exp": 0.5, "raw_mean": 0.5, "n_queries_used": 0, "n_versions_used": 0}
    raw_mean = float(np.mean(per_query_ratios))
    return {
        "cor_exp": round(float(np.clip(raw_mean, 0.25, 1.5)), 4),
        "raw_mean": round(raw_mean, 5),
        "n_queries_used": len(per_query_ratios),
        "n_versions_used": len(samp_vers),
    }


def solve_within_afull_budget(
    solver_fn,
    budget: float,
    n_union: int,
    vec_bytes: int,
    union_graph_bytes: int,
    graph_bytes_per_node: float,
    union_bytes_ref: int,
    spine: List[str],
    branches_of: Dict[str, List[str]],
    vers: Dict[str, np.ndarray],
    eval_fn,
    extra_state_bytes: int = 0,
    is_byte_budget_solver: bool = False,
) -> dict:
    """Solve with solver_fn and enforce STRICT integer-byte cap: total_bytes <= cap_bytes.
    Measures the FIRST proposed feasible candidate before any backoff; for byte-budget solvers (SIEVE),
    checks BOTH sides of the measured feasibility boundary so simplified price overestimates cannot
    exclude a viable near-cap competitor. Records native solver_total_ms and python_prep_ms separately."""
    cap_bytes = budget_cap_bytes(budget, union_bytes_ref)
    n_tot_vers = len(spine) + sum(len(branches_of.get(sv, [])) for sv in spine)
    routing_b = B2.routing_table_bytes(n_tot_vers, multi_version=(n_tot_vers > 1))
    solver_calls = 0
    solver_total_ms = 0.0
    solver_wall_total_ms = 0.0

    def _call_solver(arg):
        nonlocal solver_calls, solver_total_ms, solver_wall_total_ms
        t0 = time.perf_counter()
        s = solver_fn(arg)
        wall_ms = (time.perf_counter() - t0) * 1e3
        solver_calls += 1
        native_ms = float(s.get("solver_ms", wall_ms))
        solver_total_ms += native_ms
        solver_wall_total_ms += wall_ms
        return s

    if is_byte_budget_solver:
        b_avail = max(union_graph_bytes, cap_bytes - vec_bytes - routing_b - extra_state_bytes)
        tried_sigs: Dict[tuple, Tuple[dict, dict]] = {}

        def _try_byte_budget(b_try: int) -> Tuple[dict, dict]:
            cand_sol = _call_solver(int(b_try))
            sig = (tuple((int(l), int(r)) for l, r in cand_sol["segs"]), tuple(cand_sol.get("bf_versions") or []))
            if sig in tried_sigs:
                return tried_sigs[sig]
            cand_res = eval_fn(cand_sol)
            tried_sigs[sig] = (cand_sol, cand_res)
            return cand_sol, cand_res

        def _is_better_feasible(cand_sol: dict, cand_res: dict, cur_sol: Optional[dict], cur_res: Optional[dict]) -> bool:
            if int(cand_res["total_bytes"]) > cap_bytes:
                return False
            if cur_sol is None or cur_res is None:
                return True
            c_cost = float(cand_sol.get("expected_cost", float("inf")))
            b_cost = float(cur_sol.get("expected_cost", float("inf")))
            if c_cost < b_cost - 1e-12:
                return True
            if abs(c_cost - b_cost) <= 1e-12 and int(cand_res["total_bytes"]) < int(cur_res["total_bytes"]):
                return True
            return False

        best_feas_sol: Optional[dict] = None
        best_feas_res: Optional[dict] = None
        smallest_sol: Optional[dict] = None
        smallest_res: Optional[dict] = None

        def _record_trial(cand_sol: dict, cand_res: dict):
            nonlocal best_feas_sol, best_feas_res, smallest_sol, smallest_res
            if smallest_res is None or int(cand_res["total_bytes"]) < int(smallest_res["total_bytes"]):
                smallest_sol, smallest_res = cand_sol, cand_res
            if _is_better_feasible(cand_sol, cand_res, best_feas_sol, best_feas_res):
                best_feas_sol, best_feas_res = cand_sol, cand_res

        sol0, res0 = _try_byte_budget(b_avail)
        _record_trial(sol0, res0)
        b_feas: Optional[int] = b_avail if int(res0["total_bytes"]) <= cap_bytes else None

        if b_feas is None:
            backoff = 0.96
            while backoff > 0.19:
                b_try = max(union_graph_bytes, int(b_avail * backoff))
                cs, cr = _try_byte_budget(b_try)
                _record_trial(cs, cr)
                if int(cr["total_bytes"]) <= cap_bytes:
                    b_feas = b_try
                    break
                backoff -= 0.04
            if b_feas is None:
                cs, cr = _try_byte_budget(union_graph_bytes)
                _record_trial(cs, cr)
                if int(cr["total_bytes"]) <= cap_bytes:
                    b_feas = union_graph_bytes

        # Major (SIEVE feasibility): realized bytes are not guaranteed monotone in estimated budget;
        # check distinct nearby plans on BOTH sides of the recovered feasible point without stopping at first overage!
        anchor = b_feas if b_feas is not None else b_avail
        probe_budgets: List[int] = []
        for mult in (0.90, 0.94, 0.97, 0.99, 1.01, 1.02, 1.04, 1.06, 1.08, 1.12, 1.16, 1.20):
            probe_budgets.append(max(union_graph_bytes, int(anchor * mult)))
        if b_feas is not None and b_feas != b_avail:
            for frac in (0.25, 0.50, 0.75):
                probe_budgets.append(max(union_graph_bytes, int(b_feas + frac * (b_avail - b_feas))))
            for mult in (1.02, 1.05):
                probe_budgets.append(max(union_graph_bytes, int(b_avail * mult)))
        seen_b: set[int] = set()
        for b_try in probe_budgets:
            if b_try in seen_b:
                continue
            seen_b.add(b_try)
            cs, cr = _try_byte_budget(b_try)
            _record_trial(cs, cr)

        if best_feas_sol is not None and best_feas_res is not None:
            sol, res = best_feas_sol, best_feas_res
        else:
            sol, res = smallest_sol, smallest_res
    else:
        avail_graph_b = max(union_graph_bytes, cap_bytes - vec_bytes - routing_b - extra_state_bytes)
        c_hi = max(n_union, int(avail_graph_b / max(1.0, graph_bytes_per_node)))
        # Measure the FIRST proposed feasible candidate directly BEFORE any estimator backoff
        sol = _call_solver(c_hi)
        res = eval_fn(sol)
        if int(res["total_bytes"]) > cap_bytes:
            # Back off using actual measured byte overage first, then multiplicative steps
            measured_graph_vis = max(1, int(res["total_bytes"]) - vec_bytes - routing_b - extra_state_bytes)
            scale0 = min(0.97, avail_graph_b / float(measured_graph_vis))
            c_cur = max(n_union, int(sol["total_nodes"] * scale0))
            tried_segs = {tuple((int(l), int(r)) for l, r in sol["segs"])}
            for step in range(20):
                if c_cur <= n_union:
                    break
                cand_sol = _call_solver(c_cur)
                sig = tuple((int(l), int(r)) for l, r in cand_sol["segs"])
                if sig not in tried_segs:
                    tried_segs.add(sig)
                    cand_res = eval_fn(cand_sol)
                    sol, res = cand_sol, cand_res
                    if int(res["total_bytes"]) <= cap_bytes:
                        break
                c_cur = max(n_union, int(c_cur * 0.96))
        if int(res["total_bytes"]) > cap_bytes:
            sol_1 = _call_solver(n_union)
            res_1 = eval_fn(sol_1)
            if int(res_1["total_bytes"]) < int(res["total_bytes"]):
                sol, res = sol_1, res_1

    in_b = int(res["total_bytes"]) <= cap_bytes
    sol = dict(sol)
    sol["solver_calls"] = int(solver_calls)
    sol["solver_total_ms"] = round(float(solver_total_ms), 4)
    sol["solver_wall_total_ms"] = round(float(solver_wall_total_ms), 4)
    sol["python_prep_ms"] = round(max(0.0, float(solver_wall_total_ms - solver_total_ms)), 4)
    res["solver"] = sol
    res["cap_bytes"] = int(cap_bytes)
    res["in_budget"] = bool(in_b)
    res["budget_exceeded"] = bool(not in_b)
    res["excess_bytes"] = max(0, int(res["total_bytes"]) - cap_bytes)
    return res


def select_best_in_budget(arm_entries: List[Tuple[str, dict]], cap_bytes: int) -> dict:
    """Selection rule:
    lowest unweighted mean_qcal_ms among ALL in-budget candidates. Arm calibration misses are
    reported explicitly and NEVER used to disqualify or suppress an in-budget candidate."""
    in_b_all = []
    for name, r in arm_entries:
        if r.get("inapplicable"):
            continue
        if int(r["total_bytes"]) <= cap_bytes:
            summ = r.get("summary") or {}
            if "n_miss_cal" in summ:
                arm_n_miss = int(summ.get("n_miss_cal", 0))
            else:
                arm_qual = not bool(r.get("any_cal_miss", False))
                arm_n_miss = int(r.get("n_miss_samp", 0 if arm_qual else 1))
            in_b_all.append((float(r["mean_qcal_ms"]), name, r, arm_n_miss))
    if not in_b_all:
        return {
            "chosen_name": None,
            "status": "no_in_budget_candidate",
            "cap_bytes": int(cap_bytes),
            "selected_arm_n_miss_cal": None,
            "selected_arm_has_cal_miss": None,
            "in_budget_arm_miss_candidates": [],
        }
    in_b_all.sort(key=lambda t: (t[0], t[1]))
    chosen = in_b_all[0]
    return {
        "chosen_name": chosen[1],
        "status": "ok",
        "cap_bytes": int(cap_bytes),
        "selected_arm_n_miss_cal": int(chosen[3]),
        "selected_arm_has_cal_miss": bool(chosen[3] > 0),
        "in_budget_arm_miss_candidates": [
            {"name": t[1], "n_miss_cal": int(t[3]), "mean_qcal_ms": round(float(t[0]), 6)}
            for t in in_b_all if t[3] > 0
        ],
        "arm": chosen[2],
    }


def summarize_per_version(per_ver: Dict[str, dict], uk_per: Optional[Dict[str, dict]] = None) -> dict:
    """Summarize per-version results separating recall-qualified versions from calibration misses.
    Tracks arm_all_qualified (arm's own Q_cal recall) separately from paired all_qualified (arm AND U_k)."""
    if not per_ver:
        return {}
    ms_list = [p["ms_med"] for p in per_ver.values()]
    rat_list = [p["ratio_med"] for p in per_ver.values() if "ratio_med" in p]
    rec_cal = [p["recall_cal"] for p in per_ver.values()]
    rec_test = [p["recall_test"] for p in per_ver.values()]
    misses = [v for v, p in per_ver.items() if p.get("miss", False)]
    uk_misses = [
        v for v, p in per_ver.items()
        if p.get("uk_miss", False) or (uk_per is not None and uk_per.get(v, {}).get("miss", False))
    ]
    qual = {
        v: p for v, p in per_ver.items()
        if (not p.get("miss", False))
        and (not p.get("uk_miss", False))
        and (uk_per is None or not uk_per.get(v, {}).get("miss", False))
    }

    out = {
        "n_versions": len(per_ver),
        "n_qualified": len(qual),
        "n_miss_cal": len(misses),
        "n_uk_miss_cal": len(uk_misses),
        "arm_all_qualified": (len(misses) == 0),
        "all_qualified": (len(misses) == 0 and len(uk_misses) == 0),
        "miss_versions": misses,
        "uk_miss_versions": uk_misses,
        "best_miss_recall_cal": {v: per_ver[v]["recall_cal"] for v in misses} if misses else {},
        "ms_med": round(float(np.median(ms_list)), 6),
        "ms_p95": round(p95_linear(ms_list), 6),
        "ms_max": round(float(max(ms_list)), 6),
        "recall_cal_min": round(float(min(rec_cal)), 5),
        "recall_cal_med": round(float(np.median(rec_cal)), 5),
        "recall_test_min": round(float(min(rec_test)), 5),
        "recall_test_med": round(float(np.median(rec_test)), 5),
    }
    if rat_list:
        out["ratio_med"] = round(float(np.median(rat_list)), 5)
        out["ratio_p95"] = round(p95_linear(rat_list), 5)
        out["ratio_max"] = round(float(max(rat_list)), 5)
    if qual:
        q_ms = [p["ms_med"] for p in qual.values()]
        q_rat = [p["ratio_med"] for p in qual.values() if "ratio_med" in p]
        out["qualified_only"] = {
            "n_versions": len(qual),
            "ms_med": round(float(np.median(q_ms)), 6),
            "ms_p95": round(p95_linear(q_ms)),
            "ms_max": round(float(max(q_ms)), 6),
            "ratio_med": round(float(np.median(q_rat)), 5) if q_rat else None,
            "ratio_p95": round(p95_linear(q_rat), 5) if q_rat else None,
            "ratio_max": round(float(max(q_rat)), 5) if q_rat else None,
        }
        out["qualified_only"]["ms_p95"] = round(p95_linear(q_ms), 6)
    return out


def replacement_state_ub(merged_vers: List[str], n_global: int) -> int:
    """Upper bound on the replacement Python state alive during a coalesce overlap :
    new ver_to_seg and routing ver_to_vid tables over n_global versions (the PROSPECTIVE population when called from
    admission), the merged segment's slot_map / branches dict / vers, spine, sizes and branch lists, and fresh int
    values (segment indices, routing ids, slots, sizes). Tables are charged at twice a table built with int keys
    (general, larger entries than unicode-key tables) to cover resize slack; version strings are shared with the live
    state and are not recharged."""
    n_global = max(0, int(n_global))
    n_m = len(merged_vers)
    g = sys.getsizeof(dict.fromkeys(range(n_global + 1), 0))
    sm = sys.getsizeof(dict.fromkeys(range(n_m + 1), 0))
    lst = sys.getsizeof(list(range(n_m + 1)))
    i_sz = sys.getsizeof(10 ** 6)
    b = 2 * 2 * g                       # ver_to_seg + ver_to_vid, x2 slack
    b += 2 * 2 * sm                     # merged slot_map + branches dict
    b += 2 * 3 * lst                    # vers, spine, sizes lists
    b += n_m * (sys.getsizeof([]) + 8)  # per-version branch lists (+ one slot)
    b += 2 * n_global * i_sz            # fresh segment-index / routing-id ints
    b += 3 * n_m * i_sz                 # fresh slot / size ints
    return int(b)


def _py_container_bytes(obj, _seen: Optional[set] = None) -> int:
    """Actual Python memory size (sys.getsizeof) of retained manager metadata containers and their keys/values."""
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return 0
    _seen.add(oid)
    if isinstance(obj, np.ndarray):
        return int(sys.getsizeof(obj))
    if isinstance(obj, dict):
        b = int(sys.getsizeof(obj))
        for k, v in obj.items():
            b += _py_container_bytes(k, _seen) + _py_container_bytes(v, _seen)
        return b
    if isinstance(obj, (list, tuple, set)):
        b = int(sys.getsizeof(obj))
        for x in obj:
            b += _py_container_bytes(x, _seen)
        return b
    return int(sys.getsizeof(obj))


# ----------------------------------------------------------------------------
# Proven HNSW Graph-Byte Bounds for SafeAlg(M=16, seed=100)
# ----------------------------------------------------------------------------
def deterministic_hnsw_level_bounds(gids: np.ndarray, M: int = 16, seed: int = 100) -> Tuple[int, int, int]:
    """Return mathematically proven (L_lb, L_ub, E_ub) for SafeAlg(M, seed) on unique `gids`:
      - L_lb <= sum_i levels[i] <= L_ub  (exact up to a 1e-12 libm ULP safety band)
      - 0 <= total_upper_edges <= E_ub   (every level >= 1 list has <= min(M, k_l - 1) neighbors)."""
    if len(gids) == 0:
        return 0, 0, 0
    with np.errstate(over="ignore"):
        z = gids.astype(np.uint64) + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    u = ((z >> np.uint64(11)) + np.uint64(1)).astype(np.float64) / float((1 << 53) + 1)
    mult = 1.0 / math.log(float(M))
    val = -np.log(u) * mult
    lvl_lb = np.floor(np.maximum(0.0, val - 1e-12)).astype(np.int64)
    lvl_ub = np.floor(val + 1e-12).astype(np.int64)
    L_lb = int(lvl_lb.sum())
    L_ub = int(lvl_ub.sum())
    max_l = int(lvl_ub.max())
    E_ub = 0
    if max_l > 0:
        counts = np.bincount(lvl_ub, minlength=max_l + 1)
        k_ge = np.cumsum(counts[::-1])[::-1]
        for l in range(1, max_l + 1):
            kl = int(k_ge[l])
            if kl > 1:
                E_ub += kl * min(M, kl - 1)
    return L_lb, L_ub, E_ub


# ----------------------------------------------------------------------------
# Real C++ Live Online Segment Manager (Graph*-Only — ZERO Retained hnswlib!)
# Enforces & Measures Exact Active-Union Reference, Retained-Vector Numerator,
# Proven Bounds, Exact-Denominator Peaks, & Decision-Equivalent Budget Shortcut
# ----------------------------------------------------------------------------
class LiveOnlineManager:
    """Online segment manager holding native C++ Graph*, packed C++ SegmentVis*, and materialized RoutingTable*.
    - Numerator charges the RETAINED vector population (every gid resident in any live Graph*,
      so deleted-branch-only vectors remain charged until reclaimed by segment free/coalesce!)
      plus ACTUAL serving state (BranchRegistry, materialized RoutingTable*, union arrays, Python dicts/lists).
    - Denominator uses ONE consistent ACTIVE-UNION HNSW reference across event gate, admissions,
      reported peaks, and checkpoints.
    - Uses mathematically proven (graph_lb, graph_ub) / (denom_lb, denom_ub) bounds for SafeAlg(M=16, seed=100)
      for admissions, exact-denominator peak tracking, and the decision-equivalent budget-resolution shortcut.
    - Tracks actual publication counts, separates measurement-only wall time, and counts budget-decision
      union builds consistently across seconds, nodes, and distance computations."""

    def __init__(self, X: np.ndarray, dim: int, beta: float, s_cut: float,
                 alpha: float = 0.85, coalesce_policy: str = "min_penalty",
                 threads: int = 32, seed: int = 42, elem_bytes: int = 4,
                 graph_bytes_per_node_est: float = 152.0,
                 use_budget_shortcut: bool = True, online_policy: str = "original"):
        self.delta_enabled = online_policy == "delta"
        self.reclaim_enabled = self.delta_enabled or online_policy == "reclaim"
        if self.reclaim_enabled:
            if not B2.RECLAIM_DIR:
                raise RuntimeError("Run build_reclaim.sh and set ESPALIER_RECLAIM_DIR for this policy")
            online_policy = "premerge"
        self.prune_count = self.pruned_nodes = self.max_release_bytes = 0
        self.prune_wall_s = 0.
        if online_policy not in ("original", "adaptive", "repair", "conservative", "rebalance", "premerge", "latency"):
            raise ValueError(f"Unknown online policy {online_policy}")
        self.online_policy = online_policy
        self.n_repairs = 0
        self.repair_nodes = 0
        self.n_reclaims = 0
        self.premerge_observer = None
        self.split_observer = None
        self.n_spine_appends = 0
        self.repair_wall_s = 0.0
        self.X = np.ascontiguousarray(X, dtype=np.float32) if not (X.dtype == np.float32 and X.flags["C_CONTIGUOUS"]) else X
        self.dim = int(dim)
        self.elem_bytes = int(elem_bytes)
        self.beta = float(beta)
        self.s_cut = float(s_cut)
        self.alpha = float(alpha)
        self.coalesce_policy = coalesce_policy
        self.threads = int(threads)
        self.rng = np.random.default_rng(seed)
        self.gpn_est = float(graph_bytes_per_node_est)
        self.use_budget_shortcut = bool(use_budget_shortcut)

        self.L = B2.lib()
        self.branch_reg = self.L.espalier_branch_reg_create()
        self.routing_tbl: Optional[dict] = None
        self.routing_dirty = True
        self.next_branch_id = 1
        self.branch_ids: Dict[str, int] = {}

        # Active version arrays (for visibility rebuilds & queries); retained union is derived from resident segs
        self.vers_data: Dict[str, np.ndarray] = {}
        self.segs: List[dict] = []
        self.ver_to_seg: Dict[str, int] = {}
        self._retained_union_cache: Optional[np.ndarray] = None
        self._active_union_cache: Optional[np.ndarray] = None
        self._graph_bounds_cache: Dict[Tuple[int, str], Tuple[int, int]] = {}
        # ONE canonical exact union-HNSW denominator per active union: the 32-thread union build
        # is not byte-deterministic (upper-layer edge counts depend on insertion order), so the first realization of
        # a union is used for every decision, peak sample and checkpoint. Entry: (total_b, graph_b, build_s, dist_comps).
        # A decision that first uses an entry built by the observer or a checkpoint is charged that build's work.
        self._denom_canon: Dict[Tuple[int, str], Tuple[int, int, float, int]] = {}
        self._denom_decision_charged: set = set()
        # Peak observer mode: "full" (exact peaks + breach verdicts), "bytes" (A_full numerator peak only, no
        # denominator builds or candidate retention), "off" (no observation; used for timed / RSS replays).
        self.observe_mode = "full"

        # Deferred exact-denominator peak trackers
        self._steady_peak_exact_ratio = 0.0
        self._steady_peak_best_lb = 0.0
        self._steady_peak_cands: List[Tuple[float, float, int, Tuple[int, str], np.ndarray]] = []
        self._op_peak_exact_ratio = 0.0
        self._op_peak_best_lb = 0.0
        self._op_peak_cands: List[Tuple[float, float, int, Tuple[int, str], np.ndarray]] = []
        self.op_peak_afull_bytes = 0

        self.n_cuts = 0
        self.n_promotions = 0
        self.n_coalesces = 0
        self.n_branch_deletes = 0
        self.n_vis_publications = 0
        self.n_routing_publications = 0
        self.cap_ever_exceeded_steady = False
        self.cap_ever_exceeded_during_op = False
        self.exact_bound_resolutions = 0
        self.confirmed_steady_breaches = 0
        self.confirmed_op_breaches = 0

        # Consistent work counters: segment work + budget-decision work (excluding measurement-only!)
        self.seg_nodes_inserted = 0
        self.seg_dist_comps = 0
        self.seg_graph_s = 0.0
        self.decision_denom_builds = 0
        self.decision_denom_nodes = 0
        self.decision_denom_dist_comps = 0
        self.decision_denom_s = 0.0
        self.cum_nodes_inserted = 0
        self.cum_dist_comps = 0
        self.cum_maint_s = 0.0
        self.cum_vis_s = 0.0
        self.cum_routing_s = 0.0
        self.cum_measure_only_s = 0.0
        self.measure_only_denom_builds = 0  # observer/checkpoint-initiated builds (a decision may later be charged)
        self.n_admission_vis_builds = 0
        self.cum_admission_vis_s = 0.0
        self.coalesce_pair_history: List[Tuple[str, int, int]] = []

    def close(self):
        for sg in self.segs:
            self._free_seg(sg)
        self.segs.clear()
        self._retained_union_cache = None
        self._active_union_cache = None
        self._steady_peak_cands.clear()
        self._op_peak_cands.clear()
        if self.routing_tbl:
            B2.free_routing_table(self.routing_tbl)
            self.routing_tbl = None
        if self.branch_reg:
            self.L.espalier_branch_reg_free(self.branch_reg)
            self.branch_reg = None

    def _free_seg(self, sg: dict):
        if sg.get("gp"):
            self.L.l3_graph_free(sg["gp"])
            sg["gp"] = None
        if sg.get("meta"):
            B2.free_meta(sg["meta"])
            sg["meta"] = None

    def _invalidate_union_caches(self):
        self._retained_union_cache = None
        self._active_union_cache = None

    def _invalidate_retained_cache(self):
        # Graph-only repacking can change retention, never the active set.
        if self.delta_enabled:
            self._retained_union_cache = None
        else:
            self._invalidate_union_caches()

    def _activated(self, arr):
        if self.delta_enabled and self._active_union_cache is not None:
            self._active_union_cache = np.union1d(self._active_union_cache, arr)
            self._retained_union_cache = None
        else:
            self._invalidate_union_caches()

    def retained_union_array(self, extra_unions: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """Exact sorted int32 array of ALL vectors currently retained in resident graphs."""
        if extra_unions:
            parts = [sg["union"] for sg in self.segs if len(sg["union"]) > 0]
            parts.extend(u for u in extra_unions if len(u) > 0)
            if not parts:
                return np.empty(0, dtype=np.int32)
            return np.unique(np.concatenate(parts)).astype(np.int32)
        if self._retained_union_cache is None:
            parts = [sg["union"] for sg in self.segs if len(sg["union"]) > 0]
            if not parts:
                self._retained_union_cache = np.empty(0, dtype=np.int32)
            elif len(parts) == 1:
                self._retained_union_cache = parts[0]
            else:
                self._retained_union_cache = np.unique(np.concatenate(parts)).astype(np.int32)
        return self._retained_union_cache

    @property
    def retained_union_size(self) -> int:
        return int(len(self.retained_union_array()))

    def active_union_array(self, extra_unions: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """Exact sorted int32 array of vectors belonging to currently active (served, non-deleted) versions."""
        if extra_unions and self.delta_enabled:
            return np.unique(np.concatenate([self.active_union_array(), *extra_unions])).astype(np.int32, copy=False)
        if extra_unions:
            parts = [self.vers_data[v] for v in self.ver_to_seg.keys() if v in self.vers_data and len(self.vers_data[v]) > 0]
            parts.extend(u for u in extra_unions if len(u) > 0)
            if not parts:
                return np.empty(0, dtype=np.int32)
            return np.unique(np.concatenate(parts)).astype(np.int32)
        if self._active_union_cache is None:
            parts = [self.vers_data[v] for v in self.ver_to_seg.keys() if v in self.vers_data and len(self.vers_data[v]) > 0]
            if not parts:
                self._active_union_cache = np.empty(0, dtype=np.int32)
            elif len(parts) == 1:
                self._active_union_cache = parts[0]
            else:
                self._active_union_cache = np.unique(np.concatenate(parts)).astype(np.int32)
        return self._active_union_cache

    @property
    def active_union_size(self) -> int:
        return int(len(self.active_union_array()))

    def _graph_bytes_bounds(self, u_arr: np.ndarray) -> Tuple[int, int]:
        """Proven mathematical (lower_bound, upper_bound) on Graph::bytes() for SafeAlg(M=16, seed=100) on `u_arr`."""
        n = int(len(u_arr))
        sizeof_g = int(self.L.l3_graph_sizeof())
        if n == 0:
            return sizeof_g + 8, sizeof_g + 8
        key = (n, gids_digest(u_arr))
        cached = self._graph_bounds_cache.get(key)
        if cached is not None:
            return cached
        L_lb, L_ub, E_ub = deterministic_hnsw_level_bounds(u_arr, M=16, seed=100)
        base = n * (132 + 9) + (n + 1) * 4 + sizeof_g
        g_lb = int(base + (L_lb + 1) * 4)
        g_ub = int(base + (L_ub + 1) * 4 + E_ub * 4)
        self._graph_bounds_cache[key] = (g_lb, g_ub)
        return g_lb, g_ub

    def _graph_bytes_ub(self, u_arr: np.ndarray) -> int:
        return self._graph_bytes_bounds(u_arr)[1]

    def _union_denom_bounds(self, u_arr: np.ndarray) -> Tuple[int, int]:
        """Proven mathematical (denom_lb, denom_ub) on exact union HNSW A_full bytes over `u_arr`."""
        n = int(len(u_arr))
        if n == 0:
            return 0, 0
        g_lb, g_ub = self._graph_bytes_bounds(u_arr)
        vec_b = n * self.dim * self.elem_bytes
        return int(vec_b + g_lb), int(vec_b + g_ub)

    def _conservative_union_denom_bytes(self, n_u: Optional[int] = None) -> int:
        """Provably conservative mathematical LOWER BOUND on exact union HNSW A_full bytes over the active union."""
        if n_u is None:
            act_u = self.active_union_array()
            if len(act_u) == 0:
                return 0
            return self._union_denom_bounds(act_u)[0]
        nu = int(n_u)
        if nu == 0:
            return 0
        return int(nu * (self.dim * self.elem_bytes + 132 + 9 + 4) + 8 + int(self.L.l3_graph_sizeof()))

    def register_exact_denom(self, u_arr: np.ndarray, exact_bytes: int, graph_bytes: int = 0,
                             build_s: float = 0.0, dist_comps: int = 0):
        """Register an externally built exact active-union denominator unless the union already has a canonical one."""
        n_u = int(len(u_arr))
        if n_u == 0:
            return
        key = (n_u, gids_digest(u_arr))
        if key not in self._denom_canon:
            self._denom_canon[key] = (int(exact_bytes), int(graph_bytes), float(build_s), int(dist_comps))

    def canonical_union_denom(self, u_arr: np.ndarray) -> Tuple[int, int]:
        """(total_b, graph_b) of the canonical exact union HNSW over `u_arr`, building it (measurement) if absent.
        Checkpoints use this so that they report the same denominator realization as decisions and peaks."""
        n_u = int(len(u_arr))
        if n_u == 0:
            return 0, 0
        self._exact_union_denom_bytes(u_arr, purpose="measurement")
        ent = self._denom_canon[(n_u, gids_digest(u_arr))]
        return int(ent[0]), int(ent[1])

    def _exact_union_denom_bytes(self, u_arr: np.ndarray, purpose: str = "decision") -> int:
        """Exact measured union HNSW A_full bytes over population `u_arr` (cached by len+digest).
        - purpose == 'decision': uses decision cache and counts any build consistently in decision & cumulative counters.
        - purpose == 'measurement': may reuse decision cache, never mutates decision work counters."""
        n_u = int(len(u_arr))
        if n_u == 0:
            return 0
        key = (n_u, gids_digest(u_arr))
        ent = self._denom_canon.get(key)
        if ent is None:
            ix_u, gp_u, _, _, bs, dc = build_graph_cpp(self.X, u_arr, M=16, efC=128, threads=self.threads)
            self.L.l3_hnsw_free(ix_u)
            af_u = B2.account_afull_cpp(n_u, self.dim, self.elem_bytes, [gp_u], [0])
            self.L.l3_graph_free(gp_u)
            exact_b = int(af_u["total_bytes"])
            d_lb, d_ub = self._union_denom_bounds(u_arr)
            assert d_lb <= exact_b <= d_ub, (
                f"Exact union denom {exact_b} violated proven bounds [{d_lb}, {d_ub}] for n={n_u}"
            )
            ent = (exact_b, int(af_u["graph_bytes"]), float(bs), int(dc))
            self._denom_canon[key] = ent
            if purpose != "decision":
                self.measure_only_denom_builds += 1
        if purpose == "decision" and key not in self._denom_decision_charged:
            # Charge the decision once per union, with the work of the build that produced the canonical value.
            self._denom_decision_charged.add(key)
            self.decision_denom_builds += 1
            self.decision_denom_nodes += n_u
            self.decision_denom_dist_comps += int(ent[3])
            self.decision_denom_s += float(ent[2])
            self.cum_nodes_inserted += n_u
            self.cum_dist_comps += int(ent[3])
            self.cum_maint_s += float(ent[2])
        return int(ent[0])

    def _cap_bytes(self, denom_bytes: Optional[int] = None) -> int:
        db = self._conservative_union_denom_bytes() if denom_bytes is None else int(denom_bytes)
        return budget_cap_bytes(1.0 + self.beta, db)

    # Deferred-resolution limits (12-10): the final exact peak is the max over all samples and does not depend
    # on when candidates are resolved, so these limits only trade memory for measurement-only union builds.
    PEAK_CAND_MAX = 512
    PEAK_CAND_MAX_BYTES = 1 << 30

    def _add_peak_candidate(self, is_op: bool, total_b: int, act_u: np.ndarray,
                            denom_lb: int, denom_ub: int, denom_exact: Optional[int],
                            act_key: Optional[Tuple[int, str]] = None):
        """Track non-dominated exact-denominator peak candidates (pruned strictly by proven bounds).
        Samples with the same active union share one denominator, so only the largest numerator per union is kept."""
        if is_op:
            best_exact = self._op_peak_exact_ratio
            best_lb = self._op_peak_best_lb
            cands = self._op_peak_cands
        else:
            best_exact = self._steady_peak_exact_ratio
            best_lb = self._steady_peak_best_lb
            cands = self._steady_peak_cands

        if denom_exact is not None:
            r_ex = total_b / max(1, denom_exact)
            if r_ex > best_exact:
                best_exact = r_ex
            if r_ex > best_lb:
                best_lb = r_ex
                cands[:] = [c for c in cands if c[0] > best_lb]
        else:
            r_ub = total_b / max(1, denom_lb)
            r_lb = total_b / max(1, denom_ub)
            if r_lb > best_lb:
                best_lb = r_lb
                cands[:] = [c for c in cands if c[0] > best_lb]
            if r_ub > max(best_exact, best_lb):
                key = act_key if act_key is not None else (int(len(act_u)), gids_digest(act_u))
                j_same = next((j for j, c in enumerate(cands) if c[3] == key), -1)
                if j_same < 0:
                    cands.append((r_ub, r_lb, int(total_b), key, act_u.copy()))
                elif cands[j_same][2] < int(total_b):
                    cands[j_same] = (r_ub, r_lb, int(total_b), key, cands[j_same][4])
                if (len(cands) > self.PEAK_CAND_MAX
                        or sum(int(c[4].nbytes) for c in cands) > self.PEAK_CAND_MAX_BYTES):
                    # Resolve highest-UB candidate immediately to bound candidate memory & tighten best_exact
                    cands.sort(key=lambda c: c[0], reverse=True)
                    top_ub, _, top_tb, _, top_u = cands.pop(0)
                    if top_ub > best_exact:
                        d_ex = self._exact_union_denom_bytes(top_u, purpose="measurement")
                        r_top = top_tb / max(1, d_ex)
                        if r_top > best_exact:
                            best_exact = r_top
                        if r_top > best_lb:
                            best_lb = r_top
                    cands[:] = [c for c in cands if c[0] > max(best_exact, best_lb)]

        if is_op:
            self._op_peak_exact_ratio = best_exact
            self._op_peak_best_lb = best_lb
        else:
            self._steady_peak_exact_ratio = best_exact
            self._steady_peak_best_lb = best_lb

    def finalize_exact_peaks(self):
        """Resolve exact active-union HNSW denominators for all surviving non-dominated peak candidates.
        Measurement-only: timed into cum_measure_only_s, zero effect on decisions or maintenance counters."""
        t0 = time.perf_counter()
        try:
            for is_op in (False, True):
                cands = self._op_peak_cands if is_op else self._steady_peak_cands
                best_exact = self._op_peak_exact_ratio if is_op else self._steady_peak_exact_ratio
                if cands:
                    cands.sort(key=lambda c: c[0], reverse=True)
                    for r_ub, _, tb, _, u_arr in cands:
                        if r_ub <= best_exact:
                            break
                        d_ex = self._exact_union_denom_bytes(u_arr, purpose="measurement")
                        r_ex = tb / max(1, d_ex)
                        if r_ex > best_exact:
                            best_exact = r_ex
                    cands.clear()
                if is_op:
                    self._op_peak_exact_ratio = max(best_exact, self._steady_peak_exact_ratio)
                    self._op_peak_best_lb = max(self._op_peak_best_lb, self._op_peak_exact_ratio)
                else:
                    self._steady_peak_exact_ratio = best_exact
                    self._steady_peak_best_lb = max(self._steady_peak_best_lb, best_exact)
        finally:
            self.cum_measure_only_s += time.perf_counter() - t0

    @property
    def steady_peak_afull_ratio(self) -> float:
        if self._steady_peak_cands:
            self.finalize_exact_peaks()
        return self._steady_peak_exact_ratio if self._steady_peak_exact_ratio > 0.0 else 1.0

    @property
    def op_peak_afull_ratio(self) -> float:
        if self._steady_peak_cands or self._op_peak_cands:
            self.finalize_exact_peaks()
        val = max(self._op_peak_exact_ratio, self._steady_peak_exact_ratio)
        return val if val > 0.0 else 1.0

    def online_extra_state_bytes(self, extra_unions: Optional[List[np.ndarray]] = None,
                                 extra_state_objs: Optional[list] = None) -> int:
        """Charge ACTUAL retained online serving & manager state:
        - C++ BranchRegistry allocated bytes
        - Compact int32 per-segment union arrays (exact .nbytes)
        - Actual sys.getsizeof of retained Python dicts/lists (ver_to_seg, branch_ids, per-seg vers/spine/branches/sizes)"""
        reg_b = int(self.L.espalier_branch_reg_bytes(self.branch_reg)) if self.branch_reg else 0
        union_arr_b = sum(int(sg["union"].nbytes) for sg in self.segs)
        if extra_unions:
            union_arr_b += sum(int(u.nbytes) for u in extra_unions)
        seen: set[int] = set()
        py_meta_b = _py_container_bytes(self.ver_to_seg, seen) + _py_container_bytes(self.branch_ids, seen)
        for sg in self.segs:
            py_meta_b += (
                _py_container_bytes(sg["vers"], seen)
                + _py_container_bytes(sg["spine"], seen)
                + _py_container_bytes(sg["branches"], seen)
                + _py_container_bytes(sg["sizes"], seen)
            )
            if sg.get("meta"):
                py_meta_b += _py_container_bytes(sg["meta"].get("slot_map", {}), seen)
        if self.routing_tbl is not None:
            py_meta_b += _py_container_bytes(self.routing_tbl.get("ver_to_vid", {}), seen)
        # Replacement objects alive during an overlap (new maps / lists / slot_map), walked with the SAME `seen`
        # set so strings and values shared with the live state are not charged twice.
        for obj in (extra_state_objs or []):
            py_meta_b += _py_container_bytes(obj, seen)
        return reg_b + union_arr_b + py_meta_b

    def _seg_cost(self, u_size: int, sizes: List[int]) -> float:
        return sum((u_size / max(1, sz)) ** self.alpha for sz in sizes)

    def _build_seg_meta(self, sg: dict, record_overlap: bool = True):
        t0 = time.perf_counter()
        n = int(self.L.l3_graph_n(sg["gp"]))
        g_gid = np.empty(n, dtype=np.int32)
        g_del = np.empty(n, dtype=np.uint8)
        self.L.l3_graph_info(sg["gp"], g_gid.ctypes.data_as(c_i32), g_del.ctypes.data_as(c_u8))
        sp_list = sg["spine"] if sg["spine"] else list(sg["vers"])
        br_map = sg["branches"] if sg["spine"] else {}
        new_meta = B2.build_adaptive_meta(sp_list, br_map, self.vers_data, g_gid)
        old_meta = sg.get("meta")
        self.cum_vis_s += time.perf_counter() - t0
        self.n_vis_publications += 1
        if record_overlap and old_meta is not None:
            # Sample actual allocated serving state while BOTH old visibility AND new visibility (plus old route) are retained!
            self._record_peak(
                during_op=True,
                extra_vis_overlap_b=int(new_meta["total_meta_bytes"]),
                use_actual_allocated=True,
                allow_sync=False,
                extra_state_objs=[new_meta.get("slot_map", {})],
            )
        sg["meta"] = new_meta
        sg["dirty"] = False
        if old_meta is not None:
            B2.free_meta(old_meta)
        self.routing_dirty = True

    def sync_all_for_query(self, record_overlap: bool = True):
        any_changed = False
        for sg in self.segs:
            if sg["dirty"] or sg["meta"] is None:
                self._build_seg_meta(sg, record_overlap=record_overlap)
                any_changed = True
        if any_changed or self.routing_dirty or self.routing_tbl is None:
            all_v = list(self.ver_to_seg.keys())
            new_rt = None
            if all_v and self.segs:
                t_rt0 = time.perf_counter()
                new_rt = B2.build_routing_table_cpp(
                    all_v, self.ver_to_seg, [sg["meta"] for sg in self.segs],
                )
                self.cum_routing_s += time.perf_counter() - t_rt0
                self.n_routing_publications += 1
            old_rt = self.routing_tbl
            if record_overlap and new_rt is not None:
                # Sample actual allocated serving state while BOTH old route AND new route are retained!
                self._record_peak(
                    during_op=True,
                    extra_routing_b=int(new_rt["routing_bytes"]),
                    use_actual_allocated=True,
                    allow_sync=False,
                    extra_state_objs=[new_rt.get("ver_to_vid", {})],
                )
            self.routing_tbl = new_rt
            if old_rt is not None:
                B2.free_routing_table(old_rt)
            self.routing_dirty = False

    def _est_seg_vis_bytes(self, sg: dict) -> int:
        prev_b = int(sg["meta"]["total_meta_bytes"]) if sg.get("meta") else 0
        if not sg.get("dirty") and sg.get("meta"):
            return prev_b
        n_u = int(len(sg["union"]))
        nv_s = len(sg["vers"])
        sizeof_v = int(self.L.espalier_vis_sizeof())
        if nv_s == 0:
            return max(prev_b, sizeof_v) if n_u > 0 else prev_b
        if nv_s == 1:
            v0 = sg["vers"][0]
            v0_len = int(len(self.vers_data.get(v0, ())))
            if v0_len == n_u:
                # Even unfiltered 1-version SegmentVis allocates sizeof(SegmentVis)!
                return max(prev_b, sizeof_v)
            # Dirty 1-version segment with branch-only nodes still needs a 1-version dense bitmap!
            dense_1_b = sizeof_v + ((n_u + 63) // 64) * 8 + 1
            return max(prev_b, dense_1_b)
        # Provably conservative upper bound on build_adaptive_meta (which takes min(dense, twotier16)):
        dense_upper_b = sizeof_v + nv_s * ((n_u + 63) // 64) * 8 + nv_s
        return max(prev_b, dense_upper_b)

    def current_afull(self, n_union_vecs: Optional[int] = None, extra_gps: Optional[List[int]] = None,
                      extra_vis_b: Optional[List[int]] = None,
                      extra_unions: Optional[List[np.ndarray]] = None,
                      extra_routing_b: int = 0,
                      extra_vis_overlap_b: int = 0,
                      use_actual_allocated: bool = False,
                      extra_state_objs: Optional[list] = None) -> dict:
        if n_union_vecs is None:
            nv = int(len(self.retained_union_array(extra_unions=extra_unions)))
        else:
            nv = int(n_union_vecs)
        gps = [sg["gp"] for sg in self.segs if sg.get("gp")]
        if use_actual_allocated:
            vis = [int(sg["meta"]["total_meta_bytes"]) if sg.get("meta") else 0 for sg in self.segs if sg.get("gp")]
        else:
            vis = [self._est_seg_vis_bytes(sg) for sg in self.segs if sg.get("gp")]
        if extra_gps:
            gps.extend(extra_gps)
            vis.extend(extra_vis_b or [0] * len(extra_gps))
        if extra_vis_overlap_b > 0:
            if vis:
                vis[0] += int(extra_vis_overlap_b)
            else:
                gps.append(None)
                vis.append(int(extra_vis_overlap_b))
        n_active_v = len(self.ver_to_seg)
        if self.routing_tbl is not None:
            routing_b = int(self.routing_tbl["routing_bytes"])
        elif use_actual_allocated:
            routing_b = 0
        else:
            routing_b = (int(self.L.espalier_routing_sizeof()) + n_active_v * 8) if n_active_v > 0 else 0
        routing_b += int(extra_routing_b)
        online_st_b = self.online_extra_state_bytes(extra_unions=extra_unions, extra_state_objs=extra_state_objs)
        af = B2.account_afull_cpp(nv, self.dim, self.elem_bytes, gps, vis,
                                  routing_bytes=routing_b, extra_state_bytes=online_st_b)
        af["online_state_bytes"] = int(online_st_b)
        af["n_retained_union_vecs"] = int(nv)
        return af

    def _record_peak(self, during_op: bool, extra_gps: Optional[List[int]] = None,
                     extra_vis_b: Optional[List[int]] = None,
                     extra_unions: Optional[List[np.ndarray]] = None,
                     extra_routing_b: int = 0,
                     extra_vis_overlap_b: int = 0,
                     use_actual_allocated: bool = False,
                     allow_sync: bool = True,
                     extra_state_objs: Optional[list] = None):
        """Measurement-only event-gate & peak sampler:
        - Numerator charges RETAINED vectors + actual allocated graphs/vis/route/state.
        - Denominator is the ACTIVE union reference (matching checkpoints identically!).
        - Cap verdict is exact (resolving exact active-union denom iff total_b lies in (cap_lb, cap_ub]).
        - Peak ratios use exact active-union denominators via deferred non-dominated resolution.
        - Entire measurement overhead is tracked in cum_measure_only_s (excluded from maintenance seconds)."""
        if self.observe_mode == "off":
            return
        t_m0 = time.perf_counter()
        sync_s = 0.0
        if self.observe_mode == "bytes":
            # Numerator-only peak (no denominator builds, no candidate arrays): used inside RSS windows.
            try:
                af_b = self.current_afull(
                    extra_gps=extra_gps, extra_vis_b=extra_vis_b, extra_unions=extra_unions,
                    extra_routing_b=extra_routing_b, extra_vis_overlap_b=extra_vis_overlap_b,
                    extra_state_objs=extra_state_objs, use_actual_allocated=use_actual_allocated,
                )
                self.op_peak_afull_bytes = max(self.op_peak_afull_bytes, int(af_b["total_bytes"]))
            finally:
                self.cum_measure_only_s += time.perf_counter() - t_m0
            return
        try:
            ret_u = self.retained_union_array(extra_unions=extra_unions)
            act_u = self.active_union_array()
            n_ret = int(len(ret_u))
            n_act = int(len(act_u))
            if n_ret == 0 or n_act == 0:
                return
            af = self.current_afull(
                n_union_vecs=n_ret, extra_gps=extra_gps, extra_vis_b=extra_vis_b,
                extra_unions=extra_unions, extra_routing_b=extra_routing_b,
                extra_vis_overlap_b=extra_vis_overlap_b, extra_state_objs=extra_state_objs,
                use_actual_allocated=use_actual_allocated,
            )
            denom_lb, denom_ub = self._union_denom_bounds(act_u)
            cap_lb = self._cap_bytes(denom_lb)
            cap_ub = self._cap_bytes(denom_ub)
            total_b = int(af["total_bytes"])

            if total_b > cap_lb and allow_sync and any(sg.get("dirty") or sg.get("meta") is None for sg in self.segs):
                t_sy0 = time.perf_counter()
                self.sync_all_for_query(record_overlap=True)
                sync_s += time.perf_counter() - t_sy0
                af = self.current_afull(
                    n_union_vecs=n_ret, extra_gps=extra_gps, extra_vis_b=extra_vis_b,
                    extra_unions=extra_unions, extra_routing_b=extra_routing_b,
                    extra_vis_overlap_b=extra_vis_overlap_b, extra_state_objs=extra_state_objs,
                    use_actual_allocated=True,
                )
                total_b = int(af["total_bytes"])

            act_key = (n_act, gids_digest(act_u))
            _ent = self._denom_canon.get(act_key)
            denom_exact: Optional[int] = int(_ent[0]) if _ent is not None else None
            if denom_exact is not None:
                breached = bool(total_b > self._cap_bytes(denom_exact))
            elif total_b <= cap_lb:
                breached = False
            elif total_b > cap_ub:
                breached = True
            else:
                # Ambiguous cap crossing: resolve exact active-union HNSW bytes!
                denom_exact = self._exact_union_denom_bytes(act_u, purpose="measurement")
                breached = bool(total_b > self._cap_bytes(denom_exact))

            if total_b > self.op_peak_afull_bytes:
                self.op_peak_afull_bytes = total_b

            if during_op:
                self._add_peak_candidate(True, total_b, act_u, denom_lb, denom_ub, denom_exact, act_key)
                if breached:
                    self.cap_ever_exceeded_during_op = True
                    self.confirmed_op_breaches += 1
            else:
                self._add_peak_candidate(False, total_b, act_u, denom_lb, denom_ub, denom_exact, act_key)
                self._add_peak_candidate(True, total_b, act_u, denom_lb, denom_ub, denom_exact, act_key)
                if breached:
                    self.cap_ever_exceeded_steady = True
                    self.confirmed_steady_breaches += 1
                    self.cap_ever_exceeded_during_op = True
        finally:
            self.cum_measure_only_s += max(0.0, (time.perf_counter() - t_m0) - sync_s)

    def _build_new_seg(self, vers_list: List[str], spine_list: List[str],
                       branches_map: Dict[str, List[str]], union_arr: np.ndarray,
                       sizes: List[int], is_branch_seg: bool) -> dict:
        gids = np.ascontiguousarray(np.unique(union_arr), dtype=np.int32)
        ix, gp, g_gid, gparts, bs, dc = build_graph_cpp(self.X, gids, M=16, efC=128, threads=self.threads)
        self.L.l3_hnsw_free(ix)
        if len(gids) > 0:
            self.gpn_est = 0.5 * self.gpn_est + 0.5 * (gparts["graph_bytes"] / len(gids))
        self.seg_nodes_inserted += len(gids)
        self.seg_dist_comps += int(dc)
        self.seg_graph_s += float(bs)
        self.cum_nodes_inserted += len(gids)
        self.cum_dist_comps += int(dc)
        self.cum_maint_s += float(bs)
        sg = {
            "vers": list(vers_list),
            "spine": list(spine_list),
            "branches": {k: list(v) for k, v in branches_map.items()},
            "union": gids,
            "sizes": list(sizes),
            "min_size": min(sizes) if sizes else 0,
            "is_branch_seg": bool(is_branch_seg),
            "gp": gp,
            "meta": None,
            "dirty": True,
        }
        t_v0 = time.perf_counter()
        sp_list = sg["spine"] if sg["spine"] else list(sg["vers"])
        br_map = sg["branches"] if sg["spine"] else {}
        sg["meta"] = B2.build_adaptive_meta(sp_list, br_map, self.vers_data, g_gid)
        sg["dirty"] = False
        self.cum_vis_s += time.perf_counter() - t_v0
        self.n_vis_publications += 1
        return sg

    def _insert_into_seg(self, sg: dict, new_gids: np.ndarray):
        if len(new_gids) == 0:
            return
        arr = np.ascontiguousarray(new_gids, dtype=np.int32)
        secs = ctypes.c_double()
        dc = ctypes.c_uint64()
        self.L.espalier_graph_insert_points(
            sg["gp"], self.X.ctypes.data_as(c_f),
            None, 0, arr.ctypes.data_as(c_i32), len(arr),
            16, 128, self.threads, ctypes.byref(secs), ctypes.byref(dc),
        )
        self.seg_nodes_inserted += len(arr)
        self.seg_dist_comps += int(dc.value)
        self.seg_graph_s += float(secs.value)
        self.cum_nodes_inserted += len(arr)
        self.cum_dist_comps += int(dc.value)
        self.cum_maint_s += float(secs.value)
        sg["dirty"] = True

    def _pick_coalesce_pair(self) -> int:
        best_idx = -1
        if self.coalesce_policy == "min_penalty":
            best_pen = (float("inf"), float("inf")) if self.online_policy in ("rebalance", "premerge", "latency") else float("inf")
            for i in range(len(self.segs) - 1):
                s1, s2 = self.segs[i], self.segs[i + 1]
                if (s1["is_branch_seg"] or s2["is_branch_seg"]) and len(self.segs) > 2:
                    continue
                u_m = np.union1d(s1["union"], s2["union"])
                saved = (len(s1["union"]) + len(s2["union"])) - len(u_m)
                if saved <= 0:
                    continue
                c_old = self._seg_cost(len(s1["union"]), s1["sizes"]) + self._seg_cost(len(s2["union"]), s2["sizes"])
                c_new = self._seg_cost(len(u_m), s1["sizes"] + s2["sizes"])
                pen = (c_new - c_old) / saved
                if self.online_policy in ("rebalance", "premerge", "latency"):
                    pen = (len(u_m) / max(1, min(s1["min_size"], s2["min_size"])), pen)
                if pen < best_pen:
                    best_pen = pen; best_idx = i
        else:
            cands = []
            for i in range(len(self.segs) - 1):
                s1, s2 = self.segs[i], self.segs[i + 1]
                if (s1["is_branch_seg"] or s2["is_branch_seg"]) and len(self.segs) > 2:
                    continue
                u_m = np.union1d(s1["union"], s2["union"])
                if (len(s1["union"]) + len(s2["union"])) - len(u_m) > 0:
                    cands.append(i)
            if cands:
                best_idx = cands[0] if self.coalesce_policy == "fifo" else cands[int(self.rng.integers(0, len(cands)))]
        if best_idx < 0:
            for i in range(len(self.segs) - 1):
                u_m = np.union1d(self.segs[i]["union"], self.segs[i + 1]["union"])
                if (len(self.segs[i]["union"]) + len(self.segs[i + 1]["union"])) - len(u_m) > 0:
                    return i
        if best_idx < 0:
            best_u = float("inf")
            for i in range(len(self.segs) - 1):
                lu = len(np.union1d(self.segs[i]["union"], self.segs[i + 1]["union"]))
                if lu < best_u:
                    best_u = lu; best_idx = i
        return best_idx

    def _replacement_state_ub(self, merged_vers: List[str], n_global: Optional[int] = None) -> int:
        return replacement_state_ub(merged_vers, len(self.ver_to_seg) if n_global is None else int(n_global))

    def _est_coalesce_overlap_bytes(self, best_idx: int) -> int:
        """PROVEN upper bound on transient allocation overlap of coalescing segs[best_idx] and segs[best_idx+1],
        including merged graph (proven SafeAlg upper bound), merged visibility (proven dense upper bound),
        merged union array (exact), and replacement routing table (exact) — zero heuristic margins."""
        if best_idx < 0 or best_idx + 1 >= len(self.segs):
            return 0
        s1, s2 = self.segs[best_idx], self.segs[best_idx + 1]
        if self.online_policy in ("rebalance", "premerge", "latency"):
            from espalier_repair import merge_overlap
            return merge_overlap(self, s1, s2)
        active_vers = s1["vers"] + s2["vers"]
        if not active_vers:
            return 0
        u_m = np.unique(np.concatenate([self.vers_data[av] for av in active_vers])).astype(np.int32)
        n_m = len(u_m)
        nv_m = len(active_vers)
        sizeof_v = int(self.L.espalier_vis_sizeof())
        if nv_m == 1:
            v0_len = int(len(self.vers_data.get(active_vers[0], ())))
            vis_ub = sizeof_v if v0_len == n_m else (sizeof_v + ((n_m + 63) // 64) * 8 + 1)
        else:
            vis_ub = sizeof_v + nv_m * ((n_m + 63) // 64) * 8 + nv_m
        n_active_v = len(self.ver_to_seg)
        rt_ov = (int(self.L.espalier_routing_sizeof()) + n_active_v * 8) if n_active_v > 0 else 0
        return self._graph_bytes_ub(u_m) + vis_ub + n_m * 4 + rt_ov + self._replacement_state_ub(active_vers)

    def _coalesce_once(self, best_idx: int, reserve: int = 0):
        if self.online_policy == "latency":
            from espalier_latency import merge_latency
            return merge_latency(self, best_idx, reserve)
        if self.online_policy == "premerge":
            from espalier_repair import merge_planned
            return merge_planned(self, best_idx, reserve)
        if self.online_policy == "rebalance":
            from espalier_repair import merge_incremental
            return merge_incremental(self, best_idx)
        s1, s2 = self.segs[best_idx], self.segs[best_idx + 1]
        active_vers = s1["vers"] + s2["vers"]
        active_u = np.unique(np.concatenate([self.vers_data[av] for av in active_vers])).astype(np.int32) if active_vers else np.empty(0, dtype=np.int32)
        merged_sp = s1["spine"] + s2["spine"]
        merged_br: Dict[str, List[str]] = {}
        for k, bl in s1["branches"].items():
            merged_br[k] = list(bl)
        for k, bl in s2["branches"].items():
            merged_br[k] = merged_br.get(k, []) + list(bl)
        merged_sizes = [len(self.vers_data[av]) for av in active_vers]

        # Build merged segment AND replacement RoutingTable* while s1, s2, their metas, AND old routing_tbl
        # are ALL STILL resident, and sample exact allocated replacement overlap!
        merged = self._build_new_seg(
            active_vers, merged_sp, merged_br, active_u, merged_sizes,
            s1["is_branch_seg"] and s2["is_branch_seg"],
        )
        new_segs = self.segs[:best_idx] + [merged] + self.segs[best_idx + 2 :]
        new_v2s = {v: idx for idx, sg in enumerate(new_segs) for v in sg["vers"]}
        all_v = list(new_v2s.keys())
        new_rt = None
        if all_v and new_segs and all(sg.get("meta") is not None for sg in new_segs):
            t_rt0 = time.perf_counter()
            new_rt = B2.build_routing_table_cpp(all_v, new_v2s, [sg["meta"] for sg in new_segs])
            self.cum_routing_s += time.perf_counter() - t_rt0
            self.n_routing_publications += 1
        self._record_peak(
            during_op=True,
            extra_gps=[merged["gp"]],
            extra_vis_b=[int(merged["meta"]["total_meta_bytes"])],
            extra_unions=[merged["union"]],
            extra_routing_b=(int(new_rt["routing_bytes"]) if new_rt is not None else 0),
            use_actual_allocated=True,
            allow_sync=False,
            extra_state_objs=[new_v2s, merged["vers"], merged["spine"], merged["branches"], merged["sizes"],
                              merged.get("meta", {}).get("slot_map", {}),
                              (new_rt or {}).get("ver_to_vid", {})],
        )
        # Swap and free old s1, s2, and old routing_tbl (reclaiming any deleted-branch-only vectors!)
        old_rt = self.routing_tbl
        self.segs = new_segs
        self.ver_to_seg = new_v2s
        self.routing_tbl = new_rt
        self.routing_dirty = (new_rt is None and bool(all_v))
        self._free_seg(s1)
        self._free_seg(s2)
        if old_rt is not None:
            B2.free_routing_table(old_rt)
        self._invalidate_union_caches()
        self.n_coalesces += 1

    def _resolve_cap_for_admission(self, act_u: np.ndarray, test_bytes: int) -> int:
        """Decision-equivalent admission cap check using PROVEN (cap_lb, cap_ub) over active union `act_u`
        (zero unproved 15% band; resolves exact union HNSW bytes iff test_bytes lies in (cap_lb, cap_ub])."""
        denom_lb, denom_ub = self._union_denom_bounds(act_u)
        cap_lb = self._cap_bytes(denom_lb)
        cap_ub = self._cap_bytes(denom_ub)
        # Optional cuts can be declined without an exact reference build.
        if self.online_policy in ("conservative", "rebalance", "premerge", "latency") or test_bytes <= cap_lb:
            return cap_lb
        if self.use_budget_shortcut:
            if test_bytes > cap_ub:
                return cap_ub
            self.exact_bound_resolutions += 1
            return self._cap_bytes(self._exact_union_denom_bytes(act_u, purpose="decision"))
        # Without shortcut: resolve exact whenever test_bytes > cap_lb
        self.exact_bound_resolutions += 1
        return self._cap_bytes(self._exact_union_denom_bytes(act_u, purpose="decision"))

    def _enforce_budget(self, reserve_bytes: int = 0):
        """Proactively coalesce in exact integer A_full bytes against the ACTIVE-UNION reference (charging
        RETAINED vectors in the numerator), using proven bounds and the decision-equivalent shortcut:
        - reserve_bytes == 0: resolve exact cap only when cur_b > cap_lb.
        - reserve_bytes > 0: resolve exact cap iff any decision threshold lies in (cap_lb, cap_ub].
        Pair selection and RNG draws are preserved identically before the resolution guard."""
        reserve_bytes = max(0, int(reserve_bytes))
        if self.active_union_size == 0 or self.coalesce_policy == "none":
            self._record_peak(during_op=False, use_actual_allocated=True, allow_sync=False)
            return
        while len(self.segs) > 1:
            if any(sg.get("dirty") or sg.get("meta") is None for sg in self.segs) or self.routing_dirty:
                self.sync_all_for_query(record_overlap=True)
            ret_u = self.retained_union_array()
            act_u = self.active_union_array()
            if len(act_u) == 0:
                break
            cur_b = self.current_afull(n_union_vecs=len(ret_u), use_actual_allocated=True)["total_bytes"]
            best_idx = self._pick_coalesce_pair()
            if best_idx < 0:
                break
            coal_ov = self._est_coalesce_overlap_bytes(best_idx)
            s1, s2 = self.segs[best_idx], self.segs[best_idx + 1]
            saved = (len(s1["union"]) + len(s2["union"])) - len(np.union1d(s1["union"], s2["union"]))
            useful = (saved > 0) or (len(self.segs) >= 3)

            denom_lb, denom_ub = self._union_denom_bounds(act_u)
            cap_lb = self._cap_bytes(denom_lb)
            cap_ub = self._cap_bytes(denom_ub)

            if self.use_budget_shortcut:
                if reserve_bytes == 0:
                    need_exact = (cur_b > cap_lb)
                else:
                    thresholds = (cur_b, cur_b + coal_ov, cur_b + reserve_bytes, cur_b + reserve_bytes + coal_ov)
                    need_exact = any(cap_lb < th <= cap_ub for th in thresholds)
            else:
                max_probe = max(cur_b + reserve_bytes, cur_b + coal_ov, cur_b + reserve_bytes + coal_ov)
                need_exact = (max_probe > cap_lb)

            # When merging is provably safe, merge early instead of building
            # a reference graph just to check whether we can postpone it.
            if (self.online_policy in ("conservative", "rebalance", "premerge", "latency") and useful and reserve_bytes > 0
                    and cur_b + coal_ov <= cap_lb < cur_b + coal_ov + reserve_bytes):
                need_exact = False
            if need_exact:
                self.exact_bound_resolutions += 1
                cap_b = self._cap_bytes(self._exact_union_denom_bytes(act_u, purpose="decision"))
            else:
                cap_b = cap_lb

            steady_breached = (cur_b > cap_b)
            overlap_fits = (cur_b + coal_ov <= cap_b)
            need_headroom = (cur_b + reserve_bytes > cap_b)
            can_proactive = (
                (not steady_breached)
                and (not need_headroom)
                and useful
                and overlap_fits
                and (cur_b + reserve_bytes + coal_ov > cap_b)
            )
            if steady_breached:
                if not overlap_fits:
                    alt_idx = -1
                    alt_ov = float("inf")
                    for i in range(len(self.segs) - 1):
                        ov_i = self._est_coalesce_overlap_bytes(i)
                        if cur_b + ov_i <= cap_b and ov_i < alt_ov:
                            alt_ov = ov_i
                            alt_idx = i
                    if alt_idx >= 0:
                        best_idx = alt_idx
                self.coalesce_pair_history.append(("steady_coalesce", int(best_idx), int(reserve_bytes)))
                self._coalesce_once(best_idx)
            elif (need_headroom and overlap_fits) or can_proactive:
                self.coalesce_pair_history.append(("proactive_coalesce", int(best_idx), int(reserve_bytes)))
                self._coalesce_once(best_idx, reserve_bytes)
            else:
                self.coalesce_pair_history.append(("keep", int(best_idx), int(reserve_bytes)))
                break
        self._record_peak(during_op=False, use_actual_allocated=True, allow_sync=False)

    def _est_new_seg_bytes(self, n_nodes: int) -> int:
        return int(math.ceil(n_nodes * self.gpn_est)) + int(self.L.l3_graph_sizeof()) + 256

    def _merged_tail_vis_bytes(self, tail: dict, new_v: str, gids: np.ndarray) -> int:
        """Exact allocated SegmentVis bytes of the segment that coalescing `tail` with a new one-version segment
        for `new_v` would build now (same spine/branch layout as _coalesce_once + _build_new_seg), over `gids`
        (tail union incl. retained deleted nodes plus the new version: a superset of the merged active union,
        so the result is >= the merged segment's actual vis bytes). Encoding size does not depend on node order."""
        t0 = time.perf_counter()
        merged_sp = list(tail["spine"]) + [new_v]
        merged_br = {k: list(b) for k, b in tail["branches"].items()}
        merged_br[new_v] = merged_br.get(new_v, [])
        m = B2.build_adaptive_meta(merged_sp, merged_br, self.vers_data, np.ascontiguousarray(gids, dtype=np.int32))
        try:
            return int(m["total_meta_bytes"])
        finally:
            B2.free_meta(m)
            self.cum_admission_vis_s += time.perf_counter() - t0
            self.n_admission_vis_builds += 1

    def _prospective_state_growth_ub(self, new_v: Optional[str]) -> int:
        """Upper bound on Python manager-state growth from admitting a one-version segment (replaces the A6 +1024):
        the new segment's containers and slot_map (exact sizes of fresh objects), plus a ver_to_seg table resize
        (bounded by twice a freshly built table with one more entry; CPython resizes to <= 4x used entries)."""
        nv = new_v if new_v is not None else ""
        fresh_v2s = dict(self.ver_to_seg)
        fresh_v2s[nv] = len(self.segs)
        b = 2 * int(sys.getsizeof(fresh_v2s))
        b += _py_container_bytes([nv]) * 2 + _py_container_bytes({nv: []}) + _py_container_bytes([0]) + _py_container_bytes({nv: 0})
        return int(b)

    def _can_admit_new_seg(self, new_seg_b: int, new_u_arr: np.ndarray, new_v: Optional[str] = None) -> bool:
        """Check whether admitting a new segment leaves headroom for steady state, routing overlap,
        AND future coalesce overlap, using proven upper bounds against the ACTIVE-UNION reference.
        12-10: when the request exceeds cap_lb, the future-coalesce visibility term (dense upper bound) is replaced
        by the exact bytes of the merged visibility (built and freed): the dense bound exceeded the adaptive
        encoding ~7x on W1a pandas and refused every cut in smoke7. Admission is unchanged whenever the dense
        bound already fits under cap_lb."""
        if any(sg.get("dirty") or sg.get("meta") is None for sg in self.segs) or self.routing_dirty:
            self.sync_all_for_query(record_overlap=True)
        ret_u = self.retained_union_array(extra_unions=[new_u_arr])
        act_u = self.active_union_array(extra_unions=[new_u_arr])
        cur_b = self.current_afull(n_union_vecs=len(ret_u), use_actual_allocated=True)["total_bytes"]
        new_seg_ub = max(int(new_seg_b), self._graph_bytes_ub(new_u_arr))
        new_vis_b = int(self.L.espalier_vis_sizeof())
        n_next_v = len(self.ver_to_seg) + 1
        new_rt_b = int(self.L.espalier_routing_sizeof()) + n_next_v * 8
        if self.segs:
            tail_u = np.union1d(self.segs[-1]["union"], new_u_arr)
            n_t = int(len(tail_u))
            nv_t = len(self.segs[-1]["vers"]) + 1
            tail_vis_ub = int(self.L.espalier_vis_sizeof()) + nv_t * ((n_t + 63) // 64) * 8 + nv_t
            future_ov = (self._graph_bytes_ub(tail_u) + tail_vis_ub + int(tail_u.nbytes) + new_rt_b
                         + self._replacement_state_ub(list(self.segs[-1]["vers"]) + [new_v if new_v is not None else ""],
                                                     n_global=len(self.ver_to_seg) + 1))
        else:
            future_ov = 0
        if self.segs and self.online_policy in ("rebalance", "premerge", "latency"):
            # The incremental merge retains the larger live graph. Even if
            # the new graph is larger, its lower bound applies before build.
            tail = self.segs[-1]
            reused = (B2.graph_afull_parts_cpp(tail["gp"])["graph_bytes"]
                      if len(tail["union"]) >= len(new_u_arr)
                      else self._graph_bytes_bounds(new_u_arr)[0])
            if self.reclaim_enabled:
                reused = min(reused, self._graph_bytes_ub(tail_u))
            future_ov -= reused
        need_b = (cur_b + new_seg_ub + new_vis_b + int(new_u_arr.nbytes) + new_rt_b + future_ov
                  + self._prospective_state_growth_ub(new_v))
        if self.segs and new_v is not None and new_v in self.vers_data:
            cap_lb = self._cap_bytes(self._union_denom_bounds(act_u)[0])
            if need_b > cap_lb:
                exact_vis = self._merged_tail_vis_bytes(self.segs[-1], new_v, tail_u)
                if exact_vis < tail_vis_ub:
                    need_b = need_b - tail_vis_ub + exact_vis
        if self.reclaim_enabled and self.n_branch_deletes:
            # A new cut must not consume the space used to remove the next
            # batch of retired nodes. Use previously observed deletion sizes.
            from espalier_reclaim import prune_reserve
            cleanup = max([prune_reserve(self, len(new_u_arr), [new_v], n_next_v)] +
                          [prune_reserve(self, len(s["union"]), s["vers"], n_next_v) for s in self.segs])
            need_b = max(need_b, cur_b + new_seg_ub + new_vis_b + int(new_u_arr.nbytes)
                         + new_rt_b + self._prospective_state_growth_ub(new_v) + cleanup + self.max_release_bytes)
        cap_b = self._resolve_cap_for_admission(act_u, need_b)
        return need_b <= cap_b

    def _last_spine_seg_idx(self) -> int:
        for i in range(len(self.segs) - 1, -1, -1):
            if not self.segs[i]["is_branch_seg"]:
                return i
        return -1

    def _should_attempt_spine_cut(self, arr: np.ndarray) -> Tuple[bool, float, int]:
        """Shared cut-trigger predicate used identically by append_spine and R5's cut-peak probe."""
        tail_idx = self._last_spine_seg_idx()
        if tail_idx < 0:
            return False, 1.0, 0
        tail = self.segs[tail_idx]
        sz = int(len(arr))
        cand_u = np.union1d(tail["union"], arr)
        cand_min = min(tail["min_size"], sz)
        share = cand_min / max(1, len(cand_u))
        new_seg_ub = self._graph_bytes_ub(arr)
        cur_b = self.current_afull(use_actual_allocated=True)["total_bytes"]
        cap_b = self._cap_bytes()
        if self.online_policy in ("rebalance", "premerge", "latency"):
            return bool(share < 1 / (1 + self.beta)), float(share), int(new_seg_ub)
        if self.online_policy != "original":
            # Raise the target as unused bytes grow relative to the cost of a
            # new graph. This is a trigger only. Admission still checks all bytes.
            room = max(1, cap_b - cur_b)
            slack = max(0.0, 1.0 - 2.0 * new_seg_ub / room)
            target = self.s_cut + (1.0 - self.s_cut) * slack
            return bool(share < target), float(share), int(new_seg_ub)
        near_cap = (cur_b + new_seg_ub > int(0.88 * cap_b))
        min_tail_vers = 3 if (near_cap and self.n_coalesces > 0) else 1
        eff_cut = (self.s_cut * 0.90) if (near_cap and self.n_coalesces > 0) else self.s_cut
        return bool(share < eff_cut and len(tail["vers"]) >= min_tail_vers), float(share), int(new_seg_ub)

    def append_spine(self, v: str, chunks: np.ndarray):
        cuts = self.n_cuts
        self._append_spine(v, chunks)
        self.n_spine_appends += 1
        repaired = False
        if self.online_policy in ("rebalance", "premerge", "latency") and self.n_spine_appends % 8 == 0:
            from espalier_repair import rebalance_local
            started = time.perf_counter()
            repaired = rebalance_local(self)
            self.n_repairs += int(repaired)
            self.repair_wall_s += time.perf_counter() - started
        if self.delta_enabled and not repaired and (self.n_cuts > cuts or self.n_spine_appends % 8 == 0):
            from espalier_repair import split_with_reuse
            started = time.perf_counter()
            self.n_repairs += int(split_with_reuse(self))
            self.repair_wall_s += time.perf_counter() - started
        if self.online_policy == "repair" and self.n_spine_appends % 16 == 0:
            from espalier_repair import repair_one_segment

            started = time.perf_counter()
            self.n_repairs += int(repair_one_segment(self))
            self.repair_wall_s += time.perf_counter() - started

    def _append_spine(self, v: str, chunks: np.ndarray):
        arr = np.ascontiguousarray(np.unique(chunks), dtype=np.int32)
        self.vers_data[v] = arr
        sz = int(len(arr))
        tail_idx = self._last_spine_seg_idx()
        if tail_idx < 0:
            self._enforce_budget(reserve_bytes=self._graph_bytes_ub(arr))
            sg = self._build_new_seg([v], [v], {v: []}, arr, [sz], False)
            self.segs.append(sg)
            self.ver_to_seg[v] = len(self.segs) - 1
            self.routing_dirty = True
            self._activated(arr)
            self.sync_all_for_query(record_overlap=True)
            self._enforce_budget()
            return
        should_cut, share, new_seg_ub = self._should_attempt_spine_cut(arr)
        if should_cut:
            # An optional cut need not evict useful segments to make space.
            # Required insertions still enforce the growth reserve below.
            if self.online_policy == "original":
                self._enforce_budget(reserve_bytes=int(new_seg_ub * 2.15))
            admitted = self._can_admit_new_seg(new_seg_ub, arr, v)
            if not admitted and self.online_policy in ("rebalance", "premerge", "latency"):
                from espalier_repair import fund_tail_cut
                started = time.perf_counter()
                admitted = fund_tail_cut(self, share, arr, v, new_seg_ub)
                self.repair_wall_s += time.perf_counter() - started
            if admitted:
                sg = self._build_new_seg([v], [v], {v: []}, arr, [sz], False)
                self.segs.append(sg)
                self.ver_to_seg[v] = len(self.segs) - 1
                self.n_cuts += 1
                self.routing_dirty = True
                self._activated(arr)
                self.sync_all_for_query(record_overlap=True)
                self._enforce_budget()
                return
        tail_idx = self._last_spine_seg_idx()
        tail = self.segs[tail_idx]
        cand_u = np.union1d(tail["union"], arr)
        cand_min = min(tail["min_size"], sz)
        new_gids = np.setdiff1d(arr, tail["union"], assume_unique=True)
        if len(new_gids) > 0:
            self._enforce_budget(reserve_bytes=self._graph_bytes_ub(new_gids))
            tail_idx = self._last_spine_seg_idx()
            tail = self.segs[tail_idx]
            cand_u = np.union1d(tail["union"], arr)
            cand_min = min(tail["min_size"], sz)
            new_gids = np.setdiff1d(arr, tail["union"], assume_unique=True)
        self._insert_into_seg(tail, new_gids)
        tail["vers"].append(v)
        tail["spine"].append(v)
        tail["branches"][v] = []
        tail["union"] = cand_u
        tail["min_size"] = cand_min
        tail["sizes"].append(sz)
        tail["dirty"] = True
        self.ver_to_seg[v] = tail_idx
        self.routing_dirty = True
        self._activated(arr)
        self.sync_all_for_query(record_overlap=True)
        self._enforce_budget()

    def add_branch(self, v: str, parent_v: str, chunks: np.ndarray):
        arr = np.ascontiguousarray(np.unique(chunks), dtype=np.int32)
        self.vers_data[v] = arr
        sz = int(len(arr))
        pidx = self.ver_to_seg.get(parent_v, len(self.segs) - 1)
        pseg = self.segs[pidx]
        bid = self.next_branch_id
        self.next_branch_id += 1
        self.branch_ids[v] = bid
        secs = ctypes.c_double()
        self.L.espalier_op_branch_create(self.branch_reg, bid, pidx, pidx, ctypes.byref(secs))

        cand_u = np.union1d(pseg["union"], arr)
        cand_min = min(pseg["min_size"], sz)
        new_seg_ub = self._graph_bytes_ub(arr)
        if self.online_policy not in ("rebalance", "premerge", "latency") and cand_min / max(1, len(cand_u)) < self.s_cut * 0.85:
            if self.online_policy != "conservative":
                self._enforce_budget(reserve_bytes=int(new_seg_ub * 2.15))
            if self._can_admit_new_seg(new_seg_ub, arr, v):
                sg = self._build_new_seg([v], [v], {v: []}, arr, [sz], True)
                self.segs.append(sg)
                self.ver_to_seg[v] = len(self.segs) - 1
                self.n_promotions += 1
                self.routing_dirty = True
                self._activated(arr)
                self.sync_all_for_query(record_overlap=True)
                self._enforce_budget()
                return
            pidx = self.ver_to_seg.get(parent_v, len(self.segs) - 1)
            pseg = self.segs[pidx]
            cand_u = np.union1d(pseg["union"], arr)
            cand_min = min(pseg["min_size"], sz)

        new_gids = np.setdiff1d(arr, pseg["union"], assume_unique=True)
        if len(new_gids) > 0:
            self._enforce_budget(reserve_bytes=self._graph_bytes_ub(new_gids))
            pidx = self.ver_to_seg.get(parent_v, len(self.segs) - 1)
            pseg = self.segs[pidx]
            cand_u = np.union1d(pseg["union"], arr)
            cand_min = min(pseg["min_size"], sz)
            new_gids = np.setdiff1d(arr, pseg["union"], assume_unique=True)
        self._insert_into_seg(pseg, new_gids)
        pseg["vers"].append(v)
        # A branch may fork from another branch: attach it to the spine version that its parent descends from.
        root = parent_v if parent_v in pseg["branches"] else next(
            (sv for sv, brs in pseg["branches"].items() if parent_v in brs), None)
        if root is not None:
            pseg["branches"][root].append(v)
        elif pseg["spine"]:
            pseg["branches"][pseg["spine"][-1]].append(v)
        else:
            pseg["spine"].append(v)
            pseg["branches"][v] = []
        pseg["union"] = cand_u
        pseg["min_size"] = cand_min
        pseg["sizes"].append(sz)
        pseg["dirty"] = True
        self.ver_to_seg[v] = pidx
        self.routing_dirty = True
        self._activated(arr)
        self.sync_all_for_query(record_overlap=True)
        self._enforce_budget()

    def delete_branch(self, v: str):
        if v not in self.ver_to_seg:
            return
        prior = self.active_union_size if self.reclaim_enabled else 0
        if self.delta_enabled:
            from espalier_reclaim import active_after_delete
            updated_active = active_after_delete(self, v, self.segs[self.ver_to_seg[v]])
        sidx = self.ver_to_seg.pop(v)
        sg = self.segs[sidx]
        bid = self.branch_ids.pop(v, -1)
        secs = ctypes.c_double()
        self.L.espalier_op_delete_branch(self.branch_reg, bid, None, 0, ctypes.byref(secs))
        self.vers_data.pop(v, None)  # Immediately release deleted-version array; graph nodes stay in retained_union until freed/coalesced!
        if v in sg["vers"]:
            idx = sg["vers"].index(v)
            sg["vers"].pop(idx)
            if idx < len(sg["sizes"]):
                sg["sizes"].pop(idx)
        for bk in list(sg["branches"].keys()):
            sg["branches"][bk] = [x for x in sg["branches"][bk] if x != v]
        if v in sg["spine"]:
            sg["spine"].remove(v)
            sg["branches"].pop(v, None)
        sg["min_size"] = min(sg["sizes"]) if sg["sizes"] else 0
        self.n_branch_deletes += 1
        self.routing_dirty = True

        if len(sg["vers"]) == 0:
            self._free_seg(sg)
            self.segs.pop(sidx)
            self.ver_to_seg = {vv: i for i, s in enumerate(self.segs) for vv in s["vers"]}
        else:
            sg["dirty"] = True
        # Use the new active population even while the graph still holds retired IDs.
        self._invalidate_union_caches()
        if self.delta_enabled:
            self._active_union_cache = updated_active
        self.sync_all_for_query(record_overlap=True)
        if self.reclaim_enabled and sg["vers"]:
            from espalier_reclaim import prune_retired
            started = time.perf_counter()
            lost = prior - self.active_union_size
            self.max_release_bytes = max(self.max_release_bytes,
                                         int(math.ceil(lost * (self.dim*self.elem_bytes+self.gpn_est)*(1+self.beta))))
            prune_retired(self, sidx)
            self.prune_wall_s += time.perf_counter()-started
        self._enforce_budget()

    def eval_live_versions_paired(self, eval_vers: List[str], scope: dict, qsplits: Dict[str, dict],
                                  gts_full: Dict[str, np.ndarray],
                                  offline_segs: Optional[List[Tuple[int, dict, int]]] = None,
                                  offline_v2s: Optional[Dict[str, int]] = None,
                                  offline_efs: Optional[Dict[str, int]] = None,
                                  target: float = 0.95) -> Tuple[dict, dict]:
        """Serve queries directly from this manager's OWN live C++ segments, timed in balanced paired reps
        against offline segments when provided."""
        self.sync_all_for_query()
        all_cores = sorted(os.sched_getaffinity(0))
        on_per, off_paired = {}, {}
        os.sched_setaffinity(0, {all_cores[0]})
        try:
            for v in eval_vers:
                sidx = self.ver_to_seg[v]
                sg = self.segs[sidx]
                Q_cal, Q_test, gt_cal, gt_test = get_version_queries_and_gt(scope, v, qsplits[v], gts_full[v])
                nq_c, nq_t = len(Q_cal), len(Q_test)
                oi_c = np.empty((nq_c, 10), dtype=np.int32); od_c = np.empty((nq_c, 10), dtype=np.float32)
                nd_c = np.empty(nq_c, dtype=np.uint64); qs_c = np.empty(nq_c, dtype=np.float64)
                ef, rec_cal, is_miss = calibrate_ef_grid(
                    lambda e: (run_segment_search_once(sg["gp"], self.X, Q_cal, sg["meta"], v, e, 10, oi_c, od_c, nd_c, qs_c, 1),
                               recall_at_k(oi_c, gt_cal, 10))[1],
                    target=target,
                )
                oi_t = np.empty((nq_t, 10), dtype=np.int32); od_t = np.empty((nq_t, 10), dtype=np.float32)
                nd_t = np.empty(nq_t, dtype=np.uint64); qs_t = np.empty(nq_t, dtype=np.float64)
                run_segment_search_once(sg["gp"], self.X, Q_test, sg["meta"], v, ef, 10, oi_t, od_t, nd_t, qs_t, 1)
                rec_test = recall_at_k(oi_t, gt_test, 10)
                nd_med = float(np.median(nd_t))

                if offline_segs is not None and offline_v2s is not None and offline_efs is not None:
                    off_s = offline_v2s[v]
                    off_gp, off_meta, _ = offline_segs[off_s]
                    off_ef = int(offline_efs[v])
                    oi_o = np.empty((nq_t, 10), dtype=np.int32); od_o = np.empty((nq_t, 10), dtype=np.float32)
                    nd_o = np.empty(nq_t, dtype=np.uint64); qs_o = np.empty(nq_t, dtype=np.float64)
                    on_reps, off_reps, rat_reps = paired_time_arm_vs_ref(
                        lambda: run_segment_search_once(sg["gp"], self.X, Q_test, sg["meta"], v, ef, 10, oi_t, od_t, nd_t, qs_t, 1),
                        lambda: run_segment_search_once(off_gp, self.X, Q_test, off_meta, v, off_ef, 10, oi_o, od_o, nd_o, qs_o, 1),
                        nq_t,
                    )
                    off_paired[v] = {
                        "ms_med": float(np.median(off_reps)),
                        "ms_reps": [round(x, 6) for x in off_reps],
                        "on_over_off_med": float(np.median(rat_reps)),
                    }
                    reps = on_reps
                else:
                    reps = [time_loop_ms(
                        lambda: run_segment_search_once(sg["gp"], self.X, Q_test, sg["meta"], v, ef, 10, oi_t, od_t, nd_t, qs_t, 1),
                        nq_t,
                    ) for _ in range(REPS)]

                on_per[v] = {
                    "ef": int(ef), "recall_cal": round(rec_cal, 5), "recall_test": round(rec_test, 5),
                    "miss": bool(is_miss), "ms_med": float(np.median(reps)),
                    "ms_reps": [round(x, 6) for x in reps], "ndist_med": nd_med,
                    "seg_idx": int(sidx), "seg_share": round(len(self.vers_data[v]) / max(1, len(sg["union"])), 5),
                    "meta_mode": sg["meta"]["mode"],
                }
        finally:
            os.sched_setaffinity(0, set(all_cores))
        return on_per, off_paired
