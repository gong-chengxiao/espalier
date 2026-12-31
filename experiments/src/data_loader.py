#!/usr/bin/env python3
"""Loader of the data sets and exact ground truth.

  - Scopes: w1 (SWE-bench), w1a (SWE-Gym with rollout branches), w2 (Linux), w3 (LongEval).
  - Checks ID membership, uniqueness, bounds, and that the versions cover the corpus exactly.
  - Fingerprints the inputs of the ground truth and writes the files atomically.
  - Replays the rollouts of w1a in the order of their parents.
  - Maps the base commit of every task instance to its nearest ancestor in the history.
"""
from __future__ import annotations
import fcntl
import glob
import hashlib
import json
import os
import pickle
import subprocess
import uuid
from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np

W1_ALL_REPOS = [
    "django", "sympy", "astropy", "scikit-learn",
    "matplotlib", "sphinx", "pylint", "pytest",
    "xarray", "requests", "seaborn", "flask",
]
W1_PRIMARY = ["django", "sympy", "astropy", "scikit-learn"]
W1A_REPOS = ["moto", "MONAI", "pandas"]


def deterministic_stride(items: List[str], count: int) -> List[str]:
    if len(items) <= count:
        return list(items)
    idx = np.linspace(0, len(items) - 1, count, dtype=int)
    seen, out = set(), []
    for i in idx.tolist():
        if items[i] not in seen:
            seen.add(items[i])
            out.append(items[i])
    return out


def validate_scope_coverage(name: str, X: np.ndarray, order: List[str], vers: Dict[str, np.ndarray]):
    """Validate that every version has unique sorted IDs in [0, len(X)) and their union == arange(len(X))."""
    N = int(X.shape[0])
    seen = np.zeros(N, dtype=np.bool_)
    for v in order:
        arr = vers[v]
        if len(arr) > 0:
            if arr[0] < 0 or arr[-1] >= N:
                raise ValueError(f"{name}:{v} has out-of-range IDs [{arr[0]}, {arr[-1]}] vs N={N}")
            if len(arr) > 1 and not bool(np.all(arr[:-1] < arr[1:])):
                raise ValueError(f"{name}:{v} IDs are not strictly sorted & unique!")
            seen[arr] = True
    n_covered = int(seen.sum())
    if n_covered != N:
        raise ValueError(f"{name}: union of {len(order)} versions covers {n_covered} != {N} vectors in X!")


def corpus_x_digest(X: np.ndarray) -> str:
    """Full-input deterministic SHA-256 digest of corpus array X (ZERO row sampling!).
    Streams 64 MiB row chunks via memoryview to avoid copying large arrays."""
    h = hashlib.sha256()
    h.update(f"shape={X.shape}:dtype={X.dtype}\0".encode())
    n = int(X.shape[0])
    if n == 0:
        return h.hexdigest()[:32]
    row_bytes = max(1, int(X.nbytes // n))
    chunk_rows = max(1, (64 * 1024 * 1024) // row_bytes)
    is_c = bool(X.flags["C_CONTIGUOUS"])
    for s in range(0, n, chunk_rows):
        e = min(n, s + chunk_rows)
        sl = X[s:e] if is_c else np.ascontiguousarray(X[s:e])
        h.update(memoryview(sl))
    return h.hexdigest()[:32]


def _gt_fingerprint(Q: np.ndarray, live_gids: np.ndarray, k: int, x_digest: str) -> str:
    h = hashlib.sha256()
    h.update(f"k={k}:nq={Q.shape[0]}:d={Q.shape[1]}:ng={len(live_gids)}:x={x_digest}\0".encode())
    h.update(np.ascontiguousarray(live_gids, dtype=np.int32).tobytes())
    h.update(np.ascontiguousarray(Q, dtype=np.float32).tobytes())
    return h.hexdigest()


def compute_exact_gt(X: np.ndarray, Q: np.ndarray, live_gids: np.ndarray, k: int = 10,
                     cache_path: Optional[str] = None, x_digest: Optional[str] = None) -> np.ndarray:
    """Exact FP32 L2 top-k ground truth (global IDs) with full-input fingerprinted, locked,
    immutable digest-addressed disk caching (zero two-file publication race!)."""
    live_c = np.ascontiguousarray(live_gids, dtype=np.int32)
    Q_c = np.ascontiguousarray(Q, dtype=np.float32)
    xd = x_digest if x_digest else corpus_x_digest(X)
    fp = _gt_fingerprint(Q_c, live_c, k, xd)

    imm_npy = None
    lock_path = None
    if cache_path:
        base, ext = os.path.splitext(cache_path)
        imm_npy = f"{base}_{fp[:20]}{ext or '.npy'}"
        lock_path = imm_npy + ".lock"
        if os.path.exists(imm_npy):
            try:
                gt_loaded = np.load(imm_npy)
                if gt_loaded.shape == (Q_c.shape[0], k) and gt_loaded.dtype == np.int32:
                    return gt_loaded
            except Exception:
                pass

    def _compute() -> np.ndarray:
        sub = np.ascontiguousarray(X[live_c], dtype=np.float32)
        q2 = np.sum(Q_c * Q_c, axis=1, keepdims=True)
        x2 = np.sum(sub * sub, axis=1)
        nq = Q_c.shape[0]
        gt = np.full((nq, k), -1, dtype=np.int32)
        kk = min(k, len(live_c))
        if kk > 0:
            bs = 128
            for s in range(0, nq, bs):
                e = min(nq, s + bs)
                d = q2[s:e] + x2[None, :] - 2.0 * (Q_c[s:e] @ sub.T)
                if kk < len(live_c):
                    part = np.argpartition(d, kk - 1, axis=1)[:, :kk]
                else:
                    part = np.broadcast_to(np.arange(len(live_c), dtype=np.int64), (e - s, len(live_c)))
                rows = np.arange(e - s)[:, None]
                p_dists = d[rows, part]
                p_gids = live_c[part]
                for ri in range(e - s):
                    ord_r = np.lexsort((p_gids[ri], p_dists[ri]))
                    gt[s + ri, :kk] = p_gids[ri, ord_r]
        return gt

    if not imm_npy or not lock_path:
        return _compute()

    os.makedirs(os.path.dirname(os.path.abspath(imm_npy)), exist_ok=True)
    with open(lock_path, "a+") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            if os.path.exists(imm_npy):
                try:
                    gt_loaded = np.load(imm_npy)
                    if gt_loaded.shape == (Q_c.shape[0], k) and gt_loaded.dtype == np.int32:
                        return gt_loaded
                except Exception:
                    pass
            gt = _compute()
            tmp_npy = f"{imm_npy}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            with open(tmp_npy, "wb") as f:
                np.save(f, gt)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_npy, imm_npy)
            return gt
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)


def load_w1_or_w1a_scope(data_root: str, kind: str, repo: str, dim: int = 384, n_sample: int = 14) -> dict:
    """Load one W1 (SWE-bench) or W1a (SWE-Gym) repository scope at 384-d or real 1024-d."""
    l3b_dir = os.path.join(data_root, "l3b")
    emb_dir = os.path.join(data_root, "emb")
    pkl = pickle.load(open(os.path.join(l3b_dir, kind, f"{repo}.pkl"), "rb"))

    if dim == 384:
        H = np.load(os.path.join(l3b_dir, "emb", f"{kind}_H.npy"))
        X_all = np.load(os.path.join(l3b_dir, "emb", f"{kind}_X.npy"), mmap_mode="r")
        Q_all = np.load(os.path.join(l3b_dir, "emb", f"{kind}_Q.npy"))
    else:
        H = np.load(os.path.join(emb_dir, f"{kind}_{dim}_H.npy"))
        X_all = np.load(os.path.join(emb_dir, f"{kind}_{dim}_X.npy"), mmap_mode="r")
        Q_all = np.load(os.path.join(emb_dir, f"{kind}_{dim}_Q.npy"))
    qm = json.load(open(os.path.join(l3b_dir, "emb", f"{kind}_qmeta.json")))

    if "order" in pkl:
        order = list(pkl["order"])
    else:
        times = pkl.get("times", {})
        order = sorted(list(pkl["bases"]), key=lambda b: (times.get(b, 0), b))
    vers_raw = pkl["vers"]
    repo_hashes = np.unique(np.concatenate([vers_raw[v] for v in order]))
    pos_in_H = np.searchsorted(H, repo_hashes)
    assert np.all((pos_in_H < len(H)) & (H[np.minimum(pos_in_H, len(H) - 1)] == repo_hashes)), (
        f"Missing hashes in {kind} {dim}-d for {repo}"
    )
    X = np.ascontiguousarray(X_all[pos_in_H], dtype=np.float32)

    vers = {}
    for v in order:
        hv = np.unique(vers_raw[v])
        pos = np.searchsorted(repo_hashes, hv)
        assert np.all((pos < len(repo_hashes)) & (repo_hashes[pos] == hv))
        vers[v] = pos.astype(np.int32)

    validate_scope_coverage(f"{kind}:{repo}", X, order, vers)

    q_idx = [i for i, m in enumerate(qm) if m.get("repo") == repo]
    Q = np.ascontiguousarray(Q_all[q_idx], dtype=np.float32)
    if len(Q) > 500:
        rng = np.random.default_rng(42)
        sel = np.sort(rng.choice(len(Q), size=500, replace=False))
        Q = np.ascontiguousarray(Q[sel], dtype=np.float32)

    samp = deterministic_stride(order, n_sample)
    return {
        "name": f"{kind}:{repo}",
        "kind": kind,
        "repo": repo,
        "dim": dim,
        "X": X,
        "Q": Q,
        "order": order,
        "vers": vers,
        "samp": samp,
    }


def load_w1a_full_dag_scope(data_root: str, repo: str, dim: int = 384, n_sample: int = 14) -> dict:
    """Load FULL W1a (SWE-Gym) repository DAG including ALL OpenHands rollout branches.
    Rollouts are ordered in parent-ordered replay order and sampled 7 spine + 7 rollout."""
    l3b_dir = os.path.join(data_root, "l3b")
    emb_dir = os.path.join(data_root, "emb")
    pkl = pickle.load(open(os.path.join(l3b_dir, "w1a", f"{repo}.pkl"), "rb"))

    if dim == 384:
        H = np.load(os.path.join(l3b_dir, "emb", "w1a_H.npy"))
        X_all = np.load(os.path.join(l3b_dir, "emb", "w1a_X.npy"), mmap_mode="r")
        Q_all = np.load(os.path.join(l3b_dir, "emb", "w1a_Q.npy"))
    else:
        H = np.load(os.path.join(emb_dir, f"w1a_{dim}_H.npy"))
        X_all = np.load(os.path.join(emb_dir, f"w1a_{dim}_X.npy"), mmap_mode="r")
        Q_all = np.load(os.path.join(emb_dir, f"w1a_{dim}_Q.npy"))
    qm = json.load(open(os.path.join(l3b_dir, "emb", "w1a_qmeta.json")))

    times = pkl.get("times", {})
    bases = sorted(list(pkl["bases"]), key=lambda b: (times.get(b, 0), b))
    bv = {b: pkl["vers"][b] for b in bases}
    vers_raw = {b: bv[b] for b in bases}
    branch_parent: Dict[str, str] = {}
    branches_of: Dict[str, List[str]] = {b: [] for b in bases}

    seen_ro: set[str] = set()
    n_dup_rollouts = 0
    for ro in pkl.get("rollouts", []):
        base_b = ro["base"]
        base_h = bv[base_b]
        for ci, (_p, add, dele) in enumerate(ro["commits"]):
            v = f"{ro['iid']}|{ro['run']}|{ci}"
            if v in seen_ro or v in bv:
                n_dup_rollouts += 1
                continue
            seen_ro.add(v)
            h = np.setdiff1d(np.union1d(base_h, add), dele)
            vers_raw[v] = h
            branch_parent[v] = base_b
            branches_of[base_b].append(v)

    # Canonical parent-ordered replay: each base followed by its rollout branches in deterministic name order
    order: List[str] = []
    rollout_vers_ordered: List[str] = []
    for b in bases:
        branches_of[b].sort()
        order.append(b)
        order.extend(branches_of[b])
        rollout_vers_ordered.extend(branches_of[b])
    assert len(order) == len(set(order)), f"Duplicate version IDs in w1a_dag:{repo} order!"

    all_arrays = [vers_raw[v] for v in order if len(vers_raw[v]) > 0]
    repo_hashes = np.unique(np.concatenate(all_arrays))
    pos_in_H = np.searchsorted(H, repo_hashes)
    assert np.all((pos_in_H < len(H)) & (H[np.minimum(pos_in_H, len(H) - 1)] == repo_hashes)), (
        f"Missing hashes in w1a full DAG {dim}-d for {repo}"
    )
    X = np.ascontiguousarray(X_all[pos_in_H], dtype=np.float32)

    vers = {}
    for v in order:
        hv = np.unique(vers_raw[v])
        pos = np.searchsorted(repo_hashes, hv)
        assert np.all((pos < len(repo_hashes)) & (repo_hashes[pos] == hv))
        vers[v] = pos.astype(np.int32)

    validate_scope_coverage(f"w1a_dag:{repo}", X, order, vers)

    q_idx = [i for i, m in enumerate(qm) if m.get("repo") == repo]
    Q = np.ascontiguousarray(Q_all[q_idx], dtype=np.float32)
    if len(Q) > 500:
        rng = np.random.default_rng(42)
        sel = np.sort(rng.choice(len(Q), size=500, replace=False))
        Q = np.ascontiguousarray(Q[sel], dtype=np.float32)

    h_s = n_sample // 2
    samp_bases = deterministic_stride(bases, h_s)
    samp_ro = deterministic_stride(rollout_vers_ordered, n_sample - h_s)
    samp = samp_bases + samp_ro
    nonempty_ro = [
        v for v in rollout_vers_ordered
        if len(vers[v]) != len(vers[branch_parent[v]]) or not np.array_equal(vers[v], vers[branch_parent[v]])
    ]
    return {
        "name": f"w1a_dag:{repo}",
        "kind": "w1a",
        "repo": repo,
        "dim": dim,
        "X": X,
        "Q": Q,
        "order": order,
        "spine": bases,
        "branches_of": branches_of,
        "branch_parent": branch_parent,
        "vers": vers,
        "samp": samp,
        "n_rollout_nonempty": len(nonempty_ro),
        "n_rollout_total": len(rollout_vers_ordered),
    }


def _resolve_nearest_git_ancestors(git_dir: str, shas: List[str], spine_set: set[str],
                                   spine_order_idx: Dict[str, int]) -> Dict[str, Tuple[Optional[str], Optional[int]]]:
    """Resolve each commit SHA to its nearest ancestor in spine_set by BFS over TRUE git commit parents.
    Returns {sha: (ancestor_sha_or_None, hop_distance_or_None)}."""
    out: Dict[str, Tuple[Optional[str], Optional[int]]] = {}
    if not shas:
        return out
    if not os.path.isdir(git_dir):
        raise FileNotFoundError(f"Git bare repo required for true ancestry mapping not found: {git_dir}")

    # Load full commit parent graph of the repo ONCE (fast: ~50k commits takes <0.3s)
    proc = subprocess.run(
        ["git", "--git-dir", git_dir, "rev-list", "--all", "--parents"],
        capture_output=True, text=True, check=True,
    )
    parents: Dict[str, List[str]] = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if parts:
            parents[parts[0]] = parts[1:]

    # Also check any commit not reachable from refs via individual rev-list --parents
    missing_from_all = [s for s in set(shas) if s not in parents]
    for s in missing_from_all:
        p2 = subprocess.run(
            ["git", "--git-dir", git_dir, "rev-list", "--parents", s],
            capture_output=True, text=True,
        )
        if p2.returncode == 0:
            for line in p2.stdout.splitlines():
                parts = line.split()
                if parts and parts[0] not in parents:
                    parents[parts[0]] = parts[1:]

    for sha in set(shas):
        if sha in spine_set:
            out[sha] = (sha, 0)
            continue
        if sha not in parents:
            out[sha] = (None, None)
            continue
        # Shortest-path BFS over parent edges to nearest ancestor in spine_set
        visited = {sha}
        frontier = [sha]
        dist = 0
        found: List[str] = []
        while frontier and not found:
            dist += 1
            nxt: List[str] = []
            for cur in frontier:
                for par in parents.get(cur, []):
                    if par in visited:
                        continue
                    visited.add(par)
                    if par in spine_set:
                        found.append(par)
                    else:
                        nxt.append(par)
            frontier = nxt
        if found:
            # Deterministic tie-break: most recent spine version (largest commit-order index), then SHA
            found.sort(key=lambda c: (-spine_order_idx.get(c, -1), c))
            out[sha] = (found[0], dist)
        else:
            out[sha] = (None, None)
    return out


# Dataset and split of each workload per workload:
#   W1  -> princeton-nlp/SWE-bench (test + dev splits only)
#   W1a -> SWE-Gym/SWE-Gym (train split only; NEVER SWE-bench!)
R3_SOURCE_ALLOWLIST = {
    "w1": [("princeton-nlp/SWE-bench", "test"), ("princeton-nlp/SWE-bench", "dev")],
    "w1a": [("SWE-Gym/SWE-Gym", "train")],
}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def load_real_access_weights(data_root: str, kind: str, repo: str, spine: List[str]) -> dict:
    """Load real SWE-bench (W1: test+dev allowlist) or SWE-Gym (W1a: train allowlist) task instance counts
    per spine version (R3 & R5).

    Strict verification:
      - REQUIRES l3b/swe/manifest.json (raises FileNotFoundError if missing).
      - Filters strictly by R3_SOURCE_ALLOWLIST[kind] (NEVER mixes SWE-bench into W1a or vice versa;
        NEVER appends unverified pickle tasks or rollouts).
      - Recomputes SHA256 of EVERY allowlisted parquet file and verifies against manifest checksum.
      - Maps every base_commit to our history by TRUE git commit ancestry (nearest ancestor in <repo>.git).
      - Audits conflicting instance_ids (same iid with different base_commit), duplicate iids, and unmapped SHAs.
      - Computes a canonical SHA256 fingerprint of the resolved version-to-count map (`version_count_map_sha256`).
    """
    import pandas as pd

    if kind not in R3_SOURCE_ALLOWLIST:
        raise ValueError(f"Unsupported kind for real access weights: {kind!r}")
    allowlist = list(R3_SOURCE_ALLOWLIST[kind])
    allow_set = set(allowlist)

    l3b_dir = os.path.join(data_root, "l3b")
    pkl_path = os.path.join(l3b_dir, kind, f"{repo}.pkl")
    pkl = pickle.load(open(pkl_path, "rb"))
    repo_full = str(pkl.get("repo", ""))
    spine_set = set(spine)
    spine_idx = {sv: i for i, sv in enumerate(spine)}

    swe_dir = os.path.join(l3b_dir, "swe")
    manifest_path = os.path.join(swe_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Required SWE manifest missing: {manifest_path}")
    manifest = json.load(open(manifest_path))
    manifest_sha256 = _sha256_file(manifest_path)

    raw_rows: List[Tuple[str, str, str]] = []
    per_source_raw: Dict[str, int] = {}
    manifest_sources = []
    matched_allow = set()

    for src in manifest.get("sources", []):
        ds = str(src.get("dataset", ""))
        sp = str(src.get("split", ""))
        if (ds, sp) not in allow_set:
            continue
        matched_allow.add((ds, sp))
        fn = src["file"]
        pq_path = os.path.join(swe_dir, fn)
        if not os.path.exists(pq_path):
            raise FileNotFoundError(f"Allowlisted manifest parquet missing: {pq_path}")
        expected_sha = str(src.get("sha256", "")).strip()
        if not expected_sha:
            raise RuntimeError(f"Manifest entry for {ds}:{sp} ({fn}) is missing required sha256!")
        actual_sha = _sha256_file(pq_path)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Manifest SHA256 mismatch for {pq_path}: actual={actual_sha} != manifest={expected_sha}"
            )
        df = pd.read_parquet(pq_path, columns=["instance_id", "repo", "base_commit"])
        sub = df[df["repo"].astype(str).apply(lambda s: s == repo_full or s.endswith("/" + repo))]
        src_key = f"{ds}:{sp}"
        per_source_raw[src_key] = per_source_raw.get(src_key, 0) + int(len(sub))
        manifest_sources.append({
            "source": src_key,
            "file": fn,
            "sha256": actual_sha,
            "sha256_verified": True,
            "total_split_rows": int(len(df)),
            "repo_rows": int(len(sub)),
        })
        for r in sub.itertuples():
            raw_rows.append((src_key, str(r.instance_id), str(r.base_commit)))

    missing_allow = sorted(allow_set - matched_allow)
    if missing_allow:
        raise RuntimeError(f"Allowlisted sources missing from {manifest_path}: {missing_allow}")

    # Deduplicate by instance_id while auditing conflicting instance_id -> base_commit mappings
    seen_iid_to_bc: Dict[str, Tuple[str, str]] = {}
    unique_instances: List[Tuple[str, str, str]] = []
    duplicate_iids_skipped = 0
    conflicting_iids: List[dict] = []
    per_source_stats: Dict[str, dict] = {}
    for src_key, iid, bc in raw_rows:
        st = per_source_stats.setdefault(src_key, {
            "raw_rows": 0, "duplicates": 0, "conflicts": 0, "exact_hits": 0, "ancestor_hits": 0, "unmapped": 0,
        })
        st["raw_rows"] += 1
        if not iid or not bc:
            st["unmapped"] += 1
            continue
        if iid in seen_iid_to_bc:
            prev_src, prev_bc = seen_iid_to_bc[iid]
            if prev_bc != bc:
                st["conflicts"] += 1
                conflicting_iids.append({
                    "instance_id": iid,
                    "first_source": prev_src, "first_base_commit": prev_bc,
                    "conflict_source": src_key, "conflict_base_commit": bc,
                })
            else:
                duplicate_iids_skipped += 1
                st["duplicates"] += 1
            continue
        seen_iid_to_bc[iid] = (src_key, bc)
        unique_instances.append((src_key, iid, bc))

    if conflicting_iids:
        raise RuntimeError(
            f"Conflicting instance_id -> base_commit mappings found for {kind}:{repo}: {conflicting_iids[:5]}"
        )

    # Resolve all non-exact base commits via TRUE git commit ancestry
    non_exact_shas = sorted({bc for _, _, bc in unique_instances if bc not in spine_set})
    git_dir = os.path.join(l3b_dir, "repos", f"{repo}.git")
    anc_map = _resolve_nearest_git_ancestors(git_dir, non_exact_shas, spine_set, spine_idx) if non_exact_shas else {}

    counts: Dict[str, int] = {sv: 0 for sv in spine}
    exact_hits = 0
    ancestor_hits = 0
    unmapped = 0
    unmapped_examples: List[dict] = []
    ancestor_hop_dists: List[int] = []

    for src_key, iid, bc in unique_instances:
        st = per_source_stats[src_key]
        if bc in spine_set:
            counts[bc] += 1
            exact_hits += 1
            st["exact_hits"] += 1
        else:
            anc, hop = anc_map.get(bc, (None, None))
            if anc is not None:
                counts[anc] += 1
                ancestor_hits += 1
                st["ancestor_hits"] += 1
                if hop is not None:
                    ancestor_hop_dists.append(int(hop))
            else:
                unmapped += 1
                st["unmapped"] += 1
                if len(unmapped_examples) < 10:
                    unmapped_examples.append({"source": src_key, "instance_id": iid, "base_commit": bc})

    nonzero_counts = {sv: int(counts[sv]) for sv in spine if counts[sv] > 0}
    weights = np.array([float(counts[sv]) for sv in spine], dtype=np.float64)
    nonzero_vers = [sv for sv in spine if counts[sv] >= 1]
    eval_vers = deterministic_stride(nonzero_vers, min(30, len(nonzero_vers)))
    nz_w = weights[weights > 0]

    # Canonical SHA256 fingerprint of the resolved version-to-count map + allowlist + verified manifest sources
    fp_payload = {
        "kind": kind,
        "repo": repo,
        "allowlist": [f"{d}:{s}" for d, s in allowlist],
        "manifest_sha256": manifest_sha256,
        "source_shas": sorted((s["source"], s["sha256"]) for s in manifest_sources),
        "counts": nonzero_counts,
        "exact_hits": int(exact_hits),
        "ancestor_hits": int(ancestor_hits),
        "unmapped_excluded": int(unmapped),
    }
    version_count_map_sha256 = hashlib.sha256(
        json.dumps(fp_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    return {
        "weights": weights,
        "counts": nonzero_counts,
        "eval_vers": eval_vers,
        "allowlist": [f"{d}:{s}" for d, s in allowlist],
        "manifest_sha256": manifest_sha256,
        "version_count_map_sha256": version_count_map_sha256,
        "total_instances_mapped": int(weights.sum()),
        "total_instances": int(weights.sum()),
        "exact_hits": int(exact_hits),
        "ancestor_hits": int(ancestor_hits),
        "unmapped_excluded": int(unmapped),
        "duplicate_iids_skipped": int(duplicate_iids_skipped),
        "conflicting_iids_count": len(conflicting_iids),
        "ancestor_hop_med": float(np.median(ancestor_hop_dists)) if ancestor_hop_dists else 0.0,
        "ancestor_hop_max": int(max(ancestor_hop_dists)) if ancestor_hop_dists else 0,
        "unmapped_examples": unmapped_examples,
        "n_versions_with_instances": len(nonzero_vers),
        "n_spine": len(spine),
        "min_nonzero_w": int(nz_w.min()) if len(nz_w) else 0,
        "med_nonzero_w": float(np.median(nz_w)) if len(nz_w) else 0.0,
        "max_w": int(nz_w.max()) if len(nz_w) else 0,
        "per_source_stats": per_source_stats,
        "manifest_sources": manifest_sources,
        "git_repo_path": git_dir,
    }


def load_w2_full_scope(data_root: str, dim: int = 384) -> dict:
    """Load FULL 4.97M Linux kernel 104-version scope (74 mainline + 26 stable + 4 Android)."""
    l3b_dir = os.path.join(data_root, "l3b")
    emb_dir = os.path.join(data_root, "emb")
    H = np.load(os.path.join(emb_dir, f"w2_full_{dim}_H.npy"))
    x_path = os.path.join(emb_dir, f"w2_full_{dim}_X.npy")
    X = np.load(x_path, mmap_mode="r")
    Q = np.ascontiguousarray(np.load(os.path.join(emb_dir, f"w2_full_{dim}_Q.npy")), dtype=np.float32)

    mainline = open(os.path.join(l3b_dir, "mainline.txt")).read().split()
    stable = open(os.path.join(l3b_dir, "stable.txt")).read().split()
    android = sorted(
        os.path.basename(f)[5:-4]
        for f in glob.glob(os.path.join(l3b_dir, "chunks", "hash_android*.npy"))
    )
    order = mainline + stable + android
    vers = {}
    for v in order:
        hv = np.unique(np.load(os.path.join(l3b_dir, "chunks", f"hash_{v}.npy")))
        pos = np.searchsorted(H, hv)
        assert np.all((pos < len(H)) & (H[np.minimum(pos, len(H) - 1)] == hv)), (
            f"W2 missing hashes in H for version {v}!"
        )
        vers[v] = pos.astype(np.int32)

    validate_scope_coverage("w2", X, order, vers)

    samp = deterministic_stride(mainline, 8) + deterministic_stride(stable, 2) + deterministic_stride(android, 2)
    return {
        "name": "w2",
        "kind": "w2",
        "repo": "linux_full",
        "dim": dim,
        "X": X,
        "x_npy_path": x_path,
        "Q": Q[:500].copy(),
        "order": order,
        "vers": vers,
        "samp": samp,
    }


def load_w3_longeval_scope(data_root: str, dim: int = 384) -> dict:
    """Load CLEF LongEval-Web 2025 (W3) 15 monthly snapshots + real per-month queries.
    Verifies registered embedded corpus H (identical across 384-d and 1024-d) and persists per-month drop counts."""
    w3_dir = os.path.join(data_root, "w3")
    H = np.load(os.path.join(w3_dir, f"w3_{dim}_H.npy"))
    x_path = os.path.join(w3_dir, f"w3_{dim}_X.npy")
    X = np.load(x_path, mmap_mode="r")
    assert len(H) == len(X), f"W3 H/X length mismatch: {len(H)} != {len(X)}"
    h_sha256 = hashlib.sha256(np.ascontiguousarray(H).tobytes()).hexdigest()
    # Cross-check against sibling dimension's H if present (registered embedded corpus must match identically!)
    other_dim = 1024 if dim == 384 else 384
    other_h_path = os.path.join(w3_dir, f"w3_{other_dim}_H.npy")
    if os.path.exists(other_h_path):
        H_other = np.load(other_h_path)
        assert np.array_equal(H, H_other), f"W3 embedded corpus H mismatch between {dim}-d and {other_dim}-d!"
        del H_other

    Q_by_month = pickle.load(open(os.path.join(w3_dir, f"w3_{dim}_Q_by_month.pkl"), "rb"))
    months = sorted(Q_by_month.keys())
    assert len(months) == 15, f"W3 must have 15 registered months, got {len(months)}: {months}"
    vers = {}
    n_unembedded_dropped = 0
    per_month_coverage = {}
    for m in months:
        mh = np.unique(np.fromfile(os.path.join(w3_dir, f"month_{m}.u64"), dtype=np.uint64))
        pos = np.searchsorted(H, mh)
        ok = (pos < len(H)) & (H[np.minimum(pos, len(H) - 1)] == mh)
        n_drop = int((~ok).sum())
        n_kept = int(ok.sum())
        n_unembedded_dropped += n_drop
        per_month_coverage[m] = {
            "raw_ids": int(len(mh)),
            "kept_embedded_ids": n_kept,
            "dropped_unembedded_ids": n_drop,
        }
        vers[m] = np.sort(pos[ok].astype(np.int32))

    validate_scope_coverage("w3", X, months, vers)

    Q_pool = np.ascontiguousarray(np.vstack([Q_by_month[m][:40] for m in months])[:500], dtype=np.float32)
    return {
        "name": "w3",
        "kind": "w3",
        "repo": "longeval_web",
        "dim": dim,
        "X": X,
        "x_npy_path": x_path,
        "Q": Q_pool,
        "Q_by_month": Q_by_month,
        "order": months,
        "vers": vers,
        "samp": list(months),
        "embedded_corpus_H_sha256": h_sha256,
        "n_unembedded_dropped": int(n_unembedded_dropped),
        "per_month_coverage": per_month_coverage,
    }
