#!/usr/bin/env python3
"""Layout algorithms: decomposition of a history into a spine and branches, union-size matrices, Min-Max and query-weighted
dynamic programs, and the baselines equal-count epochs and share threshold.
"""
from __future__ import annotations
import math
import re
import time
from typing import Dict, List, Tuple, Optional
import numpy as np


def is_spine_version(scope_name: str, v: str) -> bool:
    """Identify mainline/spine versions vs short-lived off-spine branches."""
    if '|' in v:
        return False  # W1a agent rollout commits (base|rN|step)
    if scope_name == 'w2':
        # Mainline releases are X.Y (e.g., 3.0..6.12); stable X.Y.Z and android* are branches
        return v.count('.') == 1 and not v.startswith('android')
    return True


def decompose_dag(scope_name: str, order: List[str], vers: Dict[str, np.ndarray]):
    """Split version list into ordered spine versions and attached off-spine branches.

    Returns:
      spine: list of spine version names (in order)
      branches_of: dict spine_v -> list of branch version names attached to spine_v
      branch_parent: dict branch_v -> spine_v (nearest preceding spine ancestor / base)
    """
    spine: List[str] = []
    spine_set: set[str] = set()
    branches_of: Dict[str, List[str]] = {}
    branch_parent: Dict[str, str] = {}

    for v in order:
        if is_spine_version(scope_name, v):
            spine.append(v)
            spine_set.add(v)
            branches_of[v] = []

    if not spine:
        spine = list(order)
        spine_set = set(spine)
        branches_of = {v: [] for v in spine}

    # Map each non-spine version to its base spine version
    last_spine = spine[0]
    spine_by_prefix = {}
    for sv in spine:
        spine_by_prefix[sv] = sv
    for v in order:
        if v in spine_set:
            last_spine = v
            continue
        parent = None
        if '|' in v:
            base = v.split('|', 1)[0]
            if base in spine_set:
                parent = base
        elif scope_name == 'w2':
            if v.startswith('android'):
                # Match major.minor in android12-5.10 / android15-6.6 etc.
                m = re.search(r'(\d+\.\d+)', v)
                if m and m.group(1) in spine_set:
                    parent = m.group(1)
            elif v.count('.') >= 2:
                mm = '.'.join(v.split('.')[:2])
                if mm in spine_set:
                    parent = mm
        if parent is None:
            parent = last_spine
        branches_of[parent].append(v)
        branch_parent[v] = parent

    return spine, branches_of, branch_parent


def compute_union_matrix(spine_sets: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact |U(l..r)| and min_{l<=i<=r} |C_i| for all 0 <= l <= r < n.

    Uses last-seen timestamps + difference arrays in O(n^2 + sum|C_i|) time.
    """
    n = len(spine_sets)
    U = np.zeros((n, n), dtype=np.int64)
    M = np.zeros((n, n), dtype=np.int64)
    sizes = np.array([len(s) for s in spine_sets], dtype=np.int64)

    # Map chunk IDs densely to 0..U_total-1 for fast array indexing
    last_seen: Dict[int, int] = {}
    prev_col = np.zeros(n, dtype=np.int64)
    diff = np.zeros(n + 1, dtype=np.int64)

    for r in range(n):
        diff[: r + 2] = 0
        arr = spine_sets[r]
        # For each chunk x in C_r, it is newly added to U(l..r) iff l > last_seen[x]
        for x in arr.tolist():
            p = last_seen.get(x, -1)
            diff[p + 1] += 1
            diff[r + 1] -= 1
            last_seen[x] = r
        inc = np.cumsum(diff[: r + 1])
        cur_col = prev_col[: r + 1] + inc
        U[: r + 1, r] = cur_col
        prev_col[: r + 1] = cur_col

        # Running min size ending at r
        cur_min = sizes[r]
        M[r, r] = cur_min
        for l in range(r - 1, -1, -1):
            if sizes[l] < cur_min:
                cur_min = sizes[l]
            M[l, r] = cur_min

    return U, M


def _exact_dp_min_nodes(U: np.ndarray, M: np.ndarray, s_star: float) -> Tuple[int, List[Tuple[int, int]]]:
    """Exact 1-D DP minimizing sum_k |U(S_k)| subject to min_{i in S_k} |C_i| / |U(S_k)| >= s_star."""
    n = U.shape[0]
    INF = 10**18
    dp = np.full(n + 1, INF, dtype=np.int64)
    parent = np.full(n + 1, -1, dtype=np.int32)
    dp[0] = 0
    eps = 1e-12

    for r in range(n):
        u_col = U[: r + 1, r]
        m_col = M[: r + 1, r]
        sh = m_col.astype(np.float64) / np.maximum(u_col.astype(np.float64), 1.0)
        valid = (sh + eps) >= s_star
        valid[r] = True
        cand = np.where(valid, dp[: r + 1] + u_col, INF)
        best_l = int(np.argmin(cand))
        dp[r + 1] = int(cand[best_l])
        parent[r + 1] = best_l

    segs = []
    cur = n
    while cur > 0:
        l = int(parent[cur])
        segs.append((l, cur - 1))
        cur = l
    segs.reverse()
    return int(dp[n]), segs


def solve_minmax(U: np.ndarray, M: np.ndarray, C_max: int, iters: int = 18) -> dict:
    """Exact Min-Max Share-Optimal segmentation via binary search over discrete candidate shares {M[l,r]/U[l,r]}."""
    t0 = time.perf_counter()
    n = U.shape[0]
    if int(U[0, n - 1]) > C_max:
        return {
            's_star': float(M[0, n - 1]) / max(1, int(U[0, n - 1])),
            'total_nodes': int(U[0, n - 1]),
            'segs': [(0, n - 1)],
            'solver_ms': (time.perf_counter() - t0) * 1e3,
        }

    nodes1, segs1 = _exact_dp_min_nodes(U, M, 1.0)
    if nodes1 <= C_max:
        return {
            's_star': 1.0,
            'total_nodes': nodes1,
            'segs': segs1,
            'solver_ms': (time.perf_counter() - t0) * 1e3,
        }

    s0 = float(M[0, n - 1]) / max(1, int(U[0, n - 1]))
    tri = np.triu_indices(n)
    raw = M[tri].astype(np.float64) / np.maximum(U[tri].astype(np.float64), 1.0)
    raw = np.sort(raw[raw >= s0 - 1e-12])
    cands = [float(raw[0])]
    for x in raw[1:].tolist():
        if x - cands[-1] > 1e-12:
            cands.append(float(x))

    lo, hi = 0, len(cands) - 1
    best_nodes = int(U[0, n - 1])
    best_segs = [(0, n - 1)]

    while lo <= hi:
        mid = (lo + hi) // 2
        nodes, segs = _exact_dp_min_nodes(U, M, cands[mid])
        if nodes <= C_max:
            best_nodes = nodes
            best_segs = segs
            lo = mid + 1
        else:
            hi = mid - 1

    actual_min_share = min(float(M[l, r]) / max(1, int(U[l, r])) for l, r in best_segs)
    return {
        's_star': round(actual_min_share, 6),
        'total_nodes': int(best_nodes),
        'segs': best_segs,
        'solver_ms': (time.perf_counter() - t0) * 1e3,
    }


def compute_span_costs(U: np.ndarray, sizes: np.ndarray, weights: np.ndarray, alpha: float = 0.85) -> np.ndarray:
    """Compute C_cost[l, r] = sum_{i=l}^r w_i * (U[l, r] / sizes[i])^alpha in O(n^2) using prefix sums."""
    n = len(sizes)
    # Note: sum_{i=l}^r w_i * (U[l,r]/sizes[i])^alpha = U[l,r]^alpha * sum_{i=l}^r (w_i * sizes[i]^(-alpha))
    term = weights.astype(np.float64) * np.power(np.maximum(sizes.astype(np.float64), 1.0), -alpha)
    pref = np.concatenate(([0.0], np.cumsum(term)))
    # span_sum[l, r] = pref[r+1] - pref[l]
    span_sum = pref[1:][None, :] - pref[:-1][:, None]
    # Only upper triangle l <= r is used
    U_f = np.maximum(U.astype(np.float64), 1.0)
    cost = np.power(U_f, alpha) * np.triu(span_sum)
    return cost


def _dp_lagrangian(U: np.ndarray, cost: np.ndarray, lam: float) -> Tuple[float, int, List[Tuple[int, int]]]:
    """Exact 1-D DP minimizing sum_k (cost[l, r] + lam * U[l, r])."""
    n = U.shape[0]
    dp = np.full(n + 1, np.inf, dtype=np.float64)
    nodes_dp = np.zeros(n + 1, dtype=np.int64)
    parent = np.full(n + 1, -1, dtype=np.int32)
    dp[0] = 0.0
    for r in range(n):
        c_col = cost[: r + 1, r] + lam * U[: r + 1, r]
        cand = dp[: r + 1] + c_col
        best_l = int(np.argmin(cand))
        dp[r + 1] = float(cand[best_l])
        nodes_dp[r + 1] = int(nodes_dp[best_l] + U[best_l, r])
        parent[r + 1] = best_l
    segs = []
    cur = n
    while cur > 0:
        l = int(parent[cur])
        segs.append((l, cur - 1))
        cur = l
    segs.reverse()
    total_cost = sum(float(cost[l, r]) for l, r in segs)
    return total_cost, int(nodes_dp[n]), segs


def solve_weighted_dp(U: np.ndarray, sizes: np.ndarray, weights: np.ndarray, C_max: int,
                      alpha: float = 0.85, iters: int = 24) -> dict:
    """Lagrangian relaxation 1-D DP minimizing weighted expected latency subject to total nodes <= C_max."""
    t0 = time.perf_counter()
    n = U.shape[0]
    cost = compute_span_costs(U, sizes, weights, alpha)

    c0, n0, s0 = _dp_lagrangian(U, cost, 0.0)
    if n0 <= C_max:
        return {
            'lambda': 0.0, 'expected_cost': c0, 'total_nodes': n0, 'segs': s0,
            'solver_ms': (time.perf_counter() - t0) * 1e3,
        }

    # Find upper lambda where total_nodes <= C_max
    hi = 1e-6
    best_c, best_n, best_s, best_lam = float(cost[0, n - 1]), int(U[0, n - 1]), [(0, n - 1)], 1e18
    for _ in range(40):
        c_, n_, s_ = _dp_lagrangian(U, cost, hi)
        if n_ <= C_max:
            best_c, best_n, best_s, best_lam = c_, n_, s_, hi
            break
        hi *= 4.0

    lo = 0.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        c_, n_, s_ = _dp_lagrangian(U, cost, mid)
        if n_ <= C_max:
            if c_ < best_c or (c_ == best_c and n_ < best_n):
                best_c, best_n, best_s, best_lam = c_, n_, s_, mid
            hi = mid
        else:
            lo = mid

    return {
        'lambda': best_lam,
        'expected_cost': best_c,
        'total_nodes': int(best_n),
        'segs': best_s,
        'solver_ms': (time.perf_counter() - t0) * 1e3,
    }


def build_twotier_meta(seg_spine_names: List[str],
                       seg_branches: Dict[str, List[str]],
                       vers: Dict[str, np.ndarray],
                       seg_gids: np.ndarray) -> dict:
    """Build Two-Tier Interval + Branch-Delta Membership tables for one segment.

    seg_gids: local_id -> global_id array (as returned by B.graph_of(ix)[1]).
    Returns C-ready numpy arrays + exact byte counts.
    """
    n = len(seg_gids)
    gid_to_lid = {int(g): i for i, g in enumerate(seg_gids.tolist())}
    L = len(seg_spine_names)

    # Track per-local-id presence intervals across spine versions 0..L-1
    # Maintain open interval start or -1, and list of closed intervals
    open_start = np.full(n, -1, dtype=np.int32)
    intervals: List[List[Tuple[int, int]]] = [[] for _ in range(n)]

    spine_lid_sets: Dict[str, set[int]] = {}
    for idx, sv in enumerate(seg_spine_names):
        lids = [gid_to_lid[int(g)] for g in vers[sv].tolist() if int(g) in gid_to_lid]
        lset = set(lids)
        spine_lid_sets[sv] = lset
        # Close intervals for nodes not in idx that were open
        # Fast path: track active set
        if idx == 0:
            active = lset
            for u in active:
                open_start[u] = 0
        else:
            departed = active - lset
            arrived = lset - active
            for u in departed:
                intervals[u].append((int(open_start[u]), idx))
                open_start[u] = -1
            for u in arrived:
                open_start[u] = idx
            active = lset
    for u in range(n):
        if open_start[u] >= 0:
            intervals[u].append((int(open_start[u]), L))

    birth = np.full(n, L, dtype=np.int32)
    death = np.full(n, L, dtype=np.int32)
    ov_off = [0]
    ov_b: List[int] = []
    ov_d: List[int] = []
    n_multi = 0
    for u in range(n):
        ivs = intervals[u]
        if len(ivs) == 1:
            birth[u] = ivs[0][0]
            death[u] = ivs[0][1]
        elif len(ivs) > 1:
            n_multi += 1
            birth[u] = -(len(ov_off))  # -(idx + 1)
            death[u] = 0
            for b_, d_ in ivs:
                ov_b.append(b_)
                ov_d.append(d_)
            ov_off.append(len(ov_b))
        # len(ivs) == 0 -> branch-only node; birth=L, death=L -> never passes spine check, passes via branch add_lids

    ov_off_arr = np.asarray(ov_off, dtype=np.int32)
    ov_b_arr = np.asarray(ov_b, dtype=np.int32)
    ov_d_arr = np.asarray(ov_d, dtype=np.int32)

    # Branch deltas relative to base spine version
    branch_deltas: Dict[str, Tuple[int, np.ndarray, np.ndarray]] = {}
    branch_delta_bytes = 0
    for idx, sv in enumerate(seg_spine_names):
        base_set = spine_lid_sets[sv]
        for bv in seg_branches.get(sv, []):
            bset = {gid_to_lid[int(g)] for g in vers[bv].tolist() if int(g) in gid_to_lid}
            adds = np.asarray(sorted(bset - base_set), dtype=np.int32)
            rems = np.asarray(sorted(base_set - bset), dtype=np.int32)
            branch_deltas[bv] = (idx, adds, rems)
            # 4 B per add/rem lid + 12 B header per branch
            branch_delta_bytes += 12 + 4 * (len(adds) + len(rems))

    spine_iv_bytes = 8 * n + 4 * len(ov_off_arr) + 8 * len(ov_b_arr)
    total_meta_bytes = spine_iv_bytes + branch_delta_bytes
    n_vers_in_seg = L + sum(len(seg_branches.get(sv, [])) for sv in seg_spine_names)
    dense_bitmap_bytes = n_vers_in_seg * ((n + 63) // 64) * 8

    return {
        'birth': birth,
        'death': death,
        'ov_off': ov_off_arr,
        'ov_b': ov_b_arr,
        'ov_d': ov_d_arr,
        'spine_idx': {sv: i for i, sv in enumerate(seg_spine_names)},
        'branch_deltas': branch_deltas,
        'n_nodes': n,
        'n_multi_interval_nodes': n_multi,
        'n_versions': n_vers_in_seg,
        'spine_iv_bytes': int(spine_iv_bytes),
        'branch_delta_bytes': int(branch_delta_bytes),
        'total_meta_bytes': int(total_meta_bytes),
        'dense_bitmap_bytes': int(dense_bitmap_bytes),
    }


def estimate_twotier_meta_bytes(spine: List[str],
                                branches_of: Dict[str, List[str]],
                                vers: Dict[str, np.ndarray],
                                seg_spans: List[Tuple[int, int]]) -> int:
    """Exact total two-tier metadata bytes across all segments (without needing HNSW graph build)."""
    total = 0
    for l, r in seg_spans:
        seg_spine = spine[l : r + 1]
        # Build union of spine + attached branches
        all_arrs = [vers[sv] for sv in seg_spine]
        for sv in seg_spine:
            for bv in branches_of.get(sv, []):
                all_arrs.append(vers[bv])
        u = np.unique(np.concatenate(all_arrs)).astype(np.int32)
        meta = build_twotier_meta(seg_spine, branches_of, vers, u)
        total += meta['total_meta_bytes']
    return int(total)


class OnlineBudgetSeg:
    """Online Espalier segment manager: streaming commit, branch, promote, and minimum-penalty coalesce."""

    def __init__(self, C_max_ratio: float, s_cut: float, alpha: float = 0.85):
        self.C_max_ratio = C_max_ratio  # max sum(|U(S_k)|) / |global_union|
        self.s_cut = s_cut
        self.alpha = alpha
        self.global_union: set[int] = set()
        # Each segment: {'vers': [v], 'union': set[int], 'min_size': int, 'sizes': [int], 'is_branch_seg': bool}
        self.segs: List[dict] = []
        self.ver_to_seg: Dict[str, int] = {}
        self.n_cuts = 0
        self.n_promotions = 0
        self.n_coalesces = 0
        self.peak_node_ratio = 1.0

    def _seg_cost(self, u_size: int, sizes: List[int]) -> float:
        return sum((u_size / max(1, sz)) ** self.alpha for sz in sizes)

    def _total_seg_nodes(self) -> int:
        return sum(len(s['union']) for s in self.segs)

    def _enforce_budget(self):
        """Coalesce lowest-penalty adjacent spine segment pair until total_nodes <= C_max_ratio * |global_union|."""
        if not self.global_union:
            return
        cap = self.C_max_ratio * len(self.global_union)
        while len(self.segs) > 1 and self._total_seg_nodes() > cap:
            best_idx = -1
            best_pen = float('inf')
            best_merged = None
            for i in range(len(self.segs) - 1):
                s1, s2 = self.segs[i], self.segs[i + 1]
                # Only coalesce adjacent spine segments (or any two if only 2 left)
                if (s1['is_branch_seg'] or s2['is_branch_seg']) and len(self.segs) > 2:
                    continue
                u_m = s1['union'] | s2['union']
                saved = (len(s1['union']) + len(s2['union'])) - len(u_m)
                if saved <= 0:
                    continue
                c_old = self._seg_cost(len(s1['union']), s1['sizes']) + self._seg_cost(len(s2['union']), s2['sizes'])
                c_new = self._seg_cost(len(u_m), s1['sizes'] + s2['sizes'])
                pen = (c_new - c_old) / saved
                if pen < best_pen:
                    best_pen = pen
                    best_idx = i
                    best_merged = u_m
            if best_idx < 0:
                # Fallback 1: merge pair with positive overlap
                for i in range(len(self.segs) - 1):
                    u_m = self.segs[i]['union'] | self.segs[i + 1]['union']
                    saved = (len(self.segs[i]['union']) + len(self.segs[i + 1]['union'])) - len(u_m)
                    if saved > 0:
                        best_idx, best_merged = i, u_m
                        break
            if best_idx < 0:
                # Fallback 2 (guarantees hard cap on arbitrary disjoint streams like A,B,A,B,...):
                # merge the adjacent pair with smallest merged union size until len(segs)==1 or <= cap.
                best_u_len = float('inf')
                for i in range(len(self.segs) - 1):
                    u_m = self.segs[i]['union'] | self.segs[i + 1]['union']
                    if len(u_m) < best_u_len:
                        best_u_len = len(u_m)
                        best_idx = i
                        best_merged = u_m
                if best_idx < 0:
                    break
            s1 = self.segs[best_idx]
            s2 = self.segs[best_idx + 1]
            merged = {
                'vers': s1['vers'] + s2['vers'],
                'union': best_merged,
                'min_size': min(s1['min_size'], s2['min_size']),
                'sizes': s1['sizes'] + s2['sizes'],
                'is_branch_seg': s1['is_branch_seg'] and s2['is_branch_seg'],
            }
            self.segs[best_idx : best_idx + 2] = [merged]
            # Re-index ver_to_seg
            self.ver_to_seg = {v: idx for idx, sg in enumerate(self.segs) for v in sg['vers']}
            self.n_coalesces += 1

        if self.global_union:
            self.peak_node_ratio = max(self.peak_node_ratio, self._total_seg_nodes() / len(self.global_union))

    def append_spine(self, v: str, chunks: np.ndarray):
        cset = set(chunks.tolist())
        sz = len(cset)
        self.global_union |= cset
        if not self.segs or self.segs[-1]['is_branch_seg']:
            self.segs.append({'vers': [v], 'union': set(cset), 'min_size': sz, 'sizes': [sz], 'is_branch_seg': False})
            self.ver_to_seg[v] = len(self.segs) - 1
            self._enforce_budget()
            return
        tail = self.segs[-1]
        cand_u = tail['union'] | cset
        cand_min = min(tail['min_size'], sz)
        # Hysteresis: when near budget cap after coalescing, require tail to hold >=2 versions
        # (or severe share drop) before cutting again to prevent micro-commit thrashing.
        near_cap = (self._total_seg_nodes() > 0.92 * self.C_max_ratio * max(1, len(self.global_union)))
        min_tail_vers = 3 if (near_cap and self.n_coalesces > 0) else 1
        eff_cut = (self.s_cut * 0.90) if (near_cap and self.n_coalesces > 0) else self.s_cut
        if cand_min / max(1, len(cand_u)) < eff_cut and len(tail['vers']) >= min_tail_vers:
            # Cut new tail segment (symmetric min-share violated)
            self.segs.append({'vers': [v], 'union': set(cset), 'min_size': sz, 'sizes': [sz], 'is_branch_seg': False})
            self.ver_to_seg[v] = len(self.segs) - 1
            self.n_cuts += 1
        else:
            tail['vers'].append(v)
            tail['union'] = cand_u
            tail['min_size'] = cand_min
            tail['sizes'].append(sz)
            self.ver_to_seg[v] = len(self.segs) - 1
        self._enforce_budget()

    def add_branch(self, v: str, parent_v: str, chunks: np.ndarray):
        cset = set(chunks.tolist())
        sz = len(cset)
        self.global_union |= cset
        pidx = self.ver_to_seg.get(parent_v, len(self.segs) - 1)
        pseg = self.segs[pidx]
        cand_u = pseg['union'] | cset
        cand_min = min(pseg['min_size'], sz)
        if cand_min / max(1, len(cand_u)) < self.s_cut * 0.85:
            # Diverging branch -> promote to its own segment
            self.segs.append({'vers': [v], 'union': set(cset), 'min_size': sz, 'sizes': [sz], 'is_branch_seg': True})
            self.ver_to_seg[v] = len(self.segs) - 1
            self.n_promotions += 1
        else:
            pseg['vers'].append(v)
            pseg['union'] = cand_u
            pseg['min_size'] = cand_min
            pseg['sizes'].append(sz)
            self.ver_to_seg[v] = pidx
        self._enforce_budget()
