"""Online maintenance of the segments: tails, branch overlays, merges and the memory bound.

The manager holds one native graph and one native visibility structure per segment and a routing table over all live versions.
Every graph refers to the shared vector matrix `X` by vector id. The memory of all structures is measured as allocated bytes and
kept within (1 + beta) times the memory of one HNSW graph over the vectors of the live versions.
"""
from __future__ import annotations
import ctypes
import hashlib
import math
import sys
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from . import core
from .core import c_f, c_i32
from .reclaim import active_after_delete, prune_reserve, prune_retired
from .restructure import (_layout, _publish, fund_tail_cut, merge_overlap, merge_planned, rebalance_local,
                          split_with_reuse)

M = 16
EF_CONSTRUCTION = 128
LEVEL_SEED = 100          # seed of the deterministic HNSW levels in the native core
REPAIR_PERIOD = 8         # spine commits between two attempts to split a drifted segment


def level_bounds(ids: np.ndarray, m: int = M, seed: int = LEVEL_SEED) -> Tuple[int, int, int]:
    """Bounds on the HNSW levels of `ids`, whose levels depend only on the id and the seed.

    Returns a lower and an upper bound on the sum of the levels, and an upper bound on the number of upper-layer links.
    The first two differ only by a safety margin for the rounding of log.
    """
    if len(ids) == 0:
        return 0, 0, 0
    with np.errstate(over="ignore"):
        z = ids.astype(np.uint64) + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    u = ((z >> np.uint64(11)) + np.uint64(1)).astype(np.float64) / float((1 << 53) + 1)
    val = -np.log(u) / math.log(float(m))
    low = np.floor(np.maximum(0.0, val - 1e-12)).astype(np.int64)
    high = np.floor(val + 1e-12).astype(np.int64)
    links = 0
    top = int(high.max())
    if top > 0:
        at_least = np.cumsum(np.bincount(high, minlength=top + 1)[::-1])[::-1]
        links = sum(int(k) * min(m, int(k) - 1) for k in at_least[1:] if k > 1)
    return int(low.sum()), int(high.sum()), links


def replacement_state_bound(versions: List[str], n_global: int) -> int:
    """Upper bound on the Python state that a replacement segment and its routing table allocate."""
    n_global, n = max(0, int(n_global)), len(versions)
    table = sys.getsizeof(dict.fromkeys(range(n_global + 1), 0))
    slots = sys.getsizeof(dict.fromkeys(range(n + 1), 0))
    names = sys.getsizeof(list(range(n + 1)))
    number = sys.getsizeof(10 ** 6)
    return int(4 * table + 4 * slots + 6 * names + n * (sys.getsizeof([]) + 8) + 2 * n_global * number + 3 * n * number)


def _container_bytes(obj, seen: Optional[set] = None) -> int:
    """Size of a Python container with its keys and values. Objects in `seen` are not counted again."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    size = int(sys.getsizeof(obj))
    if isinstance(obj, dict):
        size += sum(_container_bytes(k, seen) + _container_bytes(v, seen) for k, v in obj.items())
    elif isinstance(obj, (list, tuple, set)):
        size += sum(_container_bytes(x, seen) for x in obj)
    return size


class Manager:
    """Segments of one history under a memory bound of (1 + beta) times a single graph over the live vectors.

    share_target: share below which a commit tries to free memory for a new tail and a segment is worth repairing.
    alpha: exponent of the cost model, in which a search costs (1 / share) ** alpha.

    A segment is a dict:
      vers, spine, branches  its versions, its spine versions in order, and the branch versions per spine version
      union                  sorted ids of the vectors in its graph
      sizes, min_size        number of vectors of each version in `vers`, and the smallest of them
      gp, meta, dirty        native graph, visibility structure, and whether the visibility is stale
    """

    def __init__(self, X: np.ndarray, beta: float = 0.20, share_target: float = 0.72, alpha: float = 0.85, threads: int = 1):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.dim = int(self.X.shape[1])
        self.elem_bytes = 4
        self.beta = float(beta)
        self.share_target = float(share_target)
        self.alpha = float(alpha)
        self.threads = int(threads)
        self.L = core.lib()

        self.vers_data: Dict[str, np.ndarray] = {}      # version -> sorted vector ids
        self.ver_to_seg: Dict[str, int] = {}
        self.segs: List[dict] = []
        self.routing_tbl: Optional[dict] = None
        self.routing_dirty = True
        self.branch_reg = self.L.espalier_branch_reg_create()
        self.branch_ids: Dict[str, int] = {}
        self._next_branch_id = 1

        self._retained: Optional[np.ndarray] = None     # vectors held by some graph
        self._active: Optional[np.ndarray] = None       # vectors of some live version
        self._bounds: Dict[Tuple[int, str], Tuple[int, int]] = {}
        self._union_bytes: Dict[Tuple[int, str], int] = {}
        self._graph_bytes_per_node = 152.0              # running mean, used to estimate the bytes a deletion frees

        self.n_spine_commits = 0
        self.n_branch_deletes = 0
        self.max_release_bytes = 0
        self.restructured_nodes = 0
        self.stats = dict(tails=0, merges=0, splits=0, repairs=0, rebuilds=0, reclaimed_nodes=0)

    # ---------------------------------------------------------------- lifecycle of the native objects
    def close(self):
        for sg in self.segs:
            self._free_seg(sg)
        self.segs.clear()
        self._invalidate_unions()
        if self.routing_tbl:
            core.free_routing_table(self.routing_tbl)
            self.routing_tbl = None
        if self.branch_reg:
            self.L.espalier_branch_reg_free(self.branch_reg)
            self.branch_reg = None

    def _free_seg(self, sg: dict):
        if sg.get("gp"):
            self.L.espalier_graph_free(sg["gp"])
            sg["gp"] = None
        if sg.get("meta"):
            core.free_meta(sg["meta"])
            sg["meta"] = None

    # ---------------------------------------------------------------- vector sets
    def _invalidate_unions(self):
        self._retained = self._active = None

    def _invalidate_retained(self):
        self._retained = None

    def _activated(self, ids: np.ndarray):
        if self._active is not None:
            self._active = np.union1d(self._active, ids)
        self._retained = None

    @staticmethod
    def _union(parts: List[np.ndarray]) -> np.ndarray:
        parts = [p for p in parts if len(p)]
        if not parts:
            return np.empty(0, dtype=np.int32)
        return parts[0] if len(parts) == 1 else np.unique(np.concatenate(parts)).astype(np.int32)

    def retained_union(self, extra: Iterable[np.ndarray] = ()) -> np.ndarray:
        """Sorted ids of all vectors held by a graph, including dead nodes that are not reclaimed yet."""
        if extra:
            return self._union([sg["union"] for sg in self.segs] + list(extra))
        if self._retained is None:
            self._retained = self._union([sg["union"] for sg in self.segs])
        return self._retained

    def active_union(self, extra: Iterable[np.ndarray] = ()) -> np.ndarray:
        """Sorted ids of all vectors that a live version holds."""
        if self._active is None:
            self._active = self._union([self.vers_data[v] for v in self.ver_to_seg])
        return self._union([self._active, *extra]) if extra else self._active

    # ---------------------------------------------------------------- memory
    def _graph_bytes_bounds(self, ids: np.ndarray) -> Tuple[int, int]:
        """Lower and upper bound on the bytes of a graph over `ids`, without building it."""
        n = int(len(ids))
        fixed = int(self.L.espalier_graph_sizeof())
        if n == 0:
            return fixed + 8, fixed + 8
        key = self._key(ids)
        if key not in self._bounds:
            low, high, links = level_bounds(ids)
            base = n * (4 * (2 * M + 1) + 9) + (n + 1) * 4 + fixed
            self._bounds[key] = base + (low + 1) * 4, base + (high + 1) * 4 + links * 4
        return self._bounds[key]

    def _graph_bytes_ub(self, ids: np.ndarray) -> int:
        return self._graph_bytes_bounds(ids)[1]

    @staticmethod
    def _key(ids: np.ndarray) -> Tuple[int, str]:
        return len(ids), hashlib.sha256(np.ascontiguousarray(ids, dtype=np.int32).tobytes()).hexdigest()

    def _bound_from(self, union_bytes: int) -> int:
        return core.scale_bytes(1.0 + self.beta, union_bytes)

    def _bound_range(self, ids: np.ndarray) -> Tuple[int, int]:
        """Lower and upper bound on the memory bound when the live vectors are `ids`."""
        vectors = len(ids) * self.dim * self.elem_bytes
        low, high = self._graph_bytes_bounds(ids) if len(ids) else (0, 0)
        return self._bound_from(vectors + low), self._bound_from(vectors + high)

    def _cap_bytes(self) -> int:
        """The memory bound. It is computed from the lower bound of the reference graph and therefore never too high."""
        return self._bound_range(self.active_union())[0]

    def union_graph_bytes(self, ids: np.ndarray) -> int:
        """Bytes of one graph over `ids` with its vectors, measured by building it once per vector set."""
        if len(ids) == 0:
            return 0
        key = self._key(ids)
        if key not in self._union_bytes:
            gp, _ = core.build_graph(self.X, ids, M, EF_CONSTRUCTION, self.threads)
            try:
                self._union_bytes[key] = core.account_memory(len(ids), self.dim, self.elem_bytes, [gp], [0])["total_bytes"]
            finally:
                self.L.espalier_graph_free(gp)
        return self._union_bytes[key]

    def state_bytes(self, extra_unions: Iterable[np.ndarray] = (), extra_state: Iterable = ()) -> int:
        """Bytes of the manager's own state: branch registry, vector id arrays, and Python containers."""
        size = int(self.L.espalier_branch_reg_bytes(self.branch_reg))
        size += sum(int(sg["union"].nbytes) for sg in self.segs) + sum(int(u.nbytes) for u in extra_unions)
        seen: set = set()
        size += _container_bytes(self.ver_to_seg, seen) + _container_bytes(self.branch_ids, seen)
        for sg in self.segs:
            size += sum(_container_bytes(sg[k], seen) for k in ("vers", "spine", "branches", "sizes"))
            if sg.get("meta"):
                size += _container_bytes(sg["meta"]["slot_map"], seen)
        if self.routing_tbl is not None:
            size += _container_bytes(self.routing_tbl["ver_to_vid"], seen)
        return size + sum(_container_bytes(obj, seen) for obj in extra_state)

    def memory(self, extra_graphs: Iterable[int] = (), extra_vis: Iterable[int] = (),
               extra_unions: Iterable[np.ndarray] = (), extra_routing: int = 0, extra_vis_overlap: int = 0,
               extra_state: Iterable = ()) -> dict:
        """Allocated bytes per component. The extra arguments add structures that are prepared but not published."""
        graphs = [sg["gp"] for sg in self.segs if sg.get("gp")] + list(extra_graphs)
        vis = [int(sg["meta"]["total_meta_bytes"]) if sg.get("meta") else 0 for sg in self.segs if sg.get("gp")]
        vis += list(extra_vis)
        if extra_vis_overlap:
            if vis:
                vis[0] += int(extra_vis_overlap)
            else:
                graphs.append(None)
                vis.append(int(extra_vis_overlap))
        routing = (int(self.routing_tbl["routing_bytes"]) if self.routing_tbl is not None else 0) + int(extra_routing)
        return core.account_memory(len(self.retained_union(extra_unions)), self.dim, self.elem_bytes, graphs, vis,
                                   routing_bytes=routing, extra_state_bytes=self.state_bytes(extra_unions, extra_state))

    def _replacement_state_ub(self, versions: List[str], n_global: Optional[int] = None) -> int:
        return replacement_state_bound(versions, len(self.ver_to_seg) if n_global is None else n_global)

    def _seg_cost(self, union_size: int, sizes: List[int]) -> float:
        """Modeled search cost of all versions of a segment. A dedicated graph costs 1 per version."""
        return sum((union_size / max(1, n)) ** self.alpha for n in sizes)

    # ---------------------------------------------------------------- segments
    def _build_new_seg(self, versions: List[str], spine: List[str], branches: Dict[str, List[str]],
                       union: np.ndarray, sizes: List[int]) -> dict:
        ids = np.ascontiguousarray(np.unique(union), dtype=np.int32)
        gp, gids = core.build_graph(self.X, ids, M, EF_CONSTRUCTION, self.threads)
        self._graph_bytes_per_node = 0.5 * self._graph_bytes_per_node + 0.5 * core.graph_memory(gp) / len(ids)
        branches = {k: list(v) for k, v in branches.items()}
        return dict(vers=list(versions), spine=list(spine), branches=branches, union=ids, sizes=list(sizes),
                    min_size=min(sizes), gp=gp, dirty=False,
                    meta=core.build_visibility(spine, branches, self.vers_data, gids))

    def sync(self):
        """Publish fresh visibility for stale segments, and a fresh routing table if any segment changed."""
        changed = False
        for sg in self.segs:
            if sg["dirty"] or sg["meta"] is None:
                old, sg["meta"] = sg["meta"], core.build_visibility(sg["spine"], sg["branches"], self.vers_data,
                                                                    core.graph_ids(sg["gp"]))
                sg["dirty"] = False
                core.free_meta(old)
                changed = True
        if changed or self.routing_dirty or self.routing_tbl is None:
            old = self.routing_tbl
            self.routing_tbl = (core.build_routing_table(list(self.ver_to_seg), self.ver_to_seg, [s["meta"] for s in self.segs])
                                if self.ver_to_seg else None)
            core.free_routing_table(old)
            self.routing_dirty = False

    def _insert_into_seg(self, sg: dict, new_ids: np.ndarray):
        if len(new_ids) == 0:
            return
        ids = np.ascontiguousarray(new_ids, dtype=np.int32)
        secs, dist = ctypes.c_double(), ctypes.c_uint64()
        self.L.espalier_graph_insert_points(sg["gp"], self.X.ctypes.data_as(c_f), None, 0, ids.ctypes.data_as(c_i32), len(ids),
                                            M, EF_CONSTRUCTION, self.threads, ctypes.byref(secs), ctypes.byref(dist))
        sg["dirty"] = True

    # ---------------------------------------------------------------- staying within the memory bound
    def _pick_merge_pair(self) -> int:
        """The adjacent pair whose worst version keeps the highest share after merging. The modeled cost breaks ties."""
        best, best_score = -1, (math.inf, math.inf)
        fewest, fallback = math.inf, -1
        for i, (a, b) in enumerate(zip(self.segs, self.segs[1:])):
            merged = len(np.union1d(a["union"], b["union"]))
            if merged < fewest:
                fewest, fallback = merged, i
            saved = len(a["union"]) + len(b["union"]) - merged
            if saved <= 0:
                continue
            added = (self._seg_cost(merged, a["sizes"] + b["sizes"])
                     - (self._seg_cost(len(a["union"]), a["sizes"]) + self._seg_cost(len(b["union"]), b["sizes"])))
            score = merged / max(1, min(a["min_size"], b["min_size"])), added / saved
            if score < best_score:
                best, best_score = i, score
        return best if best >= 0 else fallback

    def _enforce_budget(self, reserve: int = 0):
        """Merge adjacent segments until the memory plus `reserve` fits, and room for one more merge remains."""
        reserve = max(0, int(reserve))
        while len(self.segs) > 1:
            self.sync()
            live = self.active_union()
            if len(live) == 0:
                return
            current = self.memory()["total_bytes"]
            idx = self._pick_merge_pair()
            if idx < 0:
                return
            a, b = self.segs[idx:idx + 2]
            overlap = merge_overlap(self, a, b)
            useful = len(self.segs) >= 3 or len(a["union"]) + len(b["union"]) > len(np.union1d(a["union"], b["union"]))
            low, high = self._bound_range(live)
            # Build the reference graph only if the decision depends on its exact size.
            if reserve == 0:
                exact = current > low
            else:
                exact = any(low < t <= high for t in (current, current + overlap, current + reserve, current + reserve + overlap))
                if useful and current + overlap <= low < current + overlap + reserve:
                    exact = False
            bound = self._bound_from(self.union_graph_bytes(live)) if exact else low

            over = current > bound
            fits = current + overlap <= bound
            if over:
                if not fits:
                    room = [(merge_overlap(self, *self.segs[i:i + 2]), i) for i in range(len(self.segs) - 1)]
                    room = [(need, i) for need, i in room if current + need <= bound]
                    if room:
                        idx = min(room)[1]
                merge_planned(self, idx)
            elif fits and (current + reserve > bound or (useful and current + reserve + overlap > bound)):
                merge_planned(self, idx, reserve)
            else:
                return

    def _merged_tail_vis_bytes(self, tail: dict, version: str, ids: np.ndarray) -> int:
        """Bytes of the visibility structure if `version` later joins `tail` over the vectors `ids`."""
        meta = core.build_visibility(tail["spine"] + [version], {**tail["branches"], version: []}, self.vers_data,
                                     np.ascontiguousarray(ids, dtype=np.int32))
        try:
            return int(meta["total_meta_bytes"])
        finally:
            core.free_meta(meta)

    def _state_growth_ub(self, version: str) -> int:
        """Upper bound on the Python state added by a segment with the single version `version`."""
        table = dict(self.ver_to_seg)
        table[version] = len(self.segs)
        return (2 * int(sys.getsizeof(table)) + 2 * _container_bytes([version]) + _container_bytes({version: []})
                + _container_bytes([0]) + _container_bytes({version: 0}))

    def _can_admit_new_seg(self, graph_bytes: int, ids: np.ndarray, version: str) -> bool:
        """Whether a new tail fits together with a later merge into its neighbor and pending reclamations."""
        self.sync()
        vis_size = int(self.L.espalier_vis_sizeof())
        n_versions = len(self.ver_to_seg) + 1
        route = int(self.L.espalier_routing_sizeof()) + 8 * n_versions
        current = self.memory(extra_unions=[ids], extra_state=())["total_bytes"] - int(ids.nbytes)
        new = max(int(graph_bytes), self._graph_bytes_ub(ids)) + vis_size + int(ids.nbytes) + route + self._state_growth_ub(version)
        tail = self.segs[-1]
        joined = np.union1d(tail["union"], ids)
        dense_vis = vis_size + (len(tail["vers"]) + 1) * (((len(joined) + 63) // 64) * 8 + 1)
        later = (self._graph_bytes_ub(joined) + dense_vis + int(joined.nbytes) + route
                 + self._replacement_state_ub(tail["vers"] + [version], n_versions))
        # A merge grows the larger of the two graphs instead of building a third one.
        reused = (core.graph_memory(tail["gp"]) if len(tail["union"]) >= len(ids)
                  else self._graph_bytes_bounds(ids)[0])
        later -= min(reused, self._graph_bytes_ub(joined))
        need = current + new + later
        bound = self._bound_range(self.active_union([ids]))[0]
        if need > bound:
            need -= max(0, dense_vis - self._merged_tail_vis_bytes(tail, version, joined))
        if self.n_branch_deletes:
            # Leave the space that the next reclamation needs.
            cleanup = max([prune_reserve(self, len(ids), [version], n_versions)]
                          + [prune_reserve(self, len(s["union"]), s["vers"], n_versions) for s in self.segs])
            need = max(need, current + new + cleanup + self.max_release_bytes)
        return need <= bound

    # ---------------------------------------------------------------- operations
    def load(self, segments: List[List[str]], branches: Dict[str, List[str]], vers_data: Dict[str, np.ndarray]):
        """Build an initial layout. Each segment is a range of spine versions with their branches."""
        if self.segs:
            raise ValueError("The manager already holds versions")
        self.vers_data = dict(vers_data)
        for spine in segments:
            self.segs.append(self._build_new_seg(*_layout(self, dict(branches=branches), spine)))
        self.ver_to_seg = {v: i for i, sg in enumerate(self.segs) for v in sg["vers"]}
        for sg in self.segs:
            for versions in sg["branches"].values():
                for v in versions:
                    self._register_branch(v)
        self._invalidate_unions()
        self.routing_dirty = True
        self.sync()

    def append_spine(self, version: str, ids: np.ndarray):
        """Commit on the spine: extend the tail, or open a new tail when a share would fall below 1 / (1 + beta)."""
        opened = self._append_spine(version, np.ascontiguousarray(np.unique(ids), dtype=np.int32))
        self.n_spine_commits += 1
        periodic = self.n_spine_commits % REPAIR_PERIOD == 0
        if periodic and rebalance_local(self):
            self.stats["repairs"] += 1
        elif opened or periodic:
            self.stats["splits"] += int(split_with_reuse(self))

    def _append_spine(self, version: str, ids: np.ndarray) -> bool:
        self.vers_data[version] = ids
        size = int(len(ids))
        opened = False
        if self.segs:
            tail = self.segs[-1]
            share = min(tail["min_size"], size) / max(1, len(np.union1d(tail["union"], ids)))
            if share < 1 / (1 + self.beta):
                graph_bytes = self._graph_bytes_ub(ids)
                opened = (self._can_admit_new_seg(graph_bytes, ids, version)
                          or fund_tail_cut(self, share, ids, version, graph_bytes))
                self.stats["tails"] += int(opened)
        if opened or not self.segs:
            self.segs.append(self._build_new_seg([version], [version], {version: []}, ids, [size]))
            self.ver_to_seg[version] = len(self.segs) - 1
        else:
            self._add_to_segment(lambda: len(self.segs) - 1, version, ids, version)
        self.routing_dirty = True
        self._activated(ids)
        self.sync()
        self._enforce_budget()
        return opened

    def _add_to_segment(self, locate, version: str, ids: np.ndarray, spine_version: str):
        """Insert the missing vectors into the graph of segment locate() and add the version to it."""
        missing = np.setdiff1d(ids, self.segs[locate()]["union"], assume_unique=True)
        if len(missing):
            self._enforce_budget(self._graph_bytes_ub(missing))     # may move the segment
        idx = locate()
        sg = self.segs[idx]
        self._insert_into_seg(sg, np.setdiff1d(ids, sg["union"], assume_unique=True))
        if spine_version == version:
            sg["spine"].append(version)
            sg["branches"][version] = []
        else:
            sg["branches"][spine_version].append(version)
        sg["vers"].append(version)
        sg["sizes"].append(int(len(ids)))
        sg["min_size"] = min(sg["min_size"], int(len(ids)))
        sg["union"] = np.union1d(sg["union"], ids)
        sg["dirty"] = True
        self.ver_to_seg[version] = idx

    def _register_branch(self, version: str):
        secs = ctypes.c_double()
        self.branch_ids[version], self._next_branch_id = self._next_branch_id, self._next_branch_id + 1
        idx = self.ver_to_seg.get(version, 0)
        self.L.espalier_op_branch_create(self.branch_reg, self.branch_ids[version], idx, idx, ctypes.byref(secs))

    def spine_version(self, version: str) -> str:
        """The spine version that `version` descends from, or `version` itself on the spine."""
        branches = self.segs[self.ver_to_seg[version]]["branches"]
        return version if version in branches else next(s for s, names in branches.items() if version in names)

    def add_branch(self, version: str, parent: str, ids: np.ndarray):
        """Commit on a branch: the version joins the segment of the spine version that it descends from."""
        ids = np.ascontiguousarray(np.unique(ids), dtype=np.int32)
        root = self.spine_version(parent)
        self.vers_data[version] = ids
        self._register_branch(version)
        self._add_to_segment(lambda: self.ver_to_seg[root], version, ids, root)
        self.routing_dirty = True
        self._activated(ids)
        self.sync()
        self._enforce_budget()

    def _drop(self, version: str):
        """Remove a version from the state of its segment."""
        sg = self.segs[self.ver_to_seg.pop(version)]
        del self.vers_data[version]
        if version in self.branch_ids:
            secs = ctypes.c_double()
            self.L.espalier_op_delete_branch(self.branch_reg, self.branch_ids.pop(version), None, 0, ctypes.byref(secs))
        i = sg["vers"].index(version)
        del sg["vers"][i], sg["sizes"][i]
        if version in sg["spine"]:
            sg["spine"].remove(version)
            del sg["branches"][version]
        else:
            for spine_version, names in sg["branches"].items():
                sg["branches"][spine_version] = [v for v in names if v != version]
        sg["min_size"] = min(sg["sizes"], default=0)
        sg["dirty"] = True
        self.routing_dirty = True

    def delete_branch(self, version: str):
        """Delete one branch version and reclaim in place the nodes that no version of its segment holds any more."""
        if version not in self.branch_ids:
            raise ValueError(f"{version!r} is not a branch version")
        idx = self.ver_to_seg[version]
        before = len(self.active_union())
        active = active_after_delete(self, version, self.segs[idx])
        self._drop(version)
        self.n_branch_deletes += 1
        self._invalidate_unions()
        self._active = active
        self.sync()
        freed = (before - len(active)) * (self.dim * self.elem_bytes + self._graph_bytes_per_node) * (1 + self.beta)
        self.max_release_bytes = max(self.max_release_bytes, math.ceil(freed))
        prune_retired(self, idx)
        self._enforce_budget()

    def delete_history(self, versions: Iterable[str]):
        """Delete spine versions and their branches, then rebuild every segment that holds dead nodes.

        The rebuild is a shadow compaction. The old graph serves until the new one is published, so memory temporarily
        exceeds the bound by one segment.
        """
        doomed = set(versions)
        for v in doomed:
            sg = self.segs[self.ver_to_seg[v]]
            left = [b for b in sg["branches"].get(v, []) if b not in doomed]
            if left:
                raise ValueError(f"{v!r} still has the branch versions {left}")
        if not self.ver_to_seg.keys() - doomed:
            raise ValueError("At least one version must remain")
        touched = [self.segs[i] for i in sorted({self.ver_to_seg[v] for v in doomed})]
        for v in doomed:
            self._drop(v)
        for sg in [s for s in self.segs if not s["vers"]]:
            self._free_seg(sg)
            self.segs = [s for s in self.segs if s is not sg]
        self.ver_to_seg = {v: i for i, sg in enumerate(self.segs) for v in sg["vers"]}
        self._invalidate_unions()
        self.sync()
        for sg in touched:
            if sg["vers"]:
                layout = _layout(self, sg, sg["spine"])
                if len(layout[3]) < len(sg["union"]):
                    _publish(self, self.ver_to_seg[sg["vers"][0]], [layout], math.inf)
                    self.stats["rebuilds"] += 1
        self._enforce_budget()
