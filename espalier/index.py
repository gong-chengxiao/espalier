"""The index over all versions of one dataset."""
from __future__ import annotations
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from . import core, layout
from .manager import Manager


class Index:
    """Approximate nearest neighbor search over the versions of a dataset, under the squared Euclidean distance.

    Vectors are stored once and named by the id that `add` returns. A version is a set of ids. Versions on the main line form the
    spine, and all other versions are branch versions that descend from an earlier version.

    beta: memory bound, as the fraction by which all structures together may exceed one HNSW graph over the live vectors.
    share_target: a segment in which some version holds a smaller share of the graph is worth splitting. The default depends on dim.

    An Index is not thread-safe. See `espalier.Segment` for concurrent reads and writes on a single segment.
    """

    def __init__(self, dim: int, beta: float = 0.20, share_target: Optional[float] = None, threads: int = 1):
        self.dim = int(dim)
        self._store = np.empty((1024, self.dim), dtype=np.float32)
        self._n = 0
        self._committed = np.zeros(len(self._store), dtype=np.bool_)     # ids that some version has held since they were added
        share_target = share_target or (0.72 if self.dim <= 384 else 0.85)
        self._manager = Manager(self._store, beta, share_target, threads=threads)
        self._parent: Dict[str, Optional[str]] = {}

    def close(self):
        """Free all native memory."""
        self._manager.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---------------------------------------------------------------- vectors
    def add(self, vectors: np.ndarray) -> np.ndarray:
        """Store vectors and return their ids. They become searchable once a version holds them.

        Ids of vectors that no remaining version holds are reused, so add such a vector again before committing it again.
        """
        vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
        if vectors.shape[1] != self.dim:
            raise ValueError(f"Expected vectors of dimension {self.dim}, got {vectors.shape[1]}")
        unused = self._committed.copy()
        unused[self._manager.retained_union()] = False
        ids = np.flatnonzero(unused)[:len(vectors)]
        fresh = len(vectors) - len(ids)
        if self._n + fresh > len(self._store):
            capacity = max(self._n + fresh, 2 * len(self._store))
            store = np.empty((capacity, self.dim), dtype=np.float32)
            store[:self._n] = self._store[:self._n]
            self._committed = np.concatenate([self._committed, np.zeros(capacity - len(self._store), dtype=np.bool_)])
            self._store = self._manager.X = store
        ids = np.concatenate([ids, np.arange(self._n, self._n + fresh)]).astype(np.int32)
        self._n += fresh
        self._committed[ids] = False
        self._store[ids] = vectors
        return ids

    def _checked(self, ids) -> np.ndarray:
        ids = np.unique(np.asarray(ids))
        if len(ids) == 0:
            raise ValueError("A version needs at least one vector")
        if ids[0] < 0 or ids[-1] >= self._n:
            raise ValueError("Unknown vector id")
        return ids.astype(np.int32)

    # ---------------------------------------------------------------- versions
    @property
    def versions(self) -> List[str]:
        """All live versions."""
        return list(self._manager.ver_to_seg)

    @property
    def spine(self) -> List[str]:
        """The live versions on the main line, oldest first."""
        return [v for sg in self._manager.segs for v in sg["spine"]]

    def ids(self, version: str) -> np.ndarray:
        """The sorted vector ids of a version."""
        self._require(version)
        return self._manager.vers_data[version].copy()

    def _require(self, version: str):
        if version not in self._manager.ver_to_seg:
            raise KeyError(f"No live version {version!r}")

    def _require_new(self, version: str):
        if version in self._manager.ver_to_seg:
            raise ValueError(f"Version {version!r} already exists")

    def build(self, versions: Mapping[str, Iterable[int]], parents: Optional[Mapping[str, str]] = None,
              weights: Optional[Mapping[str, float]] = None):
        """Index an existing history with the optimized layout.

        versions: vector ids per version, with every version after its parent.
        parents: the parent of each branch version. All other versions form the spine, in the given order.
        weights: how often each version is queried. Without it, the layout maximizes the smallest share of any version.
        """
        if self._manager.segs:
            raise ValueError("The index already holds versions")
        parents = dict(parents or {})
        data = {v: self._checked(ids) for v, ids in versions.items()}
        spine = [v for v in data if v not in parents]
        if not spine:
            raise ValueError("The history needs at least one version on the main line")
        branches: Dict[str, List[str]] = {v: [] for v in spine}
        root = {v: v for v in spine}
        for v in data:
            if v in parents:
                if parents[v] not in root:
                    raise ValueError(f"The parent of {v!r} is missing or comes later")
                root[v] = root[parents[v]]
                branches[root[v]].append(v)
        self._manager.load(layout.plan(self._manager, spine, branches, data, weights), branches, data)
        self._parent = {v: parents.get(v) for v in data}
        self._parent.update(zip(spine[1:], spine))
        for ids in data.values():
            self._committed[ids] = True

    def commit(self, version: str, ids: Iterable[int], parent: Optional[str] = None):
        """Add a version with the vectors `ids`.

        Without a parent, it extends the main line. With a parent, it is a branch version that descends from that version, which may
        be on the main line or on a branch.
        """
        self._require_new(version)
        ids = self._checked(ids)
        if parent is None:
            spine = self.spine
            self._manager.append_spine(version, ids)
            self._parent[version] = spine[-1] if spine else None
        else:
            self._require(parent)
            self._manager.add_branch(version, parent, ids)
            self._parent[version] = parent
        self._committed[ids] = True

    def _ancestors(self, version: Optional[str]) -> List[str]:
        chain = []
        while version is not None:
            chain.append(version)
            version = self._parent.get(version)
        return chain

    def merge(self, version: str, source: str, target: Optional[str] = None, base: Optional[str] = None):
        """Commit the merge of the branch version `source` into `target` as a new version.

        The new version holds the vectors of `target`, minus those that `source` removed and plus those that it added since `base`.
        target: a branch version, whose branch then receives the merge. By default the newest version of the main line.
        base: the version to compare with. By default the latest common ancestor.
        """
        self._require_new(version)
        self._require(source)
        spine = self.spine
        receiver = target or spine[-1]
        self._require(receiver)
        on_spine = receiver == spine[-1]
        if not on_spine and receiver in spine:
            raise ValueError("A merge into the main line goes into its newest version")
        if base is None:
            line = set(self._ancestors(receiver))
            base = next((v for v in self._ancestors(source) if v in line), None)
        if base not in self._manager.ver_to_seg:
            raise ValueError(f"The common ancestor {base!r} is deleted. Name another base version.")
        a, b = self._manager.vers_data[base], self._manager.vers_data[source]
        kept = np.setdiff1d(self._manager.vers_data[receiver], np.setdiff1d(a, b, assume_unique=True), assume_unique=True)
        self.commit(version, np.union1d(kept, np.setdiff1d(b, a, assume_unique=True)), None if on_spine else receiver)

    def delete_branch(self, *versions: str):
        """Delete branch versions. Vectors and graph nodes that no other version holds are reclaimed in place."""
        for v in versions:
            self._require(v)
            self._manager.delete_branch(v)

    def delete_history(self, *versions: str):
        """Delete versions of the main line, whose branch versions must be deleted before or with them.

        Every segment left with unused nodes is rebuilt. Its old graph is freed after the new one is complete, so memory exceeds the
        bound by up to one segment in the meantime.
        """
        for v in versions:
            self._require(v)
        self._manager.delete_history(versions)

    # ---------------------------------------------------------------- queries
    def _queries(self, queries) -> np.ndarray:
        queries = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        if queries.shape[1] != self.dim:
            raise ValueError(f"Expected queries of dimension {self.dim}, got {queries.shape[1]}")
        return queries

    def search(self, version: str, queries: np.ndarray, k: int = 10, ef: int = 64) -> Tuple[np.ndarray, np.ndarray]:
        """The approximate k nearest vectors of `version` for each query, as (ids, squared distances).

        A larger ef raises recall and latency. Missing results have id -1.
        """
        self._require(version)
        m = self._manager
        found, dist, _ = core.search_routed(m.segs, m.routing_tbl, m.X, version, self._queries(queries), k, max(ef, k), m.threads)
        return found, dist

    def search_exact(self, version: str, queries: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """The exact k nearest vectors of `version`, by a linear scan. Useful to choose ef."""
        self._require(version)
        m = self._manager
        return core.search_exact(m.X, m.vers_data[version], self._queries(queries), k, m.threads)

    # ---------------------------------------------------------------- inspection
    def segments(self) -> List[dict]:
        """Per segment: its spine versions, all versions, the number of graph nodes, and the smallest share of a version."""
        return [dict(spine=list(sg["spine"]), versions=list(sg["vers"]), nodes=len(sg["union"]),
                     min_share=sg["min_size"] / len(sg["union"])) for sg in self._manager.segs]

    def memory(self) -> dict:
        """Allocated bytes per component, their total, and the current bound. Unused capacity of the vector store is not counted."""
        parts = self._manager.memory()
        parts["bound_bytes"] = self._manager._cap_bytes()
        return parts

    @property
    def stats(self) -> dict:
        """Counters of the maintenance steps so far."""
        return dict(self._manager.stats)
