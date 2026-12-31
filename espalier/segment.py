"""One segment with concurrent readers, a single writer, and shadow compaction."""
from __future__ import annotations
import ctypes
from typing import Dict, Iterable, Mapping, Optional, Tuple

import numpy as np

from . import core
from .core import c_d, c_f, c_i32

EF_DEFAULT = 64


def _ptr(ids: np.ndarray):
    return ids.ctypes.data_as(c_i32) if len(ids) else None


def _ids(ids) -> np.ndarray:
    return np.ascontiguousarray(np.unique(np.asarray(ids)), dtype=np.int32)


class Segment:
    """A graph over the union of several versions, with one visibility bitmap per version.

    All operations run in the native core under a reader-writer lock and release the GIL. Any number of threads may search while one
    thread writes. `delete_history` prepares its replacement graph without the lock, so searches continue on the old graph.
    """

    def __init__(self, X: np.ndarray, versions: Mapping[str, Iterable[int]], M: int = 16, ef_construction: int = 128,
                 threads: int = 1):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.M, self.ef_construction, self.threads = M, ef_construction, threads
        self._L = core.lib()
        data = {v: _ids(ids) for v, ids in versions.items()}
        gp, node_ids = core.build_graph(self.X, np.unique(np.concatenate(list(data.values()))), M, ef_construction, threads)
        meta = core.build_visibility(list(data), {}, data, node_ids, force_mode="dense")
        self._vid: Dict[str, int] = {v: i for i, v in enumerate(data)}
        self._next = len(data)
        slots = np.array([meta["slot_map"][v] for v in data], dtype=np.int32)
        # The native segment owns the graph and the visibility structure from here on.
        self._seg = self._L.espalier_serving_create(gp, meta["vis_ptr"], _ptr(slots), len(slots))

    def close(self):
        if self._seg:
            self._L.espalier_serving_free(self._seg)
            self._seg = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def versions(self):
        return list(self._vid)

    def _new(self, version: str) -> int:
        if version in self._vid:
            raise ValueError(f"Version {version!r} already exists")
        self._next += 1
        return self._next - 1

    def ids(self, version: str) -> np.ndarray:
        """The sorted vector ids that are visible to a version."""
        vid = self._vid[version]
        n = self._L.espalier_serving_get_visible_gids(self._seg, vid, None, 0)
        out = np.empty(max(n, 0), dtype=np.int32)
        self._L.espalier_serving_get_visible_gids(self._seg, vid, _ptr(out), len(out))
        return out

    def search(self, version: str, queries: np.ndarray, k: int = 10, ef: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """The approximate k nearest vectors of `version`, as (ids, squared distances).

        Without ef, the search uses the value that the last compaction calibrated for the version, or 64.
        """
        Q = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        oi, od, nd, qs = core._results(len(Q), k)
        if ef is None:
            calibrated = self._L.espalier_serving_get_ver_ef(self._seg, self._vid[version])
            ef = calibrated if calibrated > 0 else EF_DEFAULT
        rc = self._L.espalier_serving_search_vid(
            self._seg, self.X.ctypes.data_as(c_f), self._vid[version], Q.ctypes.data_as(c_f), len(Q), max(int(ef), k), k,
            self.threads, _ptr(oi), od.ctypes.data_as(c_f), nd.ctypes.data_as(core.c_u64), qs.ctypes.data_as(c_d))
        if rc:
            raise KeyError(f"No live version {version!r}")
        return oi, od

    def branch(self, version: str, parent: str):
        """Create a branch version with the same contents as `parent`. This copies one bitmap and touches no graph."""
        vid, secs = self._new(version), ctypes.c_double()
        self._L.espalier_serving_op_branch_create(self._seg, vid, self._vid[parent], ctypes.byref(secs))
        self._vid[version] = vid

    def commit(self, version: str, parent: str, add: Iterable[int] = (), remove: Iterable[int] = ()):
        """Add a version that holds the vectors of `parent` without `remove` and with `add`."""
        vid, add, remove = self._new(version), _ids(add), _ids(remove)
        secs, dist = ctypes.c_double(), ctypes.c_uint64()
        self._L.espalier_serving_op_commit(
            self._seg, self.X.ctypes.data_as(c_f), self._vid[parent], vid, _ptr(remove), len(remove), _ptr(add), len(add),
            self.M, self.ef_construction, self.threads, ctypes.byref(secs), ctypes.byref(dist))
        self._vid[version] = vid

    def merge(self, version: str, source: str, target: str, base: str):
        """Add a version that applies to `target` the changes between `base` and `source`."""
        a, b = self.ids(base), self.ids(source)
        self.commit(version, target, np.setdiff1d(b, a, assume_unique=True), np.setdiff1d(a, b, assume_unique=True))

    def delete_branch(self, version: str):
        """Delete one version. Its nodes stay in the graph until the next compaction."""
        secs = ctypes.c_double()
        self._L.espalier_serving_op_delete_branch(self._seg, self._vid.pop(version), ctypes.byref(secs))

    def delete_history(self, versions: Iterable[str], calibration: Optional[Mapping[str, np.ndarray]] = None, k: int = 10,
                       target_recall: float = 0.95) -> Dict[str, Tuple[int, float]]:
        """Delete versions, rebuild the graph over the vectors of the others, and swap it in.

        calibration: sample queries per surviving version. For each of these versions, the smallest ef that reaches `target_recall`
        on the new graph is found before the swap and becomes the default of `search`. Returns {version: (ef, recall)} for them.
        Raises RuntimeError if another thread wrote to the segment meanwhile. The versions are deleted, and the old graph stays.
        """
        doomed = [self._vid.pop(v) for v in versions]
        if not self._vid:
            raise ValueError("At least one version must remain")
        names = [v for v in (calibration or {}) if v in self._vid]
        queries = [np.ascontiguousarray(np.atleast_2d(calibration[v]), dtype=np.float32) for v in names]
        truth = [core.search_exact(self.X, self.ids(v), q, k, self.threads)[0] for v, q in zip(names, queries)]
        offsets = np.cumsum([0, *map(len, queries)]).astype(np.int32)
        flat = np.concatenate(queries) if names else np.zeros((0, self.X.shape[1]), dtype=np.float32)
        gt = np.concatenate(truth) if names else np.zeros((0, k), dtype=np.int32)
        ef, reached = np.zeros(max(1, len(names)), dtype=np.int32), np.zeros(max(1, len(names)))
        doomed, vids = np.array(doomed, dtype=np.int32), np.array([self._vid[v] for v in names], dtype=np.int32)
        rc = self._L.espalier_serving_op_delete_history(
            self._seg, _ptr(doomed), len(doomed), self.X.ctypes.data_as(c_f), _ptr(vids), len(vids),
            flat.ctypes.data_as(c_f), gt.ctypes.data_as(c_i32), offsets.ctypes.data_as(c_i32), k, target_recall,
            self.M, self.ef_construction, self.threads, ef.ctypes.data_as(c_i32), reached.ctypes.data_as(c_d))
        if rc:
            raise RuntimeError("Another writer changed the segment during compaction")
        return {v: (int(e), float(r)) for v, e, r in zip(names, ef, reached)}
