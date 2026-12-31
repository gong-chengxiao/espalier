"""In-place reclamation of the vectors that a deleted branch leaves behind."""
import numpy as np

from . import core
from .core import c_i32, c_u8


def active_after_delete(manager, version, segment):
    """The live vectors once `version` is gone: only ids that lose their last live owner disappear.

    The spine version that the branch descends from rules out most ids. Binary searches over the sorted ids of the other versions
    settle the few that remain.
    """
    active = manager.active_union()
    candidates = manager.vers_data[version]
    root = next((v for v, names in segment["branches"].items() if version in names), None)
    if root is not None:
        candidates = np.setdiff1d(candidates, manager.vers_data[root], assume_unique=True)
    for other in reversed(manager.ver_to_seg):
        if not candidates.size:
            return active
        if other in (version, root):
            continue
        live = manager.vers_data[other]
        pos = np.searchsorted(live, candidates)
        candidates = candidates[np.take(live, pos, mode="clip") != candidates]
    return np.setdiff1d(active, candidates, assume_unique=True) if candidates.size else active


def live_nodes(manager, seg):
    """Mask of the graph nodes that at least one version of the segment holds."""
    if seg["dirty"] or not seg.get("meta"):
        raise RuntimeError("Cannot reclaim nodes with stale visibility")
    n = len(seg["union"])
    keep = np.empty(n, dtype=np.uint8)
    rc = manager.L.espalier_live_nodes(seg["meta"]["vis_ptr"], keep.ctypes.data_as(c_u8), n)
    if rc:
        raise RuntimeError(f"Invalid visibility for reclamation ({rc})")
    return keep.view(np.bool_)


def prune_reserve(manager, n, versions, n_global):
    """Upper bound on the temporary memory of reclaiming nodes from a segment with n nodes."""
    route = int(manager.L.espalier_routing_sizeof()) + 8 * n_global
    vis = int(manager.L.espalier_vis_sizeof()) + len(versions) * (((n + 63) // 64) * 8 + 1)
    return 20 * n + route + vis + manager._replacement_state_ub(versions, n_global)


def prune_retired(manager, idx):
    """Remove the nodes of a segment that none of its versions holds, and return their number.

    Visibility and routing for the compacted graph are prepared first, so a failure leaves the published state unchanged. The
    graph is compacted in place and never reallocated. Nothing happens if the preparation does not fit in memory or if a surviving
    node would lose all of its links.
    """
    seg = manager.segs[idx]
    n = len(seg["union"])
    if n < 2 or not seg["vers"]:
        return 0
    cap = manager._cap_bytes()
    if manager.memory()["total_bytes"] + prune_reserve(manager, n, seg["vers"], len(manager.ver_to_seg)) > cap:
        return 0
    keep = live_nodes(manager, seg)
    if keep.all() or not keep.any():
        return 0
    gids = core.graph_ids(seg["gp"])
    union = np.sort(gids[keep])
    remap = np.full(n, -1, dtype=np.int32)
    remap[keep] = np.arange(len(union), dtype=np.int32)
    meta = core.build_visibility(seg["spine"], seg["branches"], manager.vers_data, gids[keep])
    table = None
    try:
        table = core.build_routing_table(list(manager.ver_to_seg), manager.ver_to_seg,
                                         [meta if i == idx else s["meta"] for i, s in enumerate(manager.segs)])
        peak = manager.memory(extra_unions=[union], extra_vis_overlap=meta["total_meta_bytes"] + 16 * n,
                              extra_routing=table["routing_bytes"], extra_state=[meta["slot_map"], table["ver_to_vid"]])
        if peak["total_bytes"] > cap:
            raise RuntimeError("Reclamation exceeded its reserved space")
        rc = manager.L.espalier_reclaim_nodes(seg["gp"], remap.ctypes.data_as(c_i32), n, len(union))
        if rc < 0:
            raise RuntimeError(f"Invalid reclamation map ({rc})")
        if rc == 0:
            return 0
        old_meta, old_table = seg["meta"], manager.routing_tbl
        seg["meta"], seg["union"], manager.routing_tbl = meta, union, table
        meta = table = None
        manager._invalidate_retained()
        manager.stats["reclaimed_nodes"] += n - len(union)
        core.free_meta(old_meta)
        core.free_routing_table(old_table)
        return n - len(union)
    finally:
        core.free_routing_table(table)
        core.free_meta(meta)
