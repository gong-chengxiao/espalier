"""Single-writer reclamation after the branch deletion has been published."""
from time import perf_counter

import numpy as np

import espalier as B2


def active_after_delete(manager, version, segment):
    """Remove only IDs that lose their last active owner, across all segments.

    The reference is deliberately independent of which graph IDs were pruned.
    The parent typically rules out almost every ID in a rollout. Binary
    searches then avoid flattening all remaining versions to check a few IDs.
    The caller has sorted, unique int32 version arrays.
    """
    active = manager.active_union_array()
    candidates = manager.vers_data[version]
    parent = next((v for v, branches in segment["branches"].items() if version in branches), None)
    if parent is not None and parent != version and parent in manager.ver_to_seg:
        candidates = np.setdiff1d(candidates, manager.vers_data[parent], assume_unique=True)
    for other in reversed(manager.ver_to_seg):
        if not candidates.size:
            return active
        if other == version or other == parent:
            continue
        live = manager.vers_data[other]
        if not live.size:
            continue
        pos = np.searchsorted(live, candidates)
        candidates = candidates[np.take(live, pos, mode="clip") != candidates]
    return np.setdiff1d(active, candidates, assume_unique=True) if candidates.size else active


def live_nodes(manager, seg):
    """Local graph IDs needed by at least one published version."""
    if seg["dirty"] or not seg.get("meta"):
        raise RuntimeError("Cannot retire nodes with stale visibility")
    n = len(seg["union"])
    keep = np.empty(n, dtype=np.uint8)
    rc = manager.L.espalier_live_nodes(seg["meta"]["vis_ptr"], keep.ctypes.data_as(B2.c_u8), n)
    if rc:
        raise RuntimeError(f"Invalid visibility for reclamation ({rc})")
    return keep.view(np.bool_)


def prune_reserve(manager, n, versions, n_global):
    route = int(manager.L.espalier_routing_sizeof()) + 8*n_global
    vis = int(manager.L.espalier_vis_sizeof()) + len(versions)*(((n+63)//64)*8+1)
    return 20*n + route + vis + manager._replacement_state_ub(versions, n_global=n_global)


def prune_retired(manager, idx):
    """Rebuild visibility and routing before removing locally unreferenced IDs.

    The old published graph stays valid through every fallible preparation step.
    Reclamation never grows a native vector. Its allocated capacity remains part
    of the graph's actual byte charge after removal.
    """
    seg = manager.segs[idx]
    n = len(seg["union"])
    if n < 2 or not seg["vers"]:
        return 0
    cap = manager._cap_bytes()
    current = manager.current_afull(use_actual_allocated=True)["total_bytes"]
    # Include the dense visibility upper bound, route, replacement maps, new
    # compact union, native index map and the temporary id and mask buffers.
    scratch = 16*n
    extra = prune_reserve(manager, n, seg["vers"], len(manager.ver_to_seg))
    if current + extra > cap:
        return 0
    # Never reclaim a rolled-out ID still needed by any sibling or ancestor.
    if manager.delta_enabled:
        keep = live_nodes(manager, seg)
        if keep.all() or not keep.any():
            return 0
    else:
        union = np.unique(np.concatenate([manager.vers_data[v] for v in seg["vers"]]))
        if not len(union) or len(union) >= n:
            return 0
    gids = np.empty(n, dtype=np.int32)
    flags = np.empty(n, dtype=np.uint8)
    manager.L.l3_graph_info(seg["gp"], gids.ctypes.data_as(B2.c_i32),
                            flags.ctypes.data_as(B2.c_u8))
    if manager.delta_enabled:
        union = gids[keep]
        union.sort()
    else:
        keep = np.isin(gids, union, assume_unique=True)
        if np.count_nonzero(keep) != len(union):
            raise RuntimeError("Graph lacks active IDs at reclamation")
    remap = np.full(n, -1, dtype=np.int32)
    remap[keep] = np.arange(len(union), dtype=np.int32)
    t0 = perf_counter()
    meta = B2.build_adaptive_meta(seg["spine"], seg["branches"], manager.vers_data, gids[keep])
    manager.cum_vis_s += perf_counter()-t0
    rt = None
    try:
        t0 = perf_counter()
        rt = B2.build_routing_table_cpp(list(manager.ver_to_seg), manager.ver_to_seg,
                                        [meta if i == idx else s["meta"] for i, s in enumerate(manager.segs)])
        manager.cum_routing_s += perf_counter()-t0
        overlap = dict(extra_unions=[union], extra_vis_overlap_b=meta["total_meta_bytes"]+scratch,
                       extra_routing_b=rt["routing_bytes"], use_actual_allocated=True,
                       extra_state_objs=[meta["slot_map"], rt["ver_to_vid"]])
        manager._record_peak(during_op=True, allow_sync=False, **overlap)
        if manager.current_afull(**overlap)["total_bytes"] > cap:
            raise RuntimeError("Reclamation reservation exceeded")
        t0 = perf_counter()
        rc = manager.L.espalier_reclaim_nodes(seg["gp"], remap.ctypes.data_as(B2.c_i32), n, len(union))
        manager.cum_maint_s += perf_counter()-t0
        if rc < 0:
            raise RuntimeError(f"Invalid reclamation map ({rc})")
        if rc == 0:
            return 0
        old_meta, old_rt = seg["meta"], manager.routing_tbl
        seg["meta"], seg["union"], manager.routing_tbl = meta, union, rt
        meta = rt = None
        manager._invalidate_retained_cache()
        manager.n_vis_publications += 1
        manager.n_routing_publications += 1
        manager.pruned_nodes += n-len(union)
        manager.prune_count += 1
        B2.free_meta(old_meta)
        B2.free_routing_table(old_rt)
        manager._record_peak(during_op=False, use_actual_allocated=True, allow_sync=False)
        return n-len(union)
    finally:
        if rt is not None:
            B2.free_routing_table(rt)
        if meta is not None:
            B2.free_meta(meta)
