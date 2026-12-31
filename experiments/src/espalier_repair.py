"""Bounded historical splits for the single-writer R4 online manager."""
from time import perf_counter

import numpy as np

import espalier as B2


def _partition(manager, segment):
    """Two-segment weighted DP over at most 32 groups of spine positions.

    At each boundary j the two-part cost is D[1,j] + cost(j+1,end).
    Each branch contributes its own weight but follows its parent.
    """
    spine = segment["spine"]
    groups = []
    terms = []
    bounds = np.linspace(0, len(spine), min(len(spine), 32) + 1, dtype=int)
    for lo, hi in zip(bounds, bounds[1:]):
        ids = [manager.vers_data[v] for sv in spine[lo:hi]
               for v in [sv, *segment["branches"].get(sv, [])]]
        groups.append(np.unique(np.concatenate(ids)) if len(ids) > 1 else ids[0])
        terms.append(sum(max(1, len(u)) ** -manager.alpha for u in ids))
    unions, _, _ = B2.compute_union_matrix_cpp(groups)
    weights = np.cumsum(terms)
    left = weights[:-1] * unions[0, :-1] ** manager.alpha
    right = (weights[-1] - weights[:-1]) * unions[1:, -1] ** manager.alpha
    j = int(np.argmin(left + right))
    before = manager._seg_cost(len(segment["union"]), segment["sizes"])
    gain = before - float(left[j] + right[j])
    return gain, int(bounds[j+1])


def _layout(manager, old, spine):
    branches = {v: old["branches"].get(v, []) for v in spine}
    versions = [v for sv in spine for v in [sv, *branches[sv]]]
    arrays = [manager.vers_data[v] for v in versions]
    union = np.unique(np.concatenate(arrays))
    return versions, spine, branches, union, list(map(len, arrays)), False


def _reserve(manager, versions, union):
    """Bound a rebuilt segment, its visibility and Python publication state."""
    bitmap = len(versions) * (((len(union) + 63) // 64) * 8 + 1)
    return (manager._graph_bytes_ub(union) + union.nbytes
            + int(manager.L.espalier_vis_sizeof()) + bitmap
            + manager._replacement_state_ub(versions))


def _reuse_with_mask(manager, old, layout):
    """Borrow an existing graph and its ID array. Only the visibility is new."""
    versions, spine, branches, _, sizes, _ = layout
    n = len(old["union"])
    gids = np.empty(n, dtype=np.int32)
    deleted = np.empty(n, dtype=np.uint8)
    manager.L.l3_graph_info(old["gp"], gids.ctypes.data_as(B2.c_i32), deleted.ctypes.data_as(B2.c_u8))
    started = perf_counter()
    meta = B2.build_adaptive_meta(spine, branches, manager.vers_data, gids)
    manager.cum_vis_s += perf_counter() - started
    return dict(vers=versions, spine=spine, branches=branches, union=old["union"], sizes=sizes,
                min_size=min(sizes), is_branch_seg=False, gp=old["gp"], meta=meta, dirty=False)


def _publish(manager, idx, layouts, cap, count=1, reuse=None):
    """Keep the old route and graphs live until all replacement graphs are ready."""
    replacements = []
    new_rt = None
    try:
        for k, layout in enumerate(layouts):
            if k == reuse:
                replacements.append(_reuse_with_mask(manager, manager.segs[idx], layout))
            else:
                replacements.append(manager._build_new_seg(*layout))
        updated = manager.segs[:idx] + replacements + manager.segs[idx+count:]
        routes = {v: i for i, sg in enumerate(updated) for v in sg["vers"]}
        if routes.keys() != manager.ver_to_seg.keys():
            raise ValueError("Repair changed active membership")
        started = perf_counter()
        new_rt = B2.build_routing_table_cpp(list(routes), routes, [sg["meta"] for sg in updated])
        manager.cum_routing_s += perf_counter() - started
        state = [routes, new_rt["ver_to_vid"]]
        for sg in replacements:
            state.extend([sg["vers"], sg["spine"], sg["branches"], sg["sizes"], sg["meta"]["slot_map"]])
        # A borrowed graph and union are already in the live byte count.
        # Its old and new visibility must both be counted.
        new_graphs = [sg for k, sg in enumerate(replacements) if k != reuse]
        mask = replacements[reuse]["meta"]["total_meta_bytes"] if reuse is not None else 0
        overlap = dict(extra_gps=[sg["gp"] for sg in new_graphs],
                       extra_vis_b=[sg["meta"]["total_meta_bytes"] for sg in new_graphs],
                       extra_vis_overlap_b=mask,
                       extra_unions=[sg["union"] for sg in new_graphs],
                       extra_routing_b=new_rt["routing_bytes"], use_actual_allocated=True,
                       extra_state_objs=state)
        manager._record_peak(during_op=True, allow_sync=False, **overlap)
        if manager.current_afull(**overlap)["total_bytes"] > cap:
            raise RuntimeError("Repair exceeded its reserved publication space")
        previous, old_rt = manager.segs[idx:idx+count], manager.routing_tbl
        manager.segs, manager.ver_to_seg, manager.routing_tbl = updated, routes, new_rt
        if reuse is not None:
            previous[0]["gp"] = None
            manager.n_vis_publications += 1
        replacements = []
        new_rt = None
        manager.n_routing_publications += 1
        manager._invalidate_retained_cache()
        for old in previous:
            manager._free_seg(old)
        B2.free_routing_table(old_rt)
        manager._record_peak(during_op=False, use_actual_allocated=True)
    finally:
        if new_rt is not None:
            B2.free_routing_table(new_rt)
        for k, sg in enumerate(replacements):
            if k == reuse:
                sg["gp"] = None  # The old segment still owns the graph on failure.
            manager._free_seg(sg)


def repair_one_segment(manager):
    """Try the segment with the largest modeled excess over dedicated graphs."""
    eligible = [(manager._seg_cost(len(sg["union"]), sg["sizes"]) - len(sg["vers"]), i)
                for i, sg in enumerate(manager.segs)
                if not sg["is_branch_seg"] and len(sg["spine"]) >= 2]
    if not eligible:
        return False
    _, idx = max(eligible)
    old = manager.segs[idx]
    spine = old["spine"]
    members = [v for sv in spine for v in [sv, *old["branches"].get(sv, [])]]
    if len(members) != len(old["vers"]) or set(members) != set(old["vers"]):
        return False
    manager.sync_all_for_query()
    current = manager.current_afull(use_actual_allocated=True)["total_bytes"]
    cap = manager._cap_bytes()  # conservative bound, no new reference build
    if current + manager._graph_bytes_ub(old["union"]) > cap:
        return False
    gain, boundary = _partition(manager, old)
    if gain <= 1e-9:
        return False
    layouts = [_layout(manager, old, part) for part in (spine[:boundary], spine[boundary:])]
    route = int(manager.L.espalier_routing_sizeof()) + 8 * len(manager.ver_to_seg)
    peak = current + route + sum(_reserve(manager, plan[0], plan[3]) for plan in layouts)
    # After publication the previous graph and union array are gone. Require
    # room to merge the children again, even with a fresh route and metadata.
    freed = B2.graph_afull_parts_cpp(old["gp"])["graph_bytes"] + old["union"].nbytes
    undo = _reserve(manager, members, old["union"]) + route
    if peak + max(0, undo - freed) > cap:
        return False
    _publish(manager, idx, layouts, cap)
    return True


def _split_masks(manager, plans, reuse, old):
    """Measure one proposed mask at a time, with the old layout still live.

    Like tail admission, encoding size is independent of local ID order.
    """
    total = 0
    for k, (_, spine, branches, ids, _, _) in enumerate(plans):
        started = perf_counter()
        meta = B2.build_adaptive_meta(spine, branches, manager.vers_data,
                                      old["union"] if k == reuse else ids)
        try:
            total += meta["total_meta_bytes"]
            manager._record_peak(during_op=True, allow_sync=False, use_actual_allocated=True,
                                 extra_vis_overlap_b=meta["total_meta_bytes"],
                                 extra_state_objs=[meta["slot_map"]])
        finally:
            B2.free_meta(meta)
            manager.cum_admission_vis_s += perf_counter() - started
            manager.n_admission_vis_builds += 1
    return total


def split_with_reuse(manager):
    """Relieve the most costly long segment with a single new graph.

    Estimate the gain on the fresh side even if reclaiming the old side
    turns out to be impossible. No retained graph capacity is credited.
    """
    from espalier_reclaim import prune_reserve, prune_retired

    manager.sync_all_for_query()
    limit = manager._cap_bytes()
    room = limit - manager.current_afull(use_actual_allocated=True)["total_bytes"]
    n_global = len(manager.ver_to_seg)
    route = int(manager.L.espalier_routing_sizeof()) + 8*n_global
    cleanup = 0
    if manager.n_branch_deletes:
        cleanup = max((prune_reserve(manager, len(s["union"]), s["vers"], n_global)
                       for s in manager.segs), default=0) + manager.max_release_bytes
    best = None
    for idx, old in enumerate(manager.segs):
        n = len(old["union"])
        if (old["is_branch_seg"] or len(old["spine"]) < 2 or len(old["vers"]) <= 64
                or n <= (1 + manager.beta)*old["min_size"]):
            continue
        # Before computing any DP, even the smallest child must fit with
        # the metadata required to restore the parent.
        g_old = B2.graph_afull_parts_cpp(old["gp"])["graph_bytes"]
        restore = _reserve(manager, old["vers"], old["union"]) + route
        # If we retain the complete old graph, reuniting the children adds
        # zero nodes and recovers precisely the original mask and slot order.
        restore_mask = (route + old["union"].nbytes + old["meta"]["total_meta_bytes"]
                        + manager._replacement_state_ub(old["vers"]))
        minimum = (2*16*4 + 9)*old["min_size"]
        if minimum + max(cleanup, restore_mask) + route > room:
            continue
        gain, cut = _partition(manager, old)
        if gain <= 0:
            continue
        plans = [_layout(manager, old, span) for span in (old["spine"][:cut], old["spine"][cut:])]
        for reuse in (0, 1):
            kept, fresh = plans[reuse], plans[1-reuse]
            new_n = len(fresh[3])
            saved = manager._seg_cost(n, fresh[4]) - manager._seg_cost(new_n, fresh[4])
            if saved <= 0:
                continue
            mask = int(manager.L.espalier_vis_sizeof()) + len(kept[0])*(((n+63)//64)*8+1)
            need = (route + _reserve(manager, fresh[0], fresh[3]) + mask
                    + manager._replacement_state_ub(kept[0]) + 5*n)
            # Either child may serve as the destination of a later merge.
            undo = restore - min(g_old, manager._graph_bytes_bounds(fresh[3])[0])
            compact = need + max(undo, cleanup) <= room
            if not compact:
                # Defer compaction instead of assuming any capacity is freed.
                # Each probe by itself must fit before allocating its metadata.
                undo = restore_mask
                fresh_mask = int(manager.L.espalier_vis_sizeof()) + len(fresh[0])*(((new_n+63)//64)*8+1)
                extra = need - fresh_mask - mask
                if extra + max(cleanup, undo, mask, fresh_mask) > room:
                    continue
                need = extra + _split_masks(manager, plans, reuse, old)
                if need + max(undo, cleanup) > room:
                    continue
            score = (saved, gain, -need)
            if best is None or score > best[0]:
                best = score, idx, reuse, plans, need, new_n, compact, max(undo, cleanup)
    if best is None:
        return False
    score, idx, reuse, plans, need, new_n, compact, reserve = best
    _publish(manager, idx, plans, limit, reuse=reuse)
    manager.repair_nodes += new_n
    removed = 0
    if compact:
        started = perf_counter()
        removed = prune_retired(manager, idx + reuse)
        manager.prune_wall_s += perf_counter() - started
    if manager.split_observer is not None:
        manager.split_observer(dict(step=manager.n_spine_appends, index=idx, reuse=reuse,
                                    fresh_nodes=new_n, removed=removed, benefit=score[0],
                                    reservation=reserve, overlap=need, compact=compact,
                                    reserve=need+reserve, room=room))
    return True


def _growth_reserve(manager, dest, versions, union):
    # Small remapped graphs can retain larger allocated capacities until insertion.
    reused = B2.graph_afull_parts_cpp(dest["gp"])["graph_bytes"]
    if manager.reclaim_enabled:
        reused = min(reused, manager._graph_bytes_ub(union))
    return _reserve(manager, versions, union) - reused


def merge_overlap(manager, left, right):
    """Reserve growth of the larger graph, both old maps and the new serving state."""
    dest = max((left, right), key=lambda s: len(s["union"]))
    union = np.union1d(left["union"], right["union"])
    route = int(manager.L.espalier_routing_sizeof()) + 8 * len(manager.ver_to_seg)
    return _growth_reserve(manager, dest, left["vers"] + right["vers"], union) + route


def _growth(dest, layout):
    versions, spine, branches, active, sizes, _ = layout
    missing = np.setdiff1d(active, dest["union"], assume_unique=True)
    return dict(vers=versions, spine=spine, branches=branches, sizes=sizes,
                union=np.union1d(dest["union"], missing), min_size=min(sizes),
                is_branch_seg=False, gp=dest["gp"], dirty=False), missing


def _publish_growth(manager, idx, count, plans):
    """Construct metadata for the post-insert local IDs before changing either graph."""
    previous = manager.segs[idx:idx+count]
    built = []
    rt = None
    try:
        for dest, (sg, missing) in plans:
            n = len(dest["union"])
            gids = np.empty(len(sg["union"]), dtype=np.int32)
            deleted = np.empty(n, dtype=np.uint8)
            manager.L.l3_graph_info(dest["gp"], gids.ctypes.data_as(B2.c_i32),
                                    deleted.ctypes.data_as(B2.c_u8))
            gids[n:] = missing
            started = perf_counter()
            sg["meta"] = B2.build_adaptive_meta(sg["spine"], sg["branches"], manager.vers_data, gids)
            manager.cum_vis_s += perf_counter() - started
            built.append(sg)
        updated = manager.segs[:idx] + built + manager.segs[idx+count:]
        routes = {v: i for i, sg in enumerate(updated) for v in sg["vers"]}
        if routes.keys() != manager.ver_to_seg.keys() or sum(len(s["vers"]) for s in updated) != len(routes):
            raise ValueError("Pre-merge plan changed membership")
        started = perf_counter()
        rt = B2.build_routing_table_cpp(list(routes), routes, [sg["meta"] for sg in updated])
        manager.cum_routing_s += perf_counter() - started
        state = [routes, rt["ver_to_vid"]]
        for dest, (sg, missing) in plans:
            state.extend([sg["vers"], sg["spine"], sg["sizes"], sg["branches"], sg["meta"]["slot_map"]])
            manager._insert_into_seg(dest, missing)
        # Native insertion preserves existing local IDs. Old graphs, metadata and
        # routes remain charged alongside new unions, visibility and routing.
        manager._record_peak(during_op=True, allow_sync=False, use_actual_allocated=True,
                             extra_unions=[s["union"] for s in built],
                             extra_vis_overlap_b=sum(s["meta"]["total_meta_bytes"] for s in built),
                             extra_routing_b=rt["routing_bytes"], extra_state_objs=state)
        old_rt = manager.routing_tbl
        manager.segs, manager.ver_to_seg, manager.routing_tbl = updated, routes, rt
        for dest, _ in plans:
            dest["gp"] = None
        rt = None
        manager.n_vis_publications += len(built)
        built = []
        manager.n_routing_publications += 1
        manager.n_coalesces += 1
        manager.routing_dirty = False
        manager._invalidate_retained_cache()
        for old in previous:
            manager._free_seg(old)
        B2.free_routing_table(old_rt)
    finally:
        if rt is not None:
            B2.free_routing_table(rt)
        for sg in built:
            B2.free_meta(sg["meta"])


def _pair_growth(manager, idx):
    left, right = manager.segs[idx:idx+2]
    dest = max((left, right), key=lambda s: len(s["union"]))
    versions = left["vers"] + right["vers"]
    active = np.unique(np.concatenate([manager.vers_data[v] for v in versions]))
    layout = (versions, left["spine"] + right["spine"], {**left["branches"], **right["branches"]},
              active, left["sizes"] + right["sizes"], False)
    return dest, _growth(dest, layout)


def merge_incremental(manager, idx):
    _publish_growth(manager, idx, 2, [_pair_growth(manager, idx)])


def _middle_boundaries(manager, middle, outer, reverse=False):
    """One-segment prefix DP. D[j] extends the outer graph by j spine groups."""
    spine = middle["spine"][::-1] if reverse else middle["spine"]
    union = outer["union"]
    minimum = outer["min_size"]
    mass = sum(max(1, n) ** -manager.alpha for n in outer["sizes"])
    bounds = np.linspace(0, len(spine), min(32, len(spine))+1, dtype=int)
    if reverse:
        bounds = len(spine) - bounds[::-1]
    scores = {}
    for lo, hi in zip(bounds, bounds[1:-1]):
        arrays = [manager.vers_data[v] for sv in spine[lo:hi]
                  for v in [sv, *middle["branches"].get(sv, [])]]
        union = np.unique(np.concatenate([union, *arrays]))
        minimum = min(minimum, *map(len, arrays))
        mass += sum(max(1, len(a)) ** -manager.alpha for a in arrays)
        j = len(spine)-hi if reverse else hi
        scores[int(j)] = (len(union)/max(1, minimum), mass * len(union)**manager.alpha)
    return scores


def merge_planned(manager, idx, reserve=0, *, optional=False, allow_pair=True, min_share=0.):
    """Choose a feasible two-part boundary before committing a pairwise merge."""
    segs = manager.segs
    pair = _pair_growth(manager, idx)
    old_cost = [manager._seg_cost(len(s["union"]), s["sizes"]) for s in segs]
    ratios = [len(s["union"])/max(1, s["min_size"]) for s in segs]
    merged = pair[1][0]
    score = (max(ratios[:idx]+ratios[idx+2:]+[len(merged["union"])/max(1, merged["min_size"])]),
             sum(old_cost[:idx]+old_cost[idx+2:]) + manager._seg_cost(len(merged["union"]), merged["sizes"]))
    event = dict(pair=idx, tested=0, rejected_score=0, rejected_space=0, action="pair")
    room = manager._cap_bytes() - manager.current_afull(use_actual_allocated=True)["total_bytes"]
    route = int(manager.L.espalier_routing_sizeof()) + 8 * len(manager.ver_to_seg)
    options = []
    for i in (idx-1, idx):
        if i < 0 or i+3 > len(segs):
            continue
        left, middle, right = segs[i:i+3]
        if len(middle["spine"]) < 2:
            continue
        # The two-part recurrence combines a prefix and a complementary suffix.
        front = _middle_boundaries(manager, middle, left)
        back = _middle_boundaries(manager, middle, right, reverse=True)
        fixed_cost = sum(old_cost[:i]+old_cost[i+3:])
        fixed_ratio = max(ratios[:i]+ratios[i+3:], default=0.)
        for j in sorted(front.keys() & back.keys()):
            event["tested"] += 1
            candidate = (max(fixed_ratio, front[j][0], back[j][0]), fixed_cost+front[j][1]+back[j][1])
            floor = max(min_share, manager.s_cut / (1 + manager.beta))
            if candidate >= score or (optional and max(front[j][0], back[j][0]) > 1 / floor):
                event["rejected_score"] += 1
            else:
                options.append((candidate, i, j))
    best = (idx, 2, [pair])
    for rank, (candidate, i, j) in enumerate(sorted(options)):
        left, middle, right = segs[i:i+3]
        src = dict(branches={**left["branches"], **middle["branches"], **right["branches"]})
        spans = [left["spine"] + middle["spine"][:j], middle["spine"][j:] + right["spine"]]
        plans = [(dest, _growth(dest, _layout(manager, src, part)))
                 for dest, part in zip((left, right), spans)]
        overlap = route + sum(_growth_reserve(manager, dest, sg["vers"], sg["union"])
                              for dest, (sg, _) in plans)
        released = B2.graph_afull_parts_cpp(middle["gp"])["graph_bytes"] + middle["union"].nbytes
        if overlap + max(0, reserve-released) > room:
            event["rejected_space"] += 1
            continue
        best = i, 3, plans
        event.update(action="redistribute", start=i, middle_cut=j, lower_ranked=len(options)-rank-1,
                     overlap_ub=int(overlap),
                     room=int(room), pair_worst=score[0], planned_worst=candidate[0])
        break
    if best[1] == 2 and not allow_pair:
        event["action"] = "defer"
    else:
        _publish_growth(manager, *best)
    if manager.premerge_observer is not None:
        manager.premerge_observer(event)
    return event["action"] != "defer"


def _local_partitions(manager, source):
    """Minimize the maximum inverse share, then weighted cost at that bound."""
    spine = source["spine"]
    n = min(len(spine), 32)
    if n < 2:
        return
    bounds = np.linspace(0, len(spine), n + 1, dtype=int)
    groups, weights, smallest = [], [], []
    for lo, hi in zip(bounds, bounds[1:]):
        arrays = [manager.vers_data[v] for sv in spine[lo:hi]
                  for v in [sv, *source["branches"].get(sv, [])]]
        groups.append(np.unique(np.concatenate(arrays)))
        weights.append(sum(max(1, len(a)) ** -manager.alpha for a in arrays))
        smallest.append(max(1, min(map(len, arrays))))
    unions, _, _ = B2.compute_union_matrix_cpp(groups)
    inv, costs = {}, {}
    for i in range(n):
        size, weight = smallest[i], 0.
        for j in range(i+1, n+1):
            size = min(size, smallest[j-1])
            weight += weights[j-1]
            u = int(unions[i, j-1])
            inv[i, j] = u / size
            costs[i, j] = weight * u ** manager.alpha
    worst = {0: 0.}
    for k in range(1, min(3, n)+1):
        worst = {j: min(max(worst[i], inv[i, j]) for i in worst if i < j)
                 for j in range(k, n+1)}
        if k < 2:
            continue
        path = {0: (0., ())}
        for _ in range(k):
            nxt = {}
            for i, (cost, cuts) in path.items():
                for j in range(i+1, n+1):
                    if inv[i, j] <= worst[n]:
                        candidate = cost + costs[i, j], cuts + (int(bounds[j]),)
                        if j not in nxt or candidate < nxt[j]:
                            nxt[j] = candidate
            path = nxt
        yield worst[n], *path[n]


def rebalance_local(manager, reserve=0):
    """Try the worst segment and either neighbor, rebuilding only changed spans."""
    manager.sync_all_for_query()
    segs = manager.segs
    if not segs or any(s["is_branch_seg"] for s in segs):
        return False
    inverse = [len(s["union"]) / max(1, s["min_size"]) for s in segs]
    pivot = int(np.argmax(inverse))
    if inverse[pivot] <= 1 / manager.s_cut:
        return False
    current = manager.current_afull(use_actual_allocated=True)["total_bytes"]
    cap = manager._cap_bytes()
    if current + manager._graph_bytes_ub(segs[pivot]["union"]) > cap:
        return False
    route = int(manager.L.espalier_routing_sizeof()) + 8 * len(manager.ver_to_seg)
    candidates = []
    for i, count in ((pivot-1, 2), (pivot, 2), (pivot, 1)):
        if i < 0 or i + count > len(segs):
            continue
        old = segs[i:i+count]
        source = dict(spine=[v for s in old for v in s["spine"]],
                      branches={v: bs for s in old for v, bs in s["branches"].items()})
        cost = sum(manager._seg_cost(len(s["union"]), s["sizes"]) for s in old)
        for worst, after, cuts in _local_partitions(manager, source):
            if worst >= inverse[pivot] or after >= cost:
                continue
            spans = [source["spine"][lo:hi] for lo, hi in zip((0, *cuts), cuts)]
            first, length = i, count
            if spans[0] == old[0]["spine"]:
                first += 1
                length -= 1
                spans.pop(0)
            if length and spans[-1] == old[-1]["spine"]:
                length -= 1
                spans.pop()
            if not length or len(spans) < 2:
                continue
            plans = [_layout(manager, source, part) for part in spans]
            work = sum(len(plan[3]) for plan in plans)
            if manager.repair_nodes + work > 2 * manager.active_union_size:
                continue
            peak = current + route + sum(_reserve(manager, p[0], p[3]) for p in plans)
            if peak > cap:
                continue
            # Reserve one subsequent incremental merge even after a split.
            released = sum(B2.graph_afull_parts_cpp(s["gp"])["graph_bytes"] + s["union"].nbytes
                           for s in segs[first:first+length])
            a, b = plans[:2]
            undo = _reserve(manager, a[0]+b[0], np.union1d(a[3], b[3])) + route
            if peak - released + undo + reserve > cap:
                continue
            # A one-segment split can leave a tied neighbor just as bad.
            # Compare candidates on the whole layout, including untouched spans.
            overall = max([worst] + inverse[:i] + inverse[i+count:])
            candidates.append(((overall, (after-cost)/work), first, length, plans, work))
    if not candidates:
        return False
    _, first, length, plans, work = min(candidates, key=lambda c: c[0])
    _publish(manager, first, plans, cap, count=length)
    manager.repair_nodes += work
    return True


def fund_tail_cut(manager, share, arr, version, graph_bytes):
    """Trade a crowded tail for a less costly interior merge when a cut was refused."""
    if share >= manager.s_cut or len(manager.segs) < 3:
        return False
    idx = manager._pick_coalesce_pair()
    if idx < 0 or (idx >= len(manager.segs)-2 and manager.online_policy not in ("premerge", "latency")):
        return False
    left, right = manager.segs[idx:idx+2]
    overlap = merge_overlap(manager, left, right)
    room = manager._cap_bytes() - manager.current_afull(use_actual_allocated=True)["total_bytes"]
    union = np.union1d(left["union"], right["union"])
    combined_share = min(left["min_size"], right["min_size"]) / max(1, len(union))
    # Bound damage to historical versions and avoid repeated merges for a single cut.
    freed = sum(B2.graph_afull_parts_cpp(s["gp"])["graph_bytes"] for s in (left, right))
    allow_pair = (idx < len(manager.segs)-2 and overlap <= room
                  and combined_share >= manager.s_cut / (1 + manager.beta)
                  and room + freed - manager._graph_bytes_ub(union) >= graph_bytes)
    if manager.online_policy in ("premerge", "latency"):
        planner = merge_planned
        if manager.online_policy == "latency":
            from espalier_latency import merge_latency
            planner = merge_latency
        options = {}
        if manager.reclaim_enabled:
            allow_pair = allow_pair and combined_share >= share
            options["min_share"] = share
        if not planner(manager, idx, graph_bytes, optional=True, allow_pair=allow_pair, **options):
            return False
    elif allow_pair:
        manager._coalesce_once(idx)
    else:
        return False
    reclaim_stale(manager)
    # The release may also make a previously infeasible boundary shift possible.
    # Keep enough room to admit the incoming tail after that shift.
    manager.n_repairs += int(rebalance_local(manager, reserve=graph_bytes))
    return manager._can_admit_new_seg(graph_bytes, arr, version)


def reclaim_stale(manager):
    """Spend available overlap space on dead branch IDs before allocating a new tail."""
    if not manager.n_branch_deletes:
        return
    active = manager.active_union_array()
    route = int(manager.L.espalier_routing_sizeof()) + 8 * len(manager.ver_to_seg)
    ranked = []
    for i, sg in enumerate(manager.segs):
        dead = len(np.setdiff1d(sg["union"], active, assume_unique=True))
        saved = dead * manager.dim * manager.elem_bytes
        cost = manager._graph_bytes_ub(sg["union"])
        if saved >= manager.beta * cost:
            ranked.append((saved / cost, i))
    for _, idx in sorted(ranked, reverse=True):
        old = manager.segs[idx]
        layout = _layout(manager, old, old["spine"])
        nodes = len(layout[3])
        if manager.repair_nodes + nodes > 2 * len(active):
            continue
        cap = manager._cap_bytes()
        need = _reserve(manager, layout[0], layout[3]) + route
        if manager.current_afull(use_actual_allocated=True)["total_bytes"] + need <= cap:
            _publish(manager, idx, [layout], cap)
            manager.repair_nodes += nodes
            manager.n_reclaims += 1
