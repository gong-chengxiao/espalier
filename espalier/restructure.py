"""Changes to the segment layout: splits, merges, local repartitioning, and rebuilding of segments with dead nodes.

Every change prepares its graphs, visibility structures and routing table while the old ones stay published, checks the memory of
both together against the bound, and then swaps them. A layout is a tuple (versions, spine, branches, vector ids, version sizes).
"""
import numpy as np

from . import core
from .reclaim import prune_reserve, prune_retired

GROUPS = 32     # cut positions considered per dynamic program


def _route_bytes(manager):
    """Bytes of a routing table over the live versions."""
    return int(manager.L.espalier_routing_sizeof()) + 8 * len(manager.ver_to_seg)


def _room(manager):
    """Bytes left within the memory bound."""
    return manager._cap_bytes() - manager.memory()["total_bytes"]


def _partition(manager, segment):
    """Best cut of a segment into two under the cost model, as (cost saved, spine position of the cut)."""
    spine = segment["spine"]
    groups = []
    terms = []
    bounds = np.linspace(0, len(spine), min(len(spine), GROUPS) + 1, dtype=int)
    for lo, hi in zip(bounds, bounds[1:]):
        ids = [manager.vers_data[v] for sv in spine[lo:hi]
               for v in [sv, *segment["branches"].get(sv, [])]]
        groups.append(np.unique(np.concatenate(ids)) if len(ids) > 1 else ids[0])
        terms.append(sum(max(1, len(u)) ** -manager.alpha for u in ids))
    unions = core.union_matrix(groups)
    weights = np.cumsum(terms)
    left = weights[:-1] * unions[0, :-1] ** manager.alpha
    right = (weights[-1] - weights[:-1]) * unions[1:, -1] ** manager.alpha
    j = int(np.argmin(left + right))
    before = manager._seg_cost(len(segment["union"]), segment["sizes"])
    gain = before - float(left[j] + right[j])
    return gain, int(bounds[j + 1])


def _layout(manager, old, spine):
    """Layout of the spine range `spine` with its branches."""
    branches = {v: old["branches"].get(v, []) for v in spine}
    versions = [v for sv in spine for v in [sv, *branches[sv]]]
    arrays = [manager.vers_data[v] for v in versions]
    union = np.unique(np.concatenate(arrays))
    return versions, spine, branches, union, list(map(len, arrays))


def _reserve(manager, versions, union):
    """Upper bound on the bytes of a rebuilt segment with its visibility and Python state."""
    bitmap = len(versions) * (((len(union) + 63) // 64) * 8 + 1)
    return (manager._graph_bytes_ub(union) + union.nbytes
            + int(manager.L.espalier_vis_sizeof()) + bitmap
            + manager._replacement_state_ub(versions))


def _reuse(manager, old, layout):
    """Segment that keeps the graph of `old` and gets a new visibility structure for the versions in `layout`."""
    versions, spine, branches, _, sizes = layout
    meta = core.build_visibility(spine, branches, manager.vers_data, core.graph_ids(old["gp"]))
    return dict(vers=versions, spine=spine, branches=branches, union=old["union"], sizes=sizes,
                min_size=min(sizes), gp=old["gp"], meta=meta, dirty=False)


def _state(segments, routes, table):
    """Python objects that exist twice until the prepared segments replace the old ones."""
    state = [routes, table["ver_to_vid"]]
    for sg in segments:
        state.extend([sg["vers"], sg["spine"], sg["branches"], sg["sizes"], sg["meta"]["slot_map"]])
    return state


def _publish(manager, idx, layouts, cap, count=1, reuse=None):
    """Replace `count` segments from `idx` on by one segment per layout. Layout number `reuse` keeps the old graph.

    The old segments stay published until everything is ready, and any failure leaves them unchanged.
    """
    replacements, table = [], None
    try:
        for k, layout in enumerate(layouts):
            replacements.append(_reuse(manager, manager.segs[idx], layout) if k == reuse else manager._build_new_seg(*layout))
        updated = manager.segs[:idx] + replacements + manager.segs[idx + count:]
        routes = {v: i for i, sg in enumerate(updated) for v in sg["vers"]}
        if routes.keys() != manager.ver_to_seg.keys():
            raise ValueError("The new layout changes the set of versions")
        table = core.build_routing_table(list(routes), routes, [sg["meta"] for sg in updated])
        fresh = [sg for k, sg in enumerate(replacements) if k != reuse]
        peak = manager.memory(extra_graphs=[sg["gp"] for sg in fresh],
                              extra_vis=[sg["meta"]["total_meta_bytes"] for sg in fresh],
                              extra_vis_overlap=replacements[reuse]["meta"]["total_meta_bytes"] if reuse is not None else 0,
                              extra_unions=[sg["union"] for sg in fresh], extra_routing=table["routing_bytes"],
                              extra_state=_state(replacements, routes, table))
        if peak["total_bytes"] > cap:
            raise RuntimeError("The new layout exceeded its reserved space")
        previous, old_table = manager.segs[idx:idx + count], manager.routing_tbl
        manager.segs, manager.ver_to_seg, manager.routing_tbl = updated, routes, table
        if reuse is not None:
            previous[0]["gp"] = None
        replacements, table = [], None
        manager._invalidate_retained()
        for old in previous:
            manager._free_seg(old)
        core.free_routing_table(old_table)
    finally:
        core.free_routing_table(table)
        for k, sg in enumerate(replacements):
            if k == reuse:
                sg["gp"] = None     # still owned by the published segment
            manager._free_seg(sg)


def _split_vis_bytes(manager, plans, reuse, old):
    """Exact visibility bytes of both sides of a split. The encoding size does not depend on the node order."""
    total = 0
    for k, (_, spine, branches, ids, _) in enumerate(plans):
        meta = core.build_visibility(spine, branches, manager.vers_data, old["union"] if k == reuse else ids)
        total += meta["total_meta_bytes"]
        core.free_meta(meta)
    return total


def split_with_reuse(manager):
    """Split the segment whose split saves the most modeled cost. One side keeps the old graph, and only the other is built.

    A split must leave room for undoing it by a merge and for the next reclamation.
    """
    manager.sync()
    limit = manager._cap_bytes()
    room = limit - manager.memory()["total_bytes"]
    n_global = len(manager.ver_to_seg)
    route = _route_bytes(manager)
    cleanup = 0
    if manager.n_branch_deletes:
        cleanup = max((prune_reserve(manager, len(s["union"]), s["vers"], n_global)
                       for s in manager.segs), default=0) + manager.max_release_bytes
    best = None
    for idx, old in enumerate(manager.segs):
        n = len(old["union"])
        if len(old["spine"]) < 2 or len(old["vers"]) <= 64 or n <= (1 + manager.beta) * old["min_size"]:
            continue
        g_old = core.graph_memory(old["gp"])
        restore = _reserve(manager, old["vers"], old["union"]) + route
        # With the old graph kept complete, undoing the split only restores the old visibility.
        restore_mask = (route + old["union"].nbytes + old["meta"]["total_meta_bytes"]
                        + manager._replacement_state_ub(old["vers"]))
        minimum = (2 * 16 * 4 + 9) * old["min_size"]
        # Skip the dynamic program if even the smallest side cannot fit.
        if minimum + max(cleanup, restore_mask) + route > room:
            continue
        gain, cut = _partition(manager, old)
        if gain <= 0:
            continue
        plans = [_layout(manager, old, span) for span in (old["spine"][:cut], old["spine"][cut:])]
        for reuse in (0, 1):
            kept, fresh = plans[reuse], plans[1 - reuse]
            new_n = len(fresh[3])
            saved = manager._seg_cost(n, fresh[4]) - manager._seg_cost(new_n, fresh[4])
            if saved <= 0:
                continue
            mask = int(manager.L.espalier_vis_sizeof()) + len(kept[0]) * (((n + 63) // 64) * 8 + 1)
            need = (route + _reserve(manager, fresh[0], fresh[3]) + mask
                    + manager._replacement_state_ub(kept[0]) + 5 * n)
            # Either child may serve as the destination of a later merge.
            undo = restore - min(g_old, manager._graph_bytes_bounds(fresh[3])[0])
            compact = need + max(undo, cleanup) <= room
            if not compact:
                # Leave the dead nodes in the reused graph and replace the bounds by exact visibility sizes.
                undo = restore_mask
                fresh_mask = int(manager.L.espalier_vis_sizeof()) + len(fresh[0]) * (((new_n + 63) // 64) * 8 + 1)
                extra = need - fresh_mask - mask
                if extra + max(cleanup, undo, mask, fresh_mask) > room:
                    continue
                need = extra + _split_vis_bytes(manager, plans, reuse, old)
                if need + max(undo, cleanup) > room:
                    continue
            score = (saved, gain, -need)
            if best is None or score > best[0]:
                best = score, idx, reuse, plans, new_n, compact
    if best is None:
        return False
    _, idx, reuse, plans, new_n, compact = best
    _publish(manager, idx, plans, limit, reuse=reuse)
    manager.restructured_nodes += new_n
    if compact:
        prune_retired(manager, idx + reuse)
    return True


def _growth_reserve(manager, dest, versions, union):
    """Upper bound on the bytes added when the graph of `dest` grows to `union` and serves `versions`."""
    reused = min(core.graph_memory(dest["gp"]), manager._graph_bytes_ub(union))
    return _reserve(manager, versions, union) - reused


def merge_overlap(manager, left, right):
    """Upper bound on the temporary memory of merging two adjacent segments."""
    dest = max((left, right), key=lambda s: len(s["union"]))
    union = np.union1d(left["union"], right["union"])
    return _growth_reserve(manager, dest, left["vers"] + right["vers"], union) + _route_bytes(manager)


def _growth(dest, layout):
    """The segment that `dest` becomes for `layout`, and the vectors to insert into its graph."""
    versions, spine, branches, ids, sizes = layout
    missing = np.setdiff1d(ids, dest["union"], assume_unique=True)
    return dict(vers=versions, spine=spine, branches=branches, sizes=sizes, union=np.union1d(dest["union"], missing),
                min_size=min(sizes), gp=dest["gp"], dirty=False), missing


def _publish_growth(manager, idx, count, plans):
    """Replace `count` segments from `idx` on by grown versions of some of them.

    Each plan pairs a segment with the result of _growth. Insertion appends nodes, so the visibility of the grown graph is
    prepared before any graph changes.
    """
    previous = manager.segs[idx:idx + count]
    built, table = [], None
    try:
        for dest, (sg, missing) in plans:
            gids = np.concatenate([core.graph_ids(dest["gp"]), missing]).astype(np.int32)
            sg["meta"] = core.build_visibility(sg["spine"], sg["branches"], manager.vers_data, gids)
            built.append(sg)
        updated = manager.segs[:idx] + built + manager.segs[idx + count:]
        routes = {v: i for i, sg in enumerate(updated) for v in sg["vers"]}
        if routes.keys() != manager.ver_to_seg.keys() or sum(len(s["vers"]) for s in updated) != len(routes):
            raise ValueError("The merge changes the set of versions")
        table = core.build_routing_table(list(routes), routes, [sg["meta"] for sg in updated])
        for dest, (_, missing) in plans:
            manager._insert_into_seg(dest, missing)
        old_table = manager.routing_tbl
        manager.segs, manager.ver_to_seg, manager.routing_tbl = updated, routes, table
        for dest, _ in plans:
            dest["gp"] = None
        built, table = [], None
        manager.stats["merges"] += 1
        manager.routing_dirty = False
        manager._invalidate_retained()
        for old in previous:
            manager._free_seg(old)
        core.free_routing_table(old_table)
    finally:
        core.free_routing_table(table)
        for sg in built:
            core.free_meta(sg["meta"])


def _pair_growth(manager, idx):
    """Merge of the segments idx and idx + 1 into the larger graph."""
    left, right = manager.segs[idx:idx + 2]
    dest = max((left, right), key=lambda s: len(s["union"]))
    versions = left["vers"] + right["vers"]
    ids = np.unique(np.concatenate([manager.vers_data[v] for v in versions]))
    layout = (versions, left["spine"] + right["spine"], {**left["branches"], **right["branches"]},
              ids, left["sizes"] + right["sizes"])
    return dest, _growth(dest, layout)


def _middle_boundaries(manager, middle, outer, reverse=False):
    """Score every cut of `middle` whose prefix (or suffix, if reversed) joins the segment `outer`.

    Maps the cut position to (largest inverse share, modeled cost) of the extended segment.
    """
    spine = middle["spine"][::-1] if reverse else middle["spine"]
    union = outer["union"]
    minimum = outer["min_size"]
    mass = sum(max(1, n) ** -manager.alpha for n in outer["sizes"])
    bounds = np.linspace(0, len(spine), min(GROUPS, len(spine))+1, dtype=int)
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
    """Merge the segments idx and idx + 1, or divide a middle segment between its two neighbors if that scores better and fits.

    Both options remove one graph. Scores compare the lowest share first and the modeled cost second. An optional merge may also
    be declined, in which case the function returns False.
    """
    segs = manager.segs
    pair = _pair_growth(manager, idx)
    old_cost = [manager._seg_cost(len(s["union"]), s["sizes"]) for s in segs]
    ratios = [len(s["union"])/max(1, s["min_size"]) for s in segs]
    merged = pair[1][0]
    score = (max(ratios[:idx]+ratios[idx+2:]+[len(merged["union"])/max(1, merged["min_size"])]),
             sum(old_cost[:idx]+old_cost[idx+2:]) + manager._seg_cost(len(merged["union"]), merged["sizes"]))
    room = _room(manager)
    route = _route_bytes(manager)
    options = []
    for i in (idx-1, idx):
        if i < 0 or i+3 > len(segs):
            continue
        left, middle, right = segs[i:i+3]
        if len(middle["spine"]) < 2:
            continue
        front = _middle_boundaries(manager, middle, left)
        back = _middle_boundaries(manager, middle, right, reverse=True)
        fixed_cost = sum(old_cost[:i]+old_cost[i+3:])
        fixed_ratio = max(ratios[:i]+ratios[i+3:], default=0.)
        for j in sorted(front.keys() & back.keys()):
            candidate = (max(fixed_ratio, front[j][0], back[j][0]), fixed_cost+front[j][1]+back[j][1])
            floor = max(min_share, manager.share_target / (1 + manager.beta))
            if candidate < score and not (optional and max(front[j][0], back[j][0]) > 1 / floor):
                options.append((candidate, i, j))
    best = (idx, 2, [pair])
    for _, i, j in sorted(options):
        left, middle, right = segs[i:i+3]
        src = dict(branches={**left["branches"], **middle["branches"], **right["branches"]})
        spans = [left["spine"] + middle["spine"][:j], middle["spine"][j:] + right["spine"]]
        plans = [(dest, _growth(dest, _layout(manager, src, part)))
                 for dest, part in zip((left, right), spans)]
        overlap = route + sum(_growth_reserve(manager, dest, sg["vers"], sg["union"])
                              for dest, (sg, _) in plans)
        released = core.graph_memory(middle["gp"]) + middle["union"].nbytes
        if overlap + max(0, reserve - released) > room:
            continue
        best = i, 3, plans
        break
    if best[1] == 2 and not allow_pair:
        return False
    _publish_growth(manager, *best)
    return True


def _local_partitions(manager, source):
    """Best cuts of a range into two and three segments: the lowest share first, the modeled cost second.

    Yields (largest inverse share, modeled cost, cut positions).
    """
    spine = source["spine"]
    n = min(len(spine), GROUPS)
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
    unions = core.union_matrix(groups)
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
    """Repartition the segment with the lowest share, alone or with a neighbor, and rebuild only the ranges that change."""
    manager.sync()
    segs = manager.segs
    if not segs:
        return False
    inverse = [len(s["union"]) / max(1, s["min_size"]) for s in segs]
    pivot = int(np.argmax(inverse))
    if inverse[pivot] <= 1 / manager.share_target:
        return False
    current = manager.memory()["total_bytes"]
    cap = manager._cap_bytes()
    if current + manager._graph_bytes_ub(segs[pivot]["union"]) > cap:
        return False
    route = _route_bytes(manager)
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
            if manager.restructured_nodes + work > 2 * len(manager.active_union()):
                continue
            peak = current + route + sum(_reserve(manager, p[0], p[3]) for p in plans)
            if peak > cap:
                continue
            # Leave room for one later merge.
            released = sum(core.graph_memory(s["gp"]) + s["union"].nbytes
                           for s in segs[first:first+length])
            a, b = plans[:2]
            undo = _reserve(manager, a[0]+b[0], np.union1d(a[3], b[3])) + route
            if peak - released + undo + reserve > cap:
                continue
            # Compare candidates on the whole layout, since another segment may be just as bad.
            overall = max([worst] + inverse[:i] + inverse[i+count:])
            candidates.append(((overall, (after-cost)/work), first, length, plans, work))
    if not candidates:
        return False
    _, first, length, plans, work = min(candidates, key=lambda c: c[0])
    _publish(manager, first, plans, cap, count=length)
    manager.restructured_nodes += work
    return True


def fund_tail_cut(manager, share, ids, version, graph_bytes):
    """Free memory for a new tail by merging older segments, and return whether the tail now fits."""
    if share >= manager.share_target or len(manager.segs) < 3:
        return False
    idx = manager._pick_merge_pair()
    if idx < 0:
        return False
    left, right = manager.segs[idx:idx + 2]
    room = _room(manager)
    union = np.union1d(left["union"], right["union"])
    merged_share = min(left["min_size"], right["min_size"]) / max(1, len(union))
    freed = sum(core.graph_memory(s["gp"]) for s in (left, right))
    # Merge a whole pair only if it frees enough and its versions keep a fair share.
    allow_pair = (idx < len(manager.segs) - 2 and merge_overlap(manager, left, right) <= room
                  and merged_share >= max(share, manager.share_target / (1 + manager.beta))
                  and room + freed - manager._graph_bytes_ub(union) >= graph_bytes)
    if not merge_planned(manager, idx, graph_bytes, optional=True, allow_pair=allow_pair, min_share=share):
        return False
    rebuild_stale(manager)
    manager.stats["repairs"] += int(rebalance_local(manager, reserve=graph_bytes))
    return manager._can_admit_new_seg(graph_bytes, ids, version)


def rebuild_stale(manager):
    """Rebuild segments whose dead nodes waste much memory, if the rebuilt graph fits next to the old one."""
    if not manager.n_branch_deletes:
        return
    active = manager.active_union()
    ranked = []
    for i, sg in enumerate(manager.segs):
        dead = len(np.setdiff1d(sg["union"], active, assume_unique=True))
        saved = dead * manager.dim * manager.elem_bytes
        cost = manager._graph_bytes_ub(sg["union"])
        if saved >= manager.beta * cost:
            ranked.append((saved / cost, i))
    for _, idx in sorted(ranked, reverse=True):
        layout = _layout(manager, manager.segs[idx], manager.segs[idx]["spine"])
        nodes = len(layout[3])
        if manager.restructured_nodes + nodes > 2 * len(active):
            continue
        if _reserve(manager, layout[0], layout[3]) + _route_bytes(manager) <= _room(manager):
            _publish(manager, idx, [layout], manager._cap_bytes())
            manager.restructured_nodes += nodes
            manager.stats["rebuilds"] += 1
