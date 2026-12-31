"""Observed search work and bounded pre-merge DP for the single-writer manager."""
from dataclasses import dataclass
from math import log1p
from time import perf_counter

import numpy as np

import espalier as B2
from espalier_repair import _growth, _layout, _pair_growth, _publish_growth, _reserve


@dataclass(frozen=True)
class SearchCost:
    nodes: int
    plain: float
    penalty: float

    def project(self, n, sizes):
        """Relative work from graph growth and expected filtering per visible hit."""
        base = self.plain * log1p(n) / log1p(self.nodes)
        return base * (1. + self.penalty * (n / np.maximum(1, sizes) - 1.))


def _measure(manager):
    """Probe only resident graphs with observed IDs, without consulting any query split."""
    from common import run_segment_search_once, run_uk_search_once

    started = perf_counter()
    active = manager.active_union_array()
    nq = min(len(active), 8)
    q = np.ascontiguousarray(manager.X[active[np.linspace(0, len(active)-1, nq, dtype=int)]])
    ids = np.empty((nq, 10), dtype=np.int32)
    dist = np.empty_like(ids, dtype=np.float32)
    nd = np.empty(nq, dtype=np.uint64)
    seconds = np.empty(nq, dtype=np.float64)
    args = (96, 10, ids, dist, nd, seconds, 1)
    work = 0
    models = []
    for s in manager.segs:
        n = len(s["union"])
        run_uk_search_once(s["gp"], manager.X, q, *args)
        work += int(nd.sum())
        plain = max(1., float(nd.mean()))
        # Least squares through the unfiltered observation. Shrink a noisy
        # near-full-share estimate toward the mean of the other live graphs.
        xy, xx = 0., 0.
        for j in np.linspace(0, len(s["vers"])-1, min(4, len(s["vers"])), dtype=int):
            v = s["vers"][j]
            run_segment_search_once(s["gp"], manager.X, q, s["meta"], v, *args)
            work += int(nd.sum())
            x = n / max(1, len(manager.vers_data[v])) - 1.
            xy += x * (nd.mean() / plain - 1.)
            xx += x*x
        models.append((n, plain, xy, xx))
    elapsed = perf_counter()-started
    manager.cum_dist_comps += work
    manager.cum_maint_s += elapsed
    pooled_xx = sum(m[3] for m in models)
    pooled = max(0., sum(m[2] for m in models)/pooled_xx) if pooled_xx else 1.
    prior = manager.beta**2
    costs = [SearchCost(n, plain, float(max(0., (xy+prior*pooled)/max(1e-12, xx+prior))))
             for n, plain, xy, xx in models]
    return costs, work, elapsed


def _score(parts):
    values = np.concatenate(parts)
    return float((np.median(values) + values.mean()) / 2)


def _windows(manager, start, width, costs):
    """DP over interior groups, with outer graphs anchored and one graph dropped.

    Each state keeps feasible prefixes ending at the same boundary. A scalar
    best prefix cannot represent a median. Keep all paths on this bounded grid,
    caching the per-span work vectors shared by different paths.
    """
    segs = manager.segs[start:start+width]
    offsets = [0]
    groups, sizes, ends = [], [], []
    for s in segs[1:-1]:
        spine = s["spine"]
        grid = np.linspace(0, len(spine), min(32//(width-2), len(spine))+1, dtype=int)
        base = ends[-1] if ends else 0
        for lo, hi in zip(grid, grid[1:]):
            arrays = [manager.vers_data[v] for sv in spine[lo:hi]
                      for v in [sv, *s["branches"].get(sv, [])]]
            groups.append(np.unique(np.concatenate(arrays)))
            sizes.append(np.asarray(list(map(len, arrays))))
            ends.append(base + int(hi))
        offsets.append(len(groups))
    n = len(groups)
    if n < width-1:
        return
    tables = []
    for s in segs:
        novel = [np.setdiff1d(a, s["union"], assume_unique=True) for a in groups]
        table, _, _ = B2.compute_union_matrix_cpp(novel)
        tables.append(table+len(s["union"]))
    fixed = [m.project(len(s["union"]), s["sizes"])
             for i, (s, m) in enumerate(zip(manager.segs, costs)) if not start <= i < start+width]
    cache = {}
    floor = manager.s_cut / (1+manager.beta)

    def span(anchor, lo, hi):
        key = anchor, lo, hi
        if key not in cache:
            pieces = sizes[lo:hi]
            if anchor in (0, width-1):
                pieces = [*pieces, np.asarray(segs[anchor]["sizes"])]
            lengths = np.concatenate(pieces)
            nodes = int(tables[anchor][lo, hi-1])
            cache[key] = (costs[start+anchor].project(nodes, lengths)
                          if min(lengths) >= floor*nodes else None)
        return cache[key]

    for drop in range(1, width-1):
        anchors = [a for a in range(width) if a != drop]
        paths = {0: [((), [])]}
        for k, anchor in enumerate(anchors):
            last = k == len(anchors)-1
            nxt = {}
            for lo, prefixes in paths.items():
                for hi in ([n] if last else range(lo+1, n-(len(anchors)-k-2))):
                    if 0 < anchor < width-1 and (lo >= offsets[anchor] or hi <= offsets[anchor-1]):
                        continue  # an interior graph keeps at least one of its original groups
                    values = span(anchor, lo, hi)
                    if values is None:
                        continue
                    for cuts, vectors in prefixes:
                        nxt.setdefault(hi, []).append((cuts+(ends[hi-1],), vectors+[values]))
            paths = nxt
        for cuts, vectors in paths.get(n, []):
            yield _score(fixed+vectors), start, width, drop, cuts[:-1]


def _materialize(manager, option):
    _, start, width, drop, cuts = option
    segs = manager.segs[start:start+width]
    source = dict(branches={k: bs for s in segs for k, bs in s["branches"].items()})
    middle = [v for s in segs[1:-1] for v in s["spine"]]
    spans = [middle[lo:hi] for lo, hi in zip((0, *cuts), (*cuts, len(middle)))]
    spans[0] = segs[0]["spine"] + spans[0]
    spans[-1] = spans[-1] + segs[-1]["spine"]
    keep = [s for i, s in enumerate(segs) if i != drop]
    plans = [(s, _growth(s, _layout(manager, source, part))) for s, part in zip(keep, spans)]
    overlap = int(manager.L.espalier_routing_sizeof()) + 8 * len(manager.ver_to_seg)
    for dest, (sg, _) in plans:
        overlap += (_reserve(manager, sg["vers"], sg["union"])
                    - B2.graph_afull_parts_cpp(dest["gp"])["graph_bytes"])
    old = segs[drop]
    released = B2.graph_afull_parts_cpp(old["gp"])["graph_bytes"] + old["union"].nbytes
    return plans, int(overlap), int(released)


def merge_latency(manager, idx, reserve=0, *, optional=False, allow_pair=True):
    """Compare a pair and all anchored three- and four-segment neighborhoods."""
    started = perf_counter()
    segs = manager.segs
    pair = _pair_growth(manager, idx)
    models, probes, probe_s = _measure(manager)
    merged = pair[1][0]
    anchor = idx if pair[0] is segs[idx] else idx+1
    pair_score = _score([models[anchor].project(len(merged["union"]), merged["sizes"])] +
                        [m.project(len(s["union"]), s["sizes"]) for i, (m, s) in enumerate(zip(models, segs))
                         if i not in (idx, idx+1)])
    room = manager._cap_bytes() - manager.current_afull(use_actual_allocated=True)["total_bytes"]
    options = []
    counts = {}
    for width in (3, 4):
        before = len(options)
        for start in range(max(0, idx+2-width), min(idx, len(segs)-width)+1):
            options.extend(_windows(manager, start, width, models))
        counts[str(width)] = len(options)-before
    event = dict(pair=idx, pair_score=pair_score, candidates=counts, room=int(room), rejected_space=0,
                 rejected_score=sum(o[0] >= pair_score for o in options), probe_distances=probes,
                 probe_seconds=probe_s, action="pair" if allow_pair else "defer",
                 model=[vars(m) for m in models])
    best = (idx, 2, [pair]) if allow_pair else None
    for option in sorted(options):
        score, start, width, drop, cuts = option
        if score >= pair_score:
            break
        plans, overlap, released = _materialize(manager, option)
        if overlap + max(0, reserve-released) > room:
            event["rejected_space"] += 1
            continue
        best = (start, width, plans)
        event.update(action="redistribute", start=start, width=width, drop=drop, cuts=cuts,
                     planned_score=score, overlap_ub=overlap)
        break
    event["planning_seconds"] = perf_counter()-started
    before = manager.cum_dist_comps
    if best:
        _publish_growth(manager, *best)
    event["insert_distances"] = manager.cum_dist_comps-before
    if manager.premerge_observer is not None:
        manager.premerge_observer(event)
    return best is not None
