"""Initial layout: divide the spine into ranges, one graph per range, under a memory bound.

A branch version always follows the spine version it descends from, so the search is over ranges of the spine. Each range costs the
size of the union of its versions. The Min-Max objective maximizes the smallest share |version| / |union| of any version. With query
weights, the objective is the expected cost, in which searching a version costs (1 / share) ** alpha.
"""
from __future__ import annotations
from typing import Dict, List, Optional

import numpy as np

from . import core


def _inputs(spine: List[str], branches: Dict[str, List[str]], vers: Dict[str, np.ndarray]):
    """Union sizes of all ranges, and per spine position its versions."""
    groups = [[sv, *branches.get(sv, [])] for sv in spine]
    sets = [vers[g[0]] if len(g) == 1 else np.unique(np.concatenate([vers[v] for v in g])) for g in groups]
    return groups, core.union_matrix(sets)


def minmax_ranges(spine, branches, vers, max_nodes: int) -> List[tuple]:
    """Ranges (first, last) that maximize the smallest share with at most `max_nodes` graph nodes."""
    groups, U = _inputs(spine, branches, vers)
    n = len(spine)
    sizes = np.array([min(len(vers[v]) for v in g) for g in groups], dtype=np.int64)
    smallest = np.zeros((n, n), dtype=np.int64)
    for l in range(n):
        smallest[l, l:] = np.minimum.accumulate(sizes[l:])
    return core.solve_minmax(U, smallest, max_nodes)["ranges"]


def weighted_ranges(spine, branches, vers, max_nodes: int, weights: Dict[str, float], alpha: float = 0.85) -> List[tuple]:
    """Ranges (first, last) that minimize the expected search cost when version v is queried with weight weights[v]."""
    groups, U = _inputs(spine, branches, vers)
    terms = np.array([sum(weights.get(v, 0.0) * len(vers[v]) ** -alpha for v in g) for g in groups])
    return core.solve_weighted(U, terms, max_nodes, alpha)["ranges"]


def plan(manager, spine: List[str], branches: Dict[str, List[str]], vers: Dict[str, np.ndarray],
         weights: Optional[Dict[str, float]] = None) -> List[List[str]]:
    """The spine versions of each segment, for the best layout that fits the memory bound of `manager`.

    No graph is built. Graph sizes come from their upper bounds, and visibility sizes are exact.
    """
    everything = np.unique(np.concatenate(list(vers.values())))
    bound = manager._bound_range(everything)[0]
    n_versions = len(vers)
    fixed = (len(everything) * manager.dim * manager.elem_bytes + int(manager.L.espalier_routing_sizeof()) + 8 * n_versions
             + int(manager.L.espalier_branch_reg_bytes(manager.branch_reg))
             + manager._replacement_state_ub(list(vers), n_versions))

    def cost(segments):
        total = fixed
        for part in segments:
            names = [v for sv in part for v in [sv, *branches.get(sv, [])]]
            ids = np.unique(np.concatenate([vers[v] for v in names]))
            meta = core.build_visibility(part, branches, vers, ids)
            total += manager._graph_bytes_ub(ids) + ids.nbytes + meta["total_meta_bytes"]
            core.free_meta(meta)
        return total

    max_nodes = max(len(everything), int((bound - fixed) / (4 * (2 * 16 + 2) + 9)))
    while True:
        ranges = (minmax_ranges(spine, branches, vers, max_nodes) if weights is None
                  else weighted_ranges(spine, branches, vers, max_nodes, weights, manager.alpha))
        segments = [spine[lo:hi + 1] for lo, hi in ranges]
        if len(segments) == 1 or cost(segments) <= bound:
            return segments
        if max_nodes <= len(everything):
            return [list(spine)]
        max_nodes = max(len(everything), int(0.97 * max_nodes))
