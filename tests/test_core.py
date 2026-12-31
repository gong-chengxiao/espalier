"""Native building blocks: graphs, visibility encodings, layout programs, reclamation."""
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from espalier import core, layout
from espalier.core import c_i32


def random_history(rng, n_spine, universe):
    """Membership of every version as a boolean mask over `universe` ids."""
    cur, vers, spine, branches = rng.random(universe) < 0.6, {}, [], {}
    for i in range(n_spine):
        cur = cur ^ (rng.random(universe) < rng.choice([0.0, 0.02, 0.3]))
        v = f"s{i}"
        spine.append(v)
        vers[v], branches[v] = np.flatnonzero(cur).astype(np.int32), []
        for b in range(int(rng.integers(0, 3))):
            name = f"{v}-b{b}"
            branches[v].append(name)
            vers[name] = np.flatnonzero(cur ^ (rng.random(universe) < 0.1)).astype(np.int32)
    return spine, branches, vers


class CoreTest(unittest.TestCase):
    def test_both_encodings_match_the_versions(self):
        rng = np.random.default_rng(1)
        for n in (7, 65, 1000):
            for n_spine in (1, 9, 70):
                spine, branches, vers = random_history(rng, n_spine, n)
                node_ids = rng.permutation(n).astype(np.int32)
                for mode in ("dense", "twotier16", None):
                    meta = core.build_visibility(spine, branches, vers, node_ids, mode)
                    for v, ids in vers.items():
                        seen = np.sort(node_ids[core.visible_nodes(meta, v, n)])
                        np.testing.assert_array_equal(seen, ids)
                    core.free_meta(meta)

    def test_overflow_of_the_interval_table(self):
        n = 70_000                      # more nodes with two intervals than a 16-bit index can address
        ids = np.arange(n, dtype=np.int32)
        vers = dict(a=ids, b=ids[:1], c=ids, d=ids[::2], branch=ids[1000:])
        meta = core.build_visibility(list("abcd"), dict(c=["branch"]), vers, ids, "twotier16")
        for v in vers:
            np.testing.assert_array_equal(np.flatnonzero(core.visible_nodes(meta, v, n)), vers[v])
        core.free_meta(meta)

    def test_large_ids(self):
        ids = np.array([5, 11_000_000, 7, 12_000_000], dtype=np.int32)
        meta = core.build_visibility(["a", "b"], {}, dict(a=np.array([5, 7]), b=np.array([7, 9, 12_000_000])), ids)
        self.assertEqual(core.visible_nodes(meta, "a", 4).tolist(), [True, False, True, False])
        self.assertEqual(core.visible_nodes(meta, "b", 4).tolist(), [False, False, True, True])
        core.free_meta(meta)

    def test_graph_memory_lies_within_its_bounds(self):
        from espalier.manager import Manager
        rng = np.random.default_rng(2)
        X = rng.standard_normal((5000, 16), dtype=np.float32)
        m = Manager(X)
        for n in (1, 2, 50, 3000):
            ids = np.sort(rng.choice(len(X), n, replace=False)).astype(np.int32)
            gp, _ = core.build_graph(X, ids)
            low, high = m._graph_bytes_bounds(ids)
            self.assertLessEqual(low, core.graph_memory(gp))
            self.assertLessEqual(core.graph_memory(gp), high)
            m.L.espalier_graph_free(gp)
        m.close()

    def test_layouts_against_all_partitions(self):
        rng = np.random.default_rng(3)
        for _ in range(6):
            spine, branches, vers = random_history(rng, 8, 400)
            groups = [[s, *branches[s]] for s in spine]
            size = lambda l, r: len(np.unique(np.concatenate([vers[v] for g in groups[l:r + 1] for v in g])))
            limit = int(size(0, 7) * 1.8)
            weights = {v: float(rng.random()) for v in vers}

            def share(parts):
                return min(len(vers[v]) / size(l, r) for l, r in parts for g in groups[l:r + 1] for v in g)

            def cost(parts):
                return sum(weights[v] * (size(l, r) / len(vers[v])) ** 0.85 for l, r in parts for g in groups[l:r + 1] for v in g)

            options = []
            for k in range(8):
                for cuts in combinations(range(1, 8), k):
                    edges = (0, *cuts, 8)
                    parts = [(a, b - 1) for a, b in zip(edges, edges[1:])]
                    options.append((sum(size(l, r) for l, r in parts), cost(parts), share(parts)))
            found = layout.minmax_ranges(spine, branches, vers, limit)
            self.assertLessEqual(sum(size(l, r) for l, r in found), limit)
            self.assertAlmostEqual(share(found), max(x[2] for x in options if x[0] <= limit), delta=1e-3)
            # The weighted program minimizes cost + price * nodes for the best price, so compare with the layouts that some price
            # selects. They form the lower convex hull of (nodes, cost).
            hull = []
            for x, y, _ in sorted(options):
                while len(hull) > 1 and ((hull[-1][0] - hull[-2][0]) * (y - hull[-2][1])
                                         <= (hull[-1][1] - hull[-2][1]) * (x - hull[-2][0])):
                    hull.pop()
                hull.append((x, y))
            found = layout.weighted_ranges(spine, branches, vers, limit, weights)
            self.assertLessEqual(sum(size(l, r) for l, r in found), limit)
            self.assertLessEqual(cost(found), min(y for x, y in hull if x <= limit) * (1 + 1e-9))

    def test_reclaiming_keeps_the_links_between_survivors(self):
        rng = np.random.default_rng(4)
        X = rng.standard_normal((2000, 32), dtype=np.float32)
        gp, ids = core.build_graph(X, np.arange(2000, dtype=np.int32))
        L = core.lib()
        bad = np.zeros(2000, dtype=np.int32)
        self.assertLess(L.espalier_reclaim_nodes(gp, bad.ctypes.data_as(c_i32), 2000, 1900), 0)
        keep = rng.random(2000) < 0.9
        remap = np.full(2000, -1, dtype=np.int32)
        remap[keep] = np.arange(keep.sum())
        before = core.graph_memory(gp)
        self.assertEqual(L.espalier_reclaim_nodes(gp, remap.ctypes.data_as(c_i32), 2000, int(keep.sum())), 1)
        self.assertEqual(L.espalier_check_remap(gp), 0)
        self.assertEqual(core.graph_memory(gp), before)          # capacity is kept until the next insertion
        np.testing.assert_array_equal(core.graph_ids(gp), ids[keep])
        L.espalier_graph_free(gp)


if __name__ == "__main__":
    unittest.main()
