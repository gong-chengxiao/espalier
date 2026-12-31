"""Online maintenance: routes, visibility and the memory bound after every kind of layout change."""
from contextlib import closing
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from espalier import core, reclaim, restructure
from espalier.manager import Manager
from synthetic import fixture


def span(start, n=800):
    return np.arange(start, start + n, dtype=np.int32)


class ManagerTest(unittest.TestCase):
    def setUp(self):
        self.X = np.random.default_rng(42).standard_normal((3000, 384), dtype=np.float32)

    def manager(self, beta=0.20, share_target=0.72, X=None):
        m = Manager(self.X if X is None else X, beta, share_target)
        self.addCleanup(m.close)
        return m

    def crowded(self, beta=0.20):
        """Five drifting versions that share one segment."""
        m = self.manager(beta, 0.1)
        with patch.object(m, "_can_admit_new_seg", return_value=False):
            for i in range(5):
                m.append_spine(str(i), span(150 * i))
        self.assertEqual(len(m.segs), 1)
        return m

    def check(self, m, bound=True):
        """Every version is routed to a segment in which it sees exactly its own vectors."""
        self.assertEqual(m.vers_data.keys(), m.ver_to_seg.keys())
        self.assertEqual(m.vers_data.keys(), m.routing_tbl["ver_to_vid"].keys())
        for i, sg in enumerate(m.segs):
            ids = core.graph_ids(sg["gp"])
            np.testing.assert_array_equal(np.sort(ids), sg["union"])
            self.assertEqual(m.L.espalier_check_remap(sg["gp"]), 0)
            self.assertEqual(sorted(sg["vers"]), sorted([*sg["spine"], *(b for names in sg["branches"].values() for b in names)]))
            for v, size in zip(sg["vers"], sg["sizes"]):
                self.assertEqual(m.ver_to_seg[v], i)
                self.assertEqual(size, len(m.vers_data[v]))
                np.testing.assert_array_equal(np.sort(ids[core.visible_nodes(sg["meta"], v, len(ids))]), m.vers_data[v])
        np.testing.assert_array_equal(m.active_union(), np.unique(np.concatenate(list(m.vers_data.values()))))
        if bound:
            total = m.memory()["total_bytes"]
            if total > m._cap_bytes():      # a lower bound of the memory bound, which needs no reference graph
                self.assertLessEqual(total, m._bound_from(m.union_graph_bytes(m.active_union())))

    # ---------------------------------------------------------------- whole histories
    def replay(self, scope, delete):
        m = self.manager(X=scope["X"])
        for i, v in enumerate(scope["spine"]):
            m.append_spine(v, scope["vers"][v])
            for b in scope["branches"][v]:
                m.add_branch(b, v, scope["vers"][b])
            if delete and i >= 2:
                m.delete_branch(scope["branches"][scope["spine"][i - 2]][1])
            self.check(m)
        return m

    def test_linear_history(self):
        m = self.replay(fixture(False), False)
        self.assertGreater(m.stats["tails"], 0)
        self.assertGreater(m.stats["merges"], 0)

    def test_history_with_branches(self):
        m = self.replay(fixture(True), True)
        self.assertGreater(m.stats["merges"], 0)
        self.assertGreater(m.stats["reclaimed_nodes"], 0)
        doomed = [v for sv in fixture(True)["spine"][:20] for v in [sv, *fixture(True)["branches"][sv]] if v in m.ver_to_seg]
        m.delete_history(doomed)
        self.assertGreater(m.stats["rebuilds"], 0)
        self.assertEqual(len(m.retained_union()), len(m.active_union()))
        self.check(m)

    # ---------------------------------------------------------------- branches and reclamation
    def test_branch_forks_from_branch(self):
        m = self.crowded()
        m.add_branch("parent", "1", span(155))
        m.add_branch("child", "parent", span(160))
        m.add_branch("grandchild", "child", span(165))
        self.assertEqual(m.segs[m.ver_to_seg["1"]]["branches"]["1"], ["parent", "child", "grandchild"])
        self.check(m, bound=False)
        m.delete_branch("parent")
        self.check(m, bound=False)
        self.assertEqual({m.ver_to_seg[v] for v in ("child", "grandchild")}, {m.ver_to_seg["1"]})

    def test_a_shared_vector_survives_until_its_last_owner_is_gone(self):
        m = self.manager()
        m.append_spine("s", span(0, 1500))
        m.add_branch("one", "s", span(10, 1500))
        m.add_branch("two", "s", span(15, 1500))
        m.delete_branch("one")
        self.assertEqual(m.stats["reclaimed_nodes"], 0)
        m.delete_branch("two")
        self.assertEqual(m.stats["reclaimed_nodes"], 15)
        self.assertEqual(len(m.retained_union()), 1500)
        self.check(m)
        m.append_spine("next", span(10, 1500))
        self.check(m)

    def test_segments_reclaim_independently(self):
        m = self.manager()
        m.append_spine("s", span(0, 1500))
        m.append_spine("shift", span(500, 1500))
        self.assertEqual(len(m.segs), 2)
        m.add_branch("b", "s", span(25, 1500))
        m.delete_branch("b")
        self.check(m)
        self.assertIn(1524, m.active_union())                   # still owned by "shift"
        self.assertNotIn(1524, m.segs[0]["union"])

    def test_interval_encoding_with_branches(self):
        m = self.manager()
        full = span(0, 1500)
        for i in range(66):
            m.append_spine(f"s{i}", full if i % 2 else full[1:])
        m.add_branch("sparse", "s65", np.r_[full[2:], [2051, 2999]])
        m.add_branch("shared", "s65", np.r_[full[1:], [2051]])
        self.assertEqual(m.segs[0]["meta"]["mode"], "twotier16")
        self.check(m)
        m.delete_branch("sparse")
        self.check(m)
        self.assertEqual([x in m.active_union() for x in (2051, 2999)], [True, False])
        m.delete_branch("shared")
        self.check(m)
        self.assertNotIn(2051, m.active_union())

    def test_reclamation_without_room_or_with_a_failure(self):
        m = self.manager()
        m.append_spine("s", span(0, 1500))
        m.add_branch("tmp", "s", span(32, 1500))
        with patch("espalier.manager.prune_retired", return_value=0):
            m.delete_branch("tmp")
        table = m.routing_tbl["rt_ptr"]
        with patch.object(m, "_cap_bytes", return_value=m.memory()["total_bytes"]):
            self.assertEqual(reclaim.prune_retired(m, 0), 0)
        with patch.object(core, "build_routing_table", side_effect=RuntimeError("route")):
            with self.assertRaisesRegex(RuntimeError, "route"):
                reclaim.prune_retired(m, 0)
        self.assertEqual(m.routing_tbl["rt_ptr"], table)
        self.check(m)
        self.assertEqual(reclaim.prune_retired(m, 0), 32)
        self.check(m)

    # ---------------------------------------------------------------- layout changes
    def test_local_partitions_are_optimal(self):
        m = self.crowded(beta=0.45)
        m.add_branch("child", "2", span(301))
        source = m.segs[0]
        spine = source["spine"]

        def plans(cuts):
            return [restructure._layout(m, source, spine[i:j]) for i, j in zip((0, *cuts), cuts)]

        def score(parts):
            return max(len(p[3]) / min(p[4]) for p in parts), sum(m._seg_cost(len(p[3]), p[4]) for p in parts)

        choices = list(restructure._local_partitions(m, source))
        for k, (worst, cost, cuts) in enumerate(choices, 2):
            best = min(score(plans((*c, len(spine)))) for c in combinations(range(1, len(spine)), k - 1))
            np.testing.assert_allclose((worst, cost), best)
            np.testing.assert_allclose(score(plans(cuts)), best)
        restructure._publish(m, 0, plans((2, 5)), np.inf)
        restructure._publish(m, 0, plans(choices[-1][2]), np.inf, count=2)
        self.assertEqual(len(m.segs), 3)
        self.assertEqual(m.ver_to_seg["child"], m.ver_to_seg["2"])
        self.check(m, bound=False)

    def test_split_reuses_one_graph(self):
        for tight in (False, True):
            m = self.manager()
            with patch.object(m, "_can_admit_new_seg", return_value=False), \
                    patch("espalier.manager.fund_tail_cut", return_value=False), \
                    patch("espalier.manager.rebalance_local", return_value=False), \
                    patch("espalier.manager.split_with_reuse", return_value=False):
                for i in range(72):
                    m.append_spine(f"s{i}", span(0 if i < 36 else 520, 1500))
                m.add_branch("child", "s2", span(5, 1500))
            self.assertEqual(len(m.segs), 1)
            graph, table = m.segs[0]["gp"], m.routing_tbl["rt_ptr"]
            with patch.object(m, "_cap_bytes", return_value=m.memory()["total_bytes"]):
                self.assertFalse(restructure.split_with_reuse(m))
            with patch.object(core, "build_routing_table", side_effect=RuntimeError("route")):
                with self.assertRaisesRegex(RuntimeError, "route"):
                    restructure.split_with_reuse(m)
            self.assertEqual((m.segs[0]["gp"], m.routing_tbl["rt_ptr"]), (graph, table))
            self.check(m)
            if tight:
                # Without credit for reusing a graph on undo, the split fits only with exact visibility sizes.
                cap, bounds = m._cap_bytes(), m._graph_bytes_bounds
                with patch.object(m, "_cap_bytes", return_value=cap), \
                        patch.object(m, "_graph_bytes_bounds", side_effect=lambda u: (0, bounds(u)[1])):
                    self.assertTrue(restructure.split_with_reuse(m))
            else:
                self.assertTrue(restructure.split_with_reuse(m))
            self.assertEqual(len(m.segs), 2)
            self.assertIn(graph, [s["gp"] for s in m.segs])
            self.assertEqual(m.ver_to_seg["s2"], m.ver_to_seg["child"])
            self.check(m)
            m.delete_branch("child")
            m.append_spine("after", span(530, 1500))
            self.check(m)

    def test_cut_scores_match_a_direct_computation(self):
        for n in (7, 37):                                       # more versions than groups, and fewer
            ids = {v: np.arange(v, v + 100, dtype=np.int32) for v in range(n)}
            ids["branch"] = np.arange(16, 88, dtype=np.int32)
            m = SimpleNamespace(vers_data=ids, alpha=0.85)
            middle = dict(spine=list(range(n)), branches={3: ["branch"]})
            left = dict(union=np.r_[ids[0], 999], min_size=100, sizes=[100])
            right = dict(union=ids[n - 1], min_size=100, sizes=[100])
            front = restructure._middle_boundaries(m, middle, left)
            back = restructure._middle_boundaries(m, middle, right, reverse=True)
            self.assertEqual(len(front), min(n, 32) - 1)
            self.assertEqual(front.keys(), back.keys())
            for j in front:
                for outer, part, score in ((left, range(j), front[j]), (right, range(j, n), back[j])):
                    arrays = [ids[v] for sv in part for v in [sv, *middle["branches"].get(sv, [])]]
                    size = len(np.unique(np.concatenate([outer["union"], *arrays])))
                    sizes = [*outer["sizes"], *map(len, arrays)]
                    np.testing.assert_allclose(score, (size / min(sizes), sum((size / k) ** 0.85 for k in sizes)))

    def test_merge_divides_a_middle_segment(self):
        scope = fixture(True)
        m = self.manager(X=scope["X"])
        for v in scope["spine"][:9]:
            m.append_spine(v, scope["vers"][v])
            for b in scope["branches"][v]:
                m.add_branch(b, v, scope["vers"][b])
        self.assertGreaterEqual(len(m.segs), 3)
        graphs, table = [s["gp"] for s in m.segs], m.routing_tbl["rt_ptr"]
        with patch.object(m, "_cap_bytes", return_value=m.memory()["total_bytes"]):
            self.assertFalse(restructure.merge_planned(m, 0, optional=True, allow_pair=False))
        with patch.object(core, "build_routing_table", side_effect=RuntimeError("route")):
            with self.assertRaisesRegex(RuntimeError, "route"):
                restructure.merge_planned(m, 0)
        self.assertEqual(table, m.routing_tbl["rt_ptr"])
        self.check(m)
        with patch.object(m, "_cap_bytes", return_value=10 ** 9):
            while len(m.segs) > 1:
                restructure.merge_planned(m, 0)
                self.assertTrue({s["gp"] for s in m.segs} <= set(graphs))        # no graph is built from scratch
                self.check(m, bound=False)


if __name__ == "__main__":
    unittest.main()
