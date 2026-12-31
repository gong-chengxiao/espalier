"""Safety and visibility checks for opt-in online policies."""
from contextlib import closing
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ("tests", "bench", "src")]
import espalier_repair as repair
import espalier as B2
from common import LiveOnlineManager


class OnlineRepairTest(unittest.TestCase):
    def setUp(self):
        self.X = np.random.default_rng(42).standard_normal((1800, 384), dtype=np.float32)

    def manager(self, beta=0.20):
        # Keep one segment until the test requests a repair.
        mgr = LiveOnlineManager(self.X, 384, beta, 0.1, threads=1)
        self.addCleanup(mgr.close)
        for i in range(5):
            mgr.append_spine(str(i), np.arange(i*150, 800+i*150, dtype=np.int32))
        self.assertEqual(len(mgr.segs), 1)
        return mgr

    def assert_visible(self, mgr):
        self.assertEqual(mgr.vers_data.keys(), mgr.ver_to_seg.keys())
        self.assertEqual(mgr.vers_data.keys(), mgr.routing_tbl["ver_to_vid"].keys())
        for i, sg in enumerate(mgr.segs):
            n = mgr.L.l3_graph_n(sg["gp"])
            gids = np.empty(n, dtype=np.int32)
            deleted = np.empty(n, dtype=np.uint8)
            mgr.L.l3_graph_info(sg["gp"], gids.ctypes.data_as(B2.c_i32), deleted.ctypes.data_as(B2.c_u8))
            meta = sg["meta"]
            for v in sg["vers"]:
                self.assertEqual(mgr.ver_to_seg[v], i)
                mask = np.zeros(n, dtype=np.uint8)
                slot = meta["slot_map"].get(v, 0)
                rc = mgr.L.espalier_vis_fill_u8_filter(meta["vis_ptr"], slot, mask.ctypes.data_as(B2.c_u8), n)
                self.assertEqual(rc, 0)
                np.testing.assert_array_equal(np.sort(gids[mask != 0]), mgr.vers_data[v])

    def test_split_and_undo_with_deletion(self):
        mgr = self.manager()
        mgr.add_branch("rollout", "1", np.arange(160, 960, dtype=np.int32))
        mgr.add_branch("temp", "4", np.arange(630, 1430, dtype=np.int32))
        mgr.delete_branch("temp")
        self.assertTrue(repair.repair_one_segment(mgr))
        self.assertEqual(len(mgr.segs), 2)
        self.assertEqual(mgr.ver_to_seg["1"], mgr.ver_to_seg["rollout"])
        self.assert_visible(mgr)
        mgr.delete_branch("rollout")
        mgr.append_spine("5", np.arange(750, 1550, dtype=np.int32))
        self.assert_visible(mgr)
        mgr._coalesce_once(0)
        self.assert_visible(mgr)
        self.assertLessEqual(mgr.op_peak_afull_ratio, 1.2)
        self.assertFalse(mgr.cap_ever_exceeded_steady or mgr.cap_ever_exceeded_during_op)

    def test_branch_forks_from_branch(self):
        mgr = self.manager()
        # parent forks from spine version 1, child from parent, grandchild from child
        mgr.add_branch("parent", "1", np.arange(155, 955, dtype=np.int32))
        mgr.add_branch("child", "parent", np.arange(160, 960, dtype=np.int32))
        mgr.add_branch("grandchild", "child", np.arange(165, 965, dtype=np.int32))
        seg = mgr.segs[mgr.ver_to_seg["1"]]
        self.assertEqual(seg["branches"]["1"], ["parent", "child", "grandchild"])
        self.assertEqual(seg["branches"]["4"], [])
        self.assert_visible(mgr)
        # deleting the parent leaves its descendants intact
        mgr.delete_branch("parent")
        self.assert_visible(mgr)
        # a split keeps the descendants with their spine version
        self.assertTrue(repair.repair_one_segment(mgr))
        self.assertEqual(len(mgr.segs), 2)
        for v in ("child", "grandchild"):
            self.assertEqual(mgr.ver_to_seg[v], mgr.ver_to_seg["1"])
        self.assert_visible(mgr)

    def test_refuse_before_build_when_room_is_tight(self):
        mgr = self.manager(beta=0.08)
        original = mgr.routing_tbl["rt_ptr"]
        with patch.object(mgr, "_build_new_seg", side_effect=AssertionError):
            self.assertFalse(repair.repair_one_segment(mgr))
        self.assertEqual(original, mgr.routing_tbl["rt_ptr"])
        self.assert_visible(mgr)

    def test_failed_replacement_keeps_original_route(self):
        mgr = self.manager()
        original = mgr.routing_tbl["rt_ptr"]
        with patch.object(B2, "build_routing_table_cpp", side_effect=RuntimeError("route")):
            with self.assertRaisesRegex(RuntimeError, "route"):
                repair.repair_one_segment(mgr)
        self.assertEqual(mgr.routing_tbl["rt_ptr"], original)
        self.assert_visible(mgr)

    def test_two_to_three_and_back(self):
        mgr = self.manager(beta=.45)
        mgr.online_policy = "rebalance"
        mgr.add_branch("child", "2", np.arange(301, 1101, dtype=np.int32))
        source = mgr.segs[0]
        spine = source["spine"]
        def plans(cuts):
            return [repair._layout(mgr, source, spine[i:j]) for i, j in zip((0, *cuts), cuts)]

        def score(parts):
            return (max(len(t[3])/min(t[4]) for t in parts),
                    sum(mgr._seg_cost(len(t[3]), t[4]) for t in parts))

        choices = list(repair._local_partitions(mgr, source))
        for k, (worst, cost, boundaries) in enumerate(choices, 2):
            expected = min(score(plans((*cuts, len(spine))))
                           for cuts in combinations(range(1, len(spine)), k-1))
            np.testing.assert_allclose((worst, cost), expected)
            np.testing.assert_allclose(score(plans(boundaries)), expected)
        repair._publish(mgr, 0, plans((2, 5)), mgr._cap_bytes())
        self.assert_visible(mgr)
        repair._publish(mgr, 0, plans(choices[-1][2]), mgr._cap_bytes(), count=2)
        self.assertEqual(len(mgr.segs), 3)
        self.assertEqual(mgr.ver_to_seg["child"], mgr.ver_to_seg["2"])
        self.assert_visible(mgr)
        mgr.delete_branch("child")
        for _ in range(2):
            idx = mgr._pick_coalesce_pair()
            pair = mgr.segs[idx:idx+2]
            graph = max(pair, key=lambda s: len(s["union"]))["gp"]
            mgr._coalesce_once(idx)
            self.assertEqual(mgr.segs[idx]["gp"], graph)
            self.assert_visible(mgr)
        self.assertFalse(mgr.cap_ever_exceeded_during_op)

    def test_tied_neighbors_repartition_under_standard_cap(self):
        # Two equally crowded adjacent groups. A third disjoint span supplies
        # room for rebuilding and must keep its graph throughout the swap.
        with closing(LiveOnlineManager(self.X, 384, .2, .1, threads=1)) as mgr:
            for i in range(6):
                mgr.append_spine(str(i), np.arange(i*100, i*100+400, dtype=np.int32))
            old = mgr.segs[0]
            plans = [repair._layout(mgr, old, span)
                     for span in (old["spine"][:3], old["spine"][3:])]
            repair._publish(mgr, 0, plans, mgr._cap_bytes())
            mgr.online_policy = "rebalance"
            mgr.s_cut = .72
            mgr.append_spine("anchor", np.arange(900, 1800, dtype=np.int32))
            anchor = mgr.segs[-1]["gp"]
            self.assertEqual([len(s["spine"]) for s in mgr.segs], [3, 3, 1])
            self.assertTrue(repair.rebalance_local(mgr))
            self.assertEqual([len(s["spine"]) for s in mgr.segs], [2, 2, 2, 1])
            self.assertEqual(anchor, mgr.segs[-1]["gp"])
            self.assert_visible(mgr)
            self.assertLessEqual(mgr.op_peak_afull_ratio, 1.2)

    def test_rebalance_and_failed_incremental_merge(self):
        mgr = self.manager()
        mgr.online_policy = "rebalance"
        mgr.s_cut = .72
        self.assertTrue(repair.rebalance_local(mgr))
        self.assert_visible(mgr)
        old_route = mgr.routing_tbl["rt_ptr"]
        before = mgr.cum_dist_comps
        with patch.object(B2, "build_routing_table_cpp", side_effect=RuntimeError("route")):
            with self.assertRaisesRegex(RuntimeError, "route"):
                mgr._coalesce_once(0)
        self.assertEqual(mgr.cum_dist_comps, before)
        self.assertEqual(mgr.routing_tbl["rt_ptr"], old_route)
        self.assert_visible(mgr)
        self.assertLessEqual(mgr.op_peak_afull_ratio, 1.2)

    def test_grouped_premerge_scores_include_outer_retained_ids(self):
        # The reverse scan must use the same boundaries when the group count
        # does not evenly divide the number of spine versions.
        for n in (7, 37):
            ids = {v: np.arange(v, v+100, dtype=np.int32) for v in range(n)}
            ids["branch"] = np.arange(16, 88, dtype=np.int32)
            mgr = SimpleNamespace(vers_data=ids, alpha=.85)
            mid = dict(spine=list(range(n)), branches={3: ["branch"]})
            left = dict(union=np.r_[ids[0], 999], min_size=100, sizes=[100])
            right = dict(union=ids[n-1], min_size=100, sizes=[100])
            front = repair._middle_boundaries(mgr, mid, left)
            back = repair._middle_boundaries(mgr, mid, right, reverse=True)
            self.assertEqual(len(front), min(n, 32)-1)
            self.assertEqual(front.keys(), back.keys())
            for j in front:
                for outer, part, score in ((left, range(j), front[j]), (right, range(j, n), back[j])):
                    arrays = [ids[v] for sv in part for v in [sv, *mid["branches"].get(sv, [])]]
                    size = len(np.unique(np.concatenate([outer["union"], *arrays])))
                    sizes = [*outer["sizes"], *map(len, arrays)]
                    expected = (size/min(sizes), sum((size/k)**mgr.alpha for k in sizes))
                    np.testing.assert_allclose(score, expected)

    def test_premerge_reuses_both_graphs_and_handles_failure(self):
        from synthetic import fixture
        scope = fixture(True)
        with closing(LiveOnlineManager(scope["X"], 384, .2, .72, threads=1,
                                       online_policy="premerge")) as mgr:
            events = []
            mgr.premerge_observer = events.append
            for i, v in enumerate(scope["spine"][:9]):
                mgr.append_spine(v, scope["vers"][v])
                for b in scope["branches_of"][v]:
                    mgr.add_branch(b, v, scope["vers"][b])
                if i >= 2:
                    mgr.delete_branch(scope["branches_of"][scope["spine"][i-2]][1])
            self.assertEqual([len(s["spine"]) for s in mgr.segs], [3, 3, 3])
            pointers = [s["gp"] for s in mgr.segs]
            old = mgr.routing_tbl["rt_ptr"]
            dist = mgr.cum_dist_comps
            with patch.object(mgr, "_cap_bytes", return_value=mgr.current_afull()["total_bytes"]):
                self.assertFalse(repair.merge_planned(mgr, 0, optional=True, allow_pair=False))
            self.assertEqual(events[-1]["action"], "defer")
            self.assertGreater(events[-1]["rejected_space"], 0)
            with patch.object(B2, "build_routing_table_cpp", side_effect=RuntimeError("route")):
                with self.assertRaisesRegex(RuntimeError, "route"):
                    mgr._coalesce_once(0)
            self.assertEqual(old, mgr.routing_tbl["rt_ptr"])
            self.assertEqual(dist, mgr.cum_dist_comps)
            self.assert_visible(mgr)
            mgr._coalesce_once(0)
            self.assertEqual(events[-1]["action"], "redistribute")
            self.assertEqual([s["gp"] for s in mgr.segs], [pointers[0], pointers[2]])
            self.assertEqual(sorted(len(s["spine"]) for s in mgr.segs), [4, 5])
            self.assert_visible(mgr)
            mgr.delete_branch("v04-b0")
            self.assert_visible(mgr)
            mgr._coalesce_once(0)
            self.assertEqual(events[-1]["action"], "pair")
            self.assert_visible(mgr)
            self.assertLessEqual(mgr.op_peak_afull_ratio, 1.2)

    def test_scheduled_repairs_on_both_fixtures(self):
        from synthetic import fixture

        for policy in ("adaptive", "repair", "conservative", "rebalance", "premerge"):
            for branched in (False, True):
                scope = fixture(branched)
                with closing(LiveOnlineManager(scope["X"], 384, .2, .72, threads=1,
                                               online_policy=policy)) as mgr:
                    # Timing and exact peaks are collected by the separate R4 replay.
                    mgr.observe_mode = "bytes"
                    events = []
                    mgr.premerge_observer = events.append
                    for step, v in enumerate(scope["spine"]):
                        mgr.append_spine(v, scope["vers"][v])
                        for b in scope["branches_of"][v]:
                            mgr.add_branch(b, v, scope["vers"][b])
                        if branched and step >= 2:
                            mgr.delete_branch(scope["branches_of"][scope["spine"][step-2]][1])
                        self.assert_visible(mgr)
                    if policy == "repair" and branched:
                        self.assertGreater(mgr.n_repairs, 0)
                    if policy == "premerge":
                        self.assertTrue(any(e["action"] == "redistribute" for e in events))
                    if policy in ("rebalance", "premerge") and branched:
                        self.assertGreater(mgr.n_coalesces, 0)
                        self.assertGreater(mgr.n_reclaims, 0)
                        self.assertEqual(mgr.n_promotions, 0)
                    if policy in ("adaptive", "conservative"):
                        self.assertEqual(mgr.n_repairs, 0)

    def test_all_adaptive_routes_after_append_and_delete(self):
        for policy in ("adaptive", "repair", "conservative", "rebalance", "premerge"):
            with closing(LiveOnlineManager(self.X, 384, .2, .72, threads=1, online_policy=policy)) as mgr:
                for i in range(16):
                    mgr.append_spine(str(i), np.arange(i*60, 800+i*60, dtype=np.int32))
                    if i % 4 == 1:
                        mgr.add_branch("temp", str(i), np.arange(i*60+1, 801+i*60, dtype=np.int32))
                        self.assert_visible(mgr)
                        mgr.delete_branch("temp")
                    self.assert_visible(mgr)
                self.assertLessEqual(mgr.op_peak_afull_ratio, 1.2)


if __name__ == "__main__":
    unittest.main()
