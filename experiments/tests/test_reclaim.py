"""Single-writer reclamation under the visibility and memory accounting."""
from contextlib import closing
import os
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ("tests", "bench", "src")]

from synthetic import fixture
import espalier_reclaim as reclaim
import espalier_repair as repair
import espalier as B2
from common import LiveOnlineManager
import test_espalier_repair as membership


@unittest.skipUnless(B2.RECLAIM_DIR, "needs ESPALIER_RECLAIM_DIR=src")
class ReclaimTest(unittest.TestCase):
    assert_visible = membership.OnlineRepairTest.assert_visible

    def manager(self):
        x = np.random.default_rng(42).standard_normal((3000, 384), dtype=np.float32)
        mgr = LiveOnlineManager(x, 384, .2, .72, threads=1,
                                online_policy=os.environ.get("ESPALIER_TEST_POLICY", "reclaim"))
        self.addCleanup(mgr.close)
        mgr.append_spine("parent", np.arange(1500, dtype=np.int32))
        return mgr

    def assert_valid(self, mgr):
        self.assert_visible(mgr)
        expected = np.unique(np.concatenate([mgr.vers_data[v] for v in mgr.ver_to_seg]))
        np.testing.assert_array_equal(mgr.active_union_array(), expected)
        extra = np.array([0, 2001, 9001], dtype=np.int32)
        np.testing.assert_array_equal(mgr.active_union_array([extra]), np.union1d(expected, extra))
        np.testing.assert_array_equal(mgr.active_union_array(), expected)
        for sg in mgr.segs:
            self.assertEqual(mgr.L.espalier_check_remap(sg["gp"]), 0)
            self.assertEqual(mgr.L.l3_graph_n(sg["gp"]), len(sg["union"]))
            gids = np.empty(len(sg["union"]), dtype=np.int32)
            flags = np.empty_like(gids, dtype=np.uint8)
            mgr.L.l3_graph_info(sg["gp"], gids.ctypes.data_as(B2.c_i32), flags.ctypes.data_as(B2.c_u8))
            np.testing.assert_array_equal(np.sort(gids[reclaim.live_nodes(mgr, sg)]),
                                          np.unique(np.concatenate([mgr.vers_data[v] for v in sg["vers"]])))

    def test_packed_intervals_and_branch_ids(self):
        mgr = self.manager()
        mgr.observe_mode = "bytes"
        full = np.arange(1500, dtype=np.int32)
        for i in range(66):
            mgr.append_spine(f"s{i}", full if i % 2 else full[1:])
        mgr.add_branch("sparse", "s65", np.r_[full[2:], np.int32(2051), np.int32(2999)])
        mgr.add_branch("shared", "s65", np.r_[full[1:], np.int32(2051)])
        self.assertEqual(mgr.segs[0]["meta"]["mode"], "twotier16")
        self.assert_valid(mgr)
        mgr.delete_branch("sparse")
        self.assert_valid(mgr)
        self.assertIn(2051, mgr.active_union_array())
        self.assertNotIn(2999, mgr.active_union_array())
        mgr.delete_branch("shared")
        self.assert_valid(mgr)
        self.assertNotIn(2051, mgr.active_union_array())

    def test_other_segment_can_still_own_an_id(self):
        mgr = self.manager()
        mgr.observe_mode = "bytes"
        mgr.append_spine("shift", np.arange(500, 2000, dtype=np.int32))
        self.assertEqual(len(mgr.segs), 2)
        mgr.add_branch("borrow", "parent", np.arange(25, 1525, dtype=np.int32))
        self.assert_valid(mgr)
        mgr.delete_branch("borrow")
        self.assert_valid(mgr)
        self.assertIn(1524, mgr.active_union_array())
        self.assertNotIn(1524, mgr.segs[0]["union"])

    def test_history_split_failure_and_publish(self):
        self.check_split(False)

    def test_history_split_mask_reserve(self):
        self.check_split(True)

    def check_split(self, require_mask):
        x = np.random.default_rng(123).standard_normal((3000, 384), dtype=np.float32)
        with closing(LiveOnlineManager(x, 384, .2, .72, threads=1, online_policy="delta")) as mgr:
            # Construct a long segment explicitly so the test is independent
            # of the ordering of earlier optional cut decisions.
            with patch.object(mgr, "_should_attempt_spine_cut", return_value=(False, 1., 0)), \
                    patch.object(repair, "rebalance_local", return_value=False), \
                    patch.object(repair, "split_with_reuse", return_value=False):
                for i in range(72):
                    start = 0 if i < 36 else 520
                    mgr.append_spine(f"s{i}", np.arange(start, start+1500, dtype=np.int32))
                mgr.add_branch("child", "s2", np.arange(5, 1505, dtype=np.int32))
            self.assertEqual(len(mgr.segs), 1)
            old_gp = mgr.segs[0]["gp"]
            old_rt = mgr.routing_tbl["rt_ptr"]
            with patch.object(mgr, "_cap_bytes", return_value=mgr.current_afull()["total_bytes"]), \
                    patch.object(mgr, "_build_new_seg", side_effect=AssertionError("over budget")):
                self.assertFalse(repair.split_with_reuse(mgr))
            with patch.object(B2, "build_routing_table_cpp", side_effect=RuntimeError("route")):
                with self.assertRaisesRegex(RuntimeError, "route"):
                    repair.split_with_reuse(mgr)
            self.assertEqual(old_rt, mgr.routing_tbl["rt_ptr"])
            self.assertEqual(old_gp, mgr.segs[0]["gp"])
            self.assert_valid(mgr)
            traces = []
            mgr.split_observer = traces.append
            if require_mask:
                # A weaker lower bound gives no credit for graph reuse on
                # undo, forcing the exact-mask path. Keep the real cap.
                cap = mgr._cap_bytes()
                bounds = mgr._graph_bytes_bounds
                with patch.object(mgr, "_cap_bytes", return_value=cap), \
                        patch.object(mgr, "_graph_bytes_bounds", side_effect=lambda u: (0, bounds(u)[1])):
                    self.assertTrue(repair.split_with_reuse(mgr))
                self.assertFalse(traces[0]["compact"])
                self.assertGreater(mgr.n_admission_vis_builds, 0)
            else:
                self.assertTrue(repair.split_with_reuse(mgr))
                self.assertTrue(traces[0]["compact"])
            self.assertEqual(len(mgr.segs), 2)
            self.assertIn(old_gp, [s["gp"] for s in mgr.segs])
            self.assertEqual(mgr.ver_to_seg["s2"], mgr.ver_to_seg["child"])
            self.assertLessEqual(traces[0]["reserve"], traces[0]["room"])
            self.assert_valid(mgr)
            if require_mask:
                inserted = mgr.seg_nodes_inserted
                repair.merge_incremental(mgr, 0)
                self.assertEqual(mgr.seg_nodes_inserted, inserted)
                self.assertEqual(old_gp, mgr.segs[0]["gp"])
                self.assert_valid(mgr)
            mgr.delete_branch("child")
            mgr.append_spine("after", np.arange(530, 2030, dtype=np.int32))
            self.assert_valid(mgr)
            self.assertLessEqual(mgr.op_peak_afull_ratio, 1.2)

    def test_sibling_reuse_and_reinsert(self):
        mgr = self.manager()
        ids = np.arange(10, 1510, dtype=np.int32)
        mgr.add_branch("one", "parent", ids)
        mgr.add_branch("two", "parent", np.arange(15, 1515, dtype=np.int32))
        mgr.delete_branch("one")
        self.assertEqual(mgr.pruned_nodes, 0)
        before = B2.graph_afull_parts_cpp(mgr.segs[0]["gp"])["graph_bytes"]
        mgr.delete_branch("two")
        self.assertEqual(mgr.pruned_nodes, 15)
        self.assertEqual(mgr.retained_union_size, 1500)
        self.assertEqual(before, B2.graph_afull_parts_cpp(mgr.segs[0]["gp"])["graph_bytes"])
        self.assert_valid(mgr)
        mgr.append_spine("next", ids)
        self.assert_valid(mgr)
        self.assertLessEqual(mgr.op_peak_afull_ratio, 1.2)

    def test_prepare_failure_and_no_room(self):
        mgr = self.manager()
        mgr.add_branch("tmp", "parent", np.arange(32, 1532, dtype=np.int32))
        with patch.object(reclaim, "prune_retired", return_value=0):
            mgr.delete_branch("tmp")
        route = mgr.routing_tbl["rt_ptr"]
        with patch.object(mgr, "_cap_bytes", return_value=mgr.current_afull()["total_bytes"]):
            self.assertEqual(reclaim.prune_retired(mgr, 0), 0)
        with patch.object(B2, "build_routing_table_cpp", side_effect=RuntimeError("route")):
            with self.assertRaisesRegex(RuntimeError, "route"):
                reclaim.prune_retired(mgr, 0)
        self.assertEqual(mgr.routing_tbl["rt_ptr"], route)
        self.assertEqual(mgr.retained_union_size, 1532)
        self.assert_valid(mgr)
        self.assertEqual(reclaim.prune_retired(mgr, 0), 32)
        self.assert_valid(mgr)

    def test_invalid_remap_and_entry_removal(self):
        mgr = self.manager()
        g = mgr.segs[0]["gp"]
        bad = np.zeros(1500, dtype=np.int32)
        self.assertLess(mgr.L.espalier_reclaim_nodes(g, bad.ctypes.data_as(B2.c_i32), 1500, 1400), 0)
        self.assert_valid(mgr)
        # Exercise removal of the highest level and multiple interior positions
        # on a throwaway graph independently of version publication.
        ep = mgr.L.l3_graph_enterpoint(g)
        keep = np.ones(1500, dtype=bool)
        keep[::23] = False
        keep[ep] = False
        mapping = np.full(1500, -1, dtype=np.int32)
        mapping[keep] = np.arange(keep.sum())
        self.assertEqual(mgr.L.espalier_reclaim_nodes(g, mapping.ctypes.data_as(B2.c_i32),
                                                     1500, int(keep.sum())), 1)
        self.assertEqual(mgr.L.espalier_check_remap(g), 0)

    def test_remapped_edges_match_induced_graph(self):
        """Compare every surviving neighbor by global ID, including upper layers."""
        mgr = self.manager()
        g = mgr.segs[0]["gp"]
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "current.bgraph")

        def snapshot():
            # Read the published binary format independently of the remap logic.
            self.assertEqual(mgr.L.espalier_graph_save(g, os.fsencode(path)), 0)
            with open(path, "rb") as f:
                n, _, m, high, entry, nu, nl, ne = np.fromfile(f, np.int64, 8)
                levels = np.fromfile(f, np.int32, n)
                adj = np.fromfile(f, np.int32, n*m).reshape(n, m)
                deg = np.fromfile(f, np.int32, n)
                gids = np.fromfile(f, np.int32, n)
                self.assertFalse(np.fromfile(f, np.uint8, n).any())
                nodes = np.fromfile(f, np.int32, nu)
                lists = np.fromfile(f, np.int32, nl)
                upper = np.fromfile(f, np.int32, ne)
                self.assertEqual(f.read(), b"")
            self.assertEqual(levels.max(), high)
            self.assertEqual(levels[entry], high)
            np.testing.assert_array_equal(np.diff(nodes), levels)
            edges = {}
            for u, gid in enumerate(gids):
                layers = [gids[adj[u, :deg[u]]].tolist()]
                for j in range(nodes[u], nodes[u+1]):
                    layers.append(gids[upper[lists[j]:lists[j+1]]].tolist())
                edges[int(gid)] = layers
            return edges, int(gids[entry])

        def remap(keep):
            mapping = np.full(len(keep), -1, dtype=np.int32)
            mapping[keep] = np.arange(keep.sum(), dtype=np.int32)
            return mgr.L.espalier_reclaim_nodes(g, mapping.ctypes.data_as(B2.c_i32),
                                                len(keep), int(keep.sum()))

        old, entry = snapshot()
        gids = list(old)
        # If either survivor would be isolated, the live graph must stay intact.
        other = next(i for i in range(1, len(gids)) if gids[i] not in old[gids[0]][0])
        keep = np.zeros(len(gids), dtype=bool)
        keep[[0, other]] = True
        self.assertEqual(remap(keep), 0)
        self.assertEqual(snapshot(), (old, entry))
        rng = np.random.default_rng(456)
        for i in range(5):
            keep = rng.random(len(old)) > .02
            keep[list(old).index(entry)] = bool(i % 2)
            if i == 4:
                keep[:] = False
                keep[len(keep)//2] = True
            positions = {v: pos for pos, v in enumerate(old)}
            live = set(np.asarray(list(old))[keep].tolist())
            # A random cut can remove the only neighbor of a live node.
            # Check the refusal, then retain a neighbor for each such node.
            if len(live) > 1:
                isolated = [v for v in live if live.isdisjoint(old[v][0])]
                if isolated:
                    self.assertEqual(remap(keep), 0)
                    self.assertEqual(snapshot(), (old, entry))
                while isolated:
                    for v in isolated:
                        w = old[v][0][0]
                        keep[positions[w]] = True
                        live.add(w)
                    isolated = [v for v in live if live.isdisjoint(old[v][0])]
            expected = {v: [[w for w in layer if w in live] for layer in layers]
                        for v, layers in old.items() if v in live}
            self.assertEqual(remap(keep), 1)
            self.assertEqual(mgr.L.espalier_check_remap(g), 0)
            current, new_entry = snapshot()
            self.assertEqual(list(current), list(expected))
            self.assertEqual(current, expected)
            if entry in live:
                self.assertEqual(new_entry, entry)
            old, entry = current, new_entry

    def test_all_versions_each_update(self):
        for branched in (False, True):
            s = fixture(branched)
            policy = os.environ.get("ESPALIER_TEST_POLICY", "reclaim")
            with closing(LiveOnlineManager(s["X"], 384, .2, .72, threads=1, online_policy=policy)) as mgr:
                mgr.observe_mode = "bytes"
                original_peak = mgr._record_peak

                def record_checked_peak(*args, **kwargs):
                    # This also checks the population during old/new metadata overlap.
                    active = [mgr.vers_data[v] for v in mgr.ver_to_seg]
                    if active:
                        np.testing.assert_array_equal(mgr.active_union_array(), np.unique(np.concatenate(active)))
                    else:
                        self.assertEqual(mgr.active_union_size, 0)
                    return original_peak(*args, **kwargs)

                mgr._record_peak = record_checked_peak
                for step, v in enumerate(s["spine"]):
                    mgr.append_spine(v, s["vers"][v])
                    self.assert_valid(mgr)
                    for b in s["branches_of"][v]:
                        mgr.add_branch(b, v, s["vers"][b])
                        self.assert_valid(mgr)
                    if branched and step >= 2:
                        mgr.delete_branch(s["branches_of"][s["spine"][step-2]][1])
                        self.assert_valid(mgr)
                if branched:
                    self.assertGreater(mgr.prune_count, 0)
                    self.assertGreater(mgr.pruned_nodes, 0)


if __name__ == "__main__":
    unittest.main()
