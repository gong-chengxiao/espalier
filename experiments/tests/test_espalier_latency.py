"""Correctness tests for the latency-aware online policy."""
from contextlib import closing
from itertools import combinations
from unittest.mock import patch
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ("tests", "bench", "src")]

from synthetic import fixture
import espalier_latency as policy
import espalier as B2
from common import LiveOnlineManager
import test_espalier_repair as membership


class LatencyPlanningTest(unittest.TestCase):
    assert_visible = membership.OnlineRepairTest.assert_visible

    def manager(self):
        scope = fixture(True)
        mgr = LiveOnlineManager(scope["X"], 384, .2, .72, threads=1, online_policy="latency")
        self.addCleanup(mgr.close)
        mgr.observe_mode = "bytes"
        for i, v in enumerate(scope["spine"][:12]):
            mgr.append_spine(v, scope["vers"][v])
            for b in scope["branches_of"][v]:
                mgr.add_branch(b, v, scope["vers"][b])
            if i >= 2:
                mgr.delete_branch(scope["branches_of"][scope["spine"][i-2]][1])
        self.assertEqual([len(s["spine"]) for s in mgr.segs], [3]*4)
        self.assertGreater(mgr.retained_union_size, mgr.active_union_size)
        return mgr

    def test_direct_scores_and_four_to_three(self):
        mgr = self.manager()
        start = mgr.cum_dist_comps
        costs, work, elapsed = policy._measure(mgr)
        self.assertEqual(start+work, mgr.cum_dist_comps)
        self.assertGreater(work, 0)
        self.assertGreater(elapsed, 0.)
        for width in (3, 4):
            options = list(policy._windows(mgr, 0, width, costs))
            self.assertTrue(options)
            enumerated = {}
            for drop in range(1, width-1):
                for cuts in combinations(range(1, 3*(width-2)), width-2):
                    if width == 4 and ((drop == 1 and cuts[1] <= 3) or (drop == 2 and cuts[0] >= 3)):
                        continue
                    opt = (0., 0, width, drop, cuts)
                    plans, _, _ = policy._materialize(mgr, opt)
                    if any(s["min_size"]/len(s["union"]) < mgr.s_cut/(1+mgr.beta)
                           for _, (s, _) in plans):
                        continue
                    proposed = [s for _, (s, _) in plans]+mgr.segs[width:]
                    active = [i for i in range(4) if i != drop]
                    predictions = [costs[i].project(len(s["union"]), s["sizes"])
                                   for i, s in zip(active, proposed)]
                    enumerated[(drop, cuts)] = policy._score(predictions)
            self.assertEqual({(o[3], o[4]) for o in options}, enumerated.keys())
            for value, _, _, drop, cuts in options:
                self.assertAlmostEqual(value, enumerated[drop, cuts])

        # Force the four-segment path even if another plan scores higher.
        choice = min(options, key=lambda o: policy._materialize(mgr, o)[1])
        plans, peak, _ = policy._materialize(mgr, choice)
        self.assertLessEqual(mgr.current_afull()["total_bytes"]+peak, mgr._cap_bytes())
        old = mgr.routing_tbl["rt_ptr"]
        work = mgr.cum_dist_comps
        with patch.object(B2, "build_routing_table_cpp", side_effect=RuntimeError("route")):
            with self.assertRaisesRegex(RuntimeError, "route"):
                policy._publish_growth(mgr, 0, 4, plans)
        self.assertEqual(old, mgr.routing_tbl["rt_ptr"])
        self.assertEqual(work, mgr.cum_dist_comps)
        self.assert_visible(mgr)
        pointers = [s["gp"] for i, s in enumerate(mgr.segs) if i != choice[3]]
        plans, _, _ = policy._materialize(mgr, choice)
        policy._publish_growth(mgr, 0, 4, plans)
        self.assertEqual([s["gp"] for s in mgr.segs], pointers)
        self.assert_visible(mgr)
        mgr.delete_branch("v04-b0")
        self.assert_visible(mgr)

    def test_no_space_or_future_data(self):
        mgr = self.manager()
        old = mgr.routing_tbl["rt_ptr"]
        events = []
        mgr.premerge_observer = events.append
        # Unseen rows may not influence the vector probes.
        before = policy._measure(mgr)[0]
        unseen = np.setdiff1d(np.arange(len(mgr.X)), mgr.retained_union_array())
        mgr.X[unseen] = np.nan
        self.assertEqual(before, policy._measure(mgr)[0])
        # Force a score improvement so the memory guard must decide even
        # when all real candidates at this prefix lose on predicted work.
        option = min(policy._windows(mgr, 0, 4, before))
        with patch.object(mgr, "_cap_bytes", return_value=mgr.current_afull()["total_bytes"]), \
             patch.object(policy, "_windows", side_effect=lambda m, i, w, c: [(0., *option[1:])] if w == 4 else []):
            self.assertFalse(policy.merge_latency(mgr, 0, optional=True, allow_pair=False))
        self.assertEqual(events[0]["action"], "defer")
        self.assertGreater(events[0]["rejected_space"], 0)
        self.assertEqual(old, mgr.routing_tbl["rt_ptr"])
        self.assert_visible(mgr)

    def test_stream_membership(self):
        for branched in (False, True):
            scope = fixture(branched)
            with closing(LiveOnlineManager(scope["X"], 384, .2, .72, threads=1,
                                           online_policy="latency")) as mgr:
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
                self.assertTrue(events)
                self.assertTrue(all(e["probe_distances"] > 0 for e in events))
                self.assertTrue(any(e["candidates"]["4"] > 0 for e in events))


if __name__ == "__main__":
    unittest.main()
