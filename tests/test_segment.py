"""A single segment with concurrent readers."""
from pathlib import Path
import sys
import threading
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from espalier import Segment, core, recall


class SegmentTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.standard_normal((4000, 32), dtype=np.float32)
        self.Q = rng.standard_normal((40, 32), dtype=np.float32)
        self.seg = Segment(self.X, {f"v{i}": np.arange(300 * i, 300 * i + 1500) for i in range(6)}, threads=2)
        self.addCleanup(self.seg.close)

    def check(self, version, ids):
        np.testing.assert_array_equal(self.seg.ids(version), np.sort(ids))
        found, _ = self.seg.search(version, self.Q, ef=200)
        self.assertTrue(np.isin(found, ids).all())
        self.assertGreater(recall(found, core.search_exact(self.X, ids, self.Q, 10)[0]), 0.95)

    def test_branch_commit_merge_delete(self):
        seg, v = self.seg, lambda i: np.arange(300 * i, 300 * i + 1500)
        seg.branch("b", "v2")
        self.check("b", v(2))
        # new vectors, a vector that is in the graph already, and removals
        seg.commit("b2", "b", add=[3500, 3501, 10], remove=[600, 601])
        b2 = np.union1d(np.setdiff1d(v(2), [600, 601]), [10, 3500, 3501])
        self.check("b2", b2)
        self.check("v2", v(2))
        seg.merge("m", source="b2", target="v5", base="v2")
        self.check("m", np.union1d(v(5), [10, 3500, 3501]))
        seg.delete_branch("b2")
        with self.assertRaises(KeyError):
            seg.search("b2", self.Q)
        self.check("m", np.union1d(v(5), [10, 3500, 3501]))

    def test_readers_during_compaction(self):
        stop, errors, rounds = threading.Event(), [], [0]
        ids = self.seg.ids("v5").copy()

        def read():
            while not stop.is_set():
                try:
                    found, _ = self.seg.search("v5", self.Q)
                    assert np.isin(found, ids).all()
                    rounds[0] += 1
                except Exception as e:
                    errors.append(e)
                    return

        readers = [threading.Thread(target=read) for _ in range(3)]
        for t in readers:
            t.start()
        calibrated = self.seg.delete_history(["v0", "v1", "v2"], calibration=dict(v4=self.Q, v5=self.Q))
        stop.set()
        for t in readers:
            t.join()
        self.assertEqual(errors, [])
        self.assertGreater(rounds[0], 0)
        self.assertEqual(self.seg.versions, ["v3", "v4", "v5"])
        for v, i in (("v3", 3), ("v5", 5)):
            self.check(v, np.arange(300 * i, 300 * i + 1500))
        for v, (ef, reached) in calibrated.items():
            self.assertGreaterEqual(reached, 0.95)
            found, _ = self.seg.search(v, self.Q)               # uses the calibrated ef
            self.assertAlmostEqual(recall(found, core.search_exact(self.X, self.seg.ids(v), self.Q, 10)[0]), reached)


if __name__ == "__main__":
    unittest.main()
