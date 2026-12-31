"""The public interface, compared with plain sets of ids."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from espalier import Index, recall


class IndexTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.Q = self.rng.standard_normal((20, 48), dtype=np.float32)

    def vectors(self, n):
        return self.rng.standard_normal((n, 48), dtype=np.float32)

    def check(self, index, truth):
        self.assertEqual(set(index.versions), set(truth))
        memory = index.memory()
        self.assertLessEqual(memory["total_bytes"], memory["bound_bytes"])
        for v, ids in truth.items():
            np.testing.assert_array_equal(index.ids(v), np.sort(ids))
            found, dist = index.search(v, self.Q, k=10, ef=300)
            self.assertTrue(np.isin(found, ids).all())
            self.assertTrue((np.diff(dist, axis=1) >= 0).all())
            self.assertGreater(recall(found, index.search_exact(v, self.Q)[0]), 0.93)

    def history(self, index, n=40):
        """A drifting main line with one branch version per third commit."""
        versions, parents = {}, {}
        ids = index.add(self.vectors(1000))
        for i in range(n):
            if i:
                ids = np.r_[ids[60:], index.add(self.vectors(60))]
            versions[f"v{i}"] = ids
            if i % 3 == 0:
                versions[f"b{i}"] = np.r_[ids[5:], index.add(self.vectors(5))]
                parents[f"b{i}"] = f"v{i}"
        return versions, parents

    def test_build(self):
        for weights in (None, {"v39": 1.0, "b39": 0.5, "v0": 0.1}):
            with Index(48, beta=0.6) as index:
                versions, parents = self.history(index)
                index.build(versions, parents, weights)
                self.check(index, versions)
                self.assertGreater(len(index.segments()), 1)
                where = {v: i for i, s in enumerate(index.segments()) for v in s["versions"]}
                self.assertTrue(all(where[b] == where[p] for b, p in parents.items()))
                ids = np.r_[versions["v39"][60:], index.add(self.vectors(60))]
                index.commit("v40", ids)
                self.check(index, {**versions, "v40": ids})

    def test_commits_and_deletions(self):
        with Index(48, beta=0.6) as index:
            versions, parents = self.history(index)
            live = {}
            for v, ids in versions.items():
                index.commit(v, ids, parents.get(v))
                live[v] = ids
                if v in parents and int(v[1:]) >= 6:
                    old = f"b{int(v[1:]) - 6}"
                    index.delete_branch(old)
                    del live[old]
            self.check(index, live)
            self.assertGreater(index.stats["tails"], 0)
            self.assertGreater(index.stats["reclaimed_nodes"], 0)
            with self.assertRaises(ValueError):
                index.delete_history("v36")             # b36 still descends from it
            index.delete_history(*[f"v{i}" for i in range(20)])
            live = {v: ids for v, ids in live.items() if not (v[0] == "v" and int(v[1:]) < 20)}
            self.check(index, live)
            self.assertEqual(index.spine, [f"v{i}" for i in range(20, 40)])

    def test_merge(self):
        with Index(48) as index:
            base = index.add(self.vectors(800))
            index.commit("v1", base)
            fix = np.r_[base[3:], index.add(self.vectors(4))]
            index.commit("fix-1", fix, parent="v1")
            fix = np.r_[fix[2:], index.add(self.vectors(2))]        # a commit on the branch
            index.commit("fix-2", fix, parent="fix-1")
            head = np.r_[base[:-6], index.add(self.vectors(7))]
            index.commit("v2", head)
            index.merge("v3", "fix-2")
            merged = np.union1d(np.setdiff1d(head, base[:5]), fix[-6:])
            self.assertEqual(index.spine, ["v1", "v2", "v3"])
            index.commit("other", head[9:], parent="v2")
            index.merge("other-2", "fix-2", target="other")
            other = np.union1d(head[9:], fix[-6:])
            self.check(index, {"v1": base, "fix-1": np.r_[base[3:], fix[-6:-2]], "fix-2": fix, "v2": head, "v3": merged,
                               "other": head[9:], "other-2": other})
            self.assertEqual(len(index.segments()), 1)
            with self.assertRaises(ValueError):
                index.merge("v4", "fix-2", target="v1")
            index.delete_branch("fix-1", "fix-2")
            np.testing.assert_array_equal(index.ids("v3"), merged)

    def test_ids_are_reused_after_deletion(self):
        with Index(48) as index:
            base = index.add(self.vectors(900))
            index.commit("v1", base)
            pending = index.add(self.vectors(3))                    # added, but not committed yet
            mine = index.add(self.vectors(20))
            index.commit("b", np.r_[base[20:], mine], parent="v1")
            index.delete_branch("b")
            fresh = self.vectors(30)
            ids = index.add(fresh)
            self.assertEqual(len(np.unique(np.r_[ids, base, pending])), 933)
            self.assertTrue(np.isin(mine, ids).all())
            index.commit("v2", np.r_[base[30:], ids])
            found, dist = index.search("v2", fresh, k=1, ef=100)
            np.testing.assert_array_equal(found[:, 0], ids)
            np.testing.assert_allclose(dist, 0, atol=1e-5)

    def test_invalid_input(self):
        with Index(48) as index:
            ids = index.add(self.vectors(50))
            index.commit("v1", ids)
            for call in (lambda: index.commit("v1", ids), lambda: index.commit("v2", []), lambda: index.commit("v2", [50]),
                         lambda: index.add(np.zeros((1, 3))), lambda: index.search("v1", np.zeros((1, 3))),
                         lambda: index.delete_history("v1"), lambda: index.delete_branch("v1")):
                self.assertRaises(ValueError, call)
            for call in (lambda: index.search("v9", self.Q), lambda: index.commit("b", ids, parent="v9")):
                self.assertRaises(KeyError, call)
            self.check(index, {"v1": ids})


if __name__ == "__main__":
    unittest.main()
