"""Tests of run_curves. The library tests build every design on a small history and need the compiled shims:
CURVES_EXT=<external repositories> [CURVES_DESIGNS=own,rewind,...] python test_curves.py"""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ("tests", "bench", "src")]

import run_curves as M


def history(n=2500, dim=384, seed=7):
    """A linear history with insertions, deletions and re-insertions over clustered vectors."""
    r = np.random.default_rng(seed)
    x = (r.normal(size=(40, dim))[r.integers(40, size=n)] + .7 * r.normal(size=(n, dim))).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    live = set(range(0, 900))
    spine, vers = [], {}
    for i in range(12):
        if i:
            live |= set(range(900 + 130 * (i - 1), 900 + 130 * i))
            live -= set(r.choice(sorted(live), 60, replace=False).tolist())
        if i in (5, 9):
            live |= set(range(0, 200))          # vectors that return after a gap
        spine.append(f'v{i}')
        vers[spine[-1]] = np.array(sorted(live), np.int32)
    q = x[r.integers(n, size=60)] + .02 * r.normal(size=(60, dim)).astype(np.float32)
    return x, spine, vers, q


def exact(x, ids, q):
    d = ((q[:, None] - x[ids][None]) ** 2).sum(-1)
    return ids[np.argsort(d, axis=1)[:, :10]]


class Sweep(unittest.TestCase):
    gt = np.arange(20).reshape(2, 10)

    def fake(self, at):
        """Recall grows by one hit per width step and is perfect from width `at`."""
        def fn(ef):
            ids = self.gt.copy()
            if ef < at:
                ids[:, 0] = -1
            return ids
        return fn, 2

    def test_points(self):
        calls = []
        def timer(fn, nq):
            calls.append(nq)
            return 1. * len(calls)
        out = M.sweep(dict(a=self.fake(12), b=self.fake(20)), self.gt, grid=[10, 12, 16, 20, 24], timer=timer)
        self.assertEqual([p['ef'] for p in out['a']], [10, 12])
        self.assertEqual([p['ef'] for p in out['b']], [10, 12, 16, 20])
        self.assertEqual([round(p['recall'], 3) for p in out['a']], [.9, 1.])
        self.assertTrue(all(len(p['ms']) == 3 for a in out for p in out[a]))
        self.assertEqual(len(calls), 18)

    def test_slow_batches_get_one_repetition(self):
        now = [0.]
        def clock():
            now[0] += 6.
            return now[0]
        out = M.sweep(dict(a=self.fake(99)), self.gt, grid=[10, 12], long_s=5, clock=clock, timer=lambda f, n: 2.)
        self.assertEqual([p['ms'] for p in out['a']], [[3000.], [3000.]])       # 6 s for two queries, the call itself

    def test_reference_is_timed_at_every_width(self):
        n = [0]
        def ref():
            n[0] += 1
        out = M.sweep(dict(a=self.fake(12), b=self.fake(20)), self.gt, grid=[10, 12, 16, 20, 24],
                      timer=lambda f, q: (f(), 5.)[1], ref=(ref, 2))
        self.assertEqual(n[0], 4)               # both designs are done after width 20
        self.assertTrue(all(p['ref_ms'] == 5. for a in out for p in out[a]))

    def test_grid(self):
        self.assertTrue(set(M.GRID_ALL) < set(M.GRID) and max(M.GRID_ALL) == max(M.GRID) and M.ANCHOR in M.GRID_ALL)
        self.assertEqual(M.GRID, sorted(set(M.GRID)))
        self.assertTrue(M.GRID[0] == M.K and M.ANCHOR in M.GRID)


class Replay(unittest.TestCase):
    def test_ops_reproduce_every_version(self):
        x, spine, vers, _ = history()
        gids, ops, ts = M.spine_ops(spine, vers)
        self.assertGreater(len(gids), len(np.unique(gids)))    # some vectors return
        live, at = set(), {t: v for v, t in ts.items()}
        for i, o in enumerate(ops.tolist()):
            live.add(o) if o >= 0 else live.remove(-o - 1)
            if i in at:
                self.assertEqual(sorted(gids[sorted(live)].tolist()), vers[at.pop(i)].tolist())
        self.assertFalse(at)


@unittest.skipUnless('CURVES_EXT' in os.environ, 'compiled shims')
class Designs(unittest.TestCase):
    def test_designs(self):
        x, spine, vers, q = history()
        a = SimpleNamespace(ext=Path(os.environ['CURVES_EXT']))
        for name in os.environ.get('CURVES_DESIGNS', ','.join(M.DESIGNS)).split(','):
            with self.subTest(name), tempfile.TemporaryDirectory() as t:
                if name == 'own':
                    def graph(g, label):
                        gp, order, _, _ = M.R.get_or_build_cached_graph(None, 'test', 384, 'test', x, g, threads=4)
                        return gp, order
                    index = M.Espalier(x, spine, vers, dict(seg_spans=[(0, 6), (4, 11)]), graph)
                else:
                    index = dict(rewind=M.Rewind, tanns=M.Tanns, acorn=M.Acorn,
                                 diskann=M.Diskann)[name](x, spine, vers, a, Path(t))
                for v in (spine[0], spine[4], spine[5], spine[-1]):
                    b = M.Buffers(q)
                    fn, gt = index.search(v, b), exact(x, vers[v], b.q)
                    ids = fn(400).copy()
                    self.assertTrue(set(ids[ids >= 0].tolist()) <= set(vers[v].tolist()), f'{name} {v}: foreign vector')
                    hi, lo = M.R.recall_at_k(ids, gt), M.R.recall_at_k(fn(10), gt)
                    print(name, v, 'recall at 10 and 400:', round(lo, 3), round(hi, 3))
                    self.assertGreaterEqual(hi, .97)
                    self.assertLessEqual(lo, hi + .01)
                if name in M.EXTERNAL:
                    self.reload(name, index, x, spine, vers, q, Path(t))

    def test_run_all(self):
        """The whole --design all program on the small history."""
        x, spine, vers, q = history()
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / 'work').mkdir()
            def graph(g, label):
                gp, order, _, _ = M.R.get_or_build_cached_graph(None, 'test', 384, 'test', x, g, threads=4)
                return gp, order
            sample = [spine[0], spine[5]]
            c = SimpleNamespace(tag='t', path=t / 't-all.json', arm=dict(seg_spans=[(0, 6), (4, 11)]), scope={}, vers=vers,
                                spine=spine, sample=sample, splits=dict.fromkeys(sample), x=x, work=t / 'work', graph=graph,
                                gt={v: exact(x, vers[v], q) for v in sample}, d=dict(per={}, complete=False))
            a = SimpleNamespace(scope='test', ext=Path(os.environ['CURVES_EXT']), save=t / 'save')
            stub = {} if 'CURVES_DESIGNS' not in os.environ else dict(Acorn=M.Rewind, Diskann=M.Rewind)
            with mock.patch.multiple(M, prepare=lambda *_: c, GRID_ALL=[10, 64, 256], **stub), \
                 mock.patch.object(M.R, 'get_version_queries_and_gt', lambda s, v, sp, gt: (None, q, None, gt)):
                M.run_all(a)
            d = json.loads(c.path.read_text())
            self.assertTrue(d['complete'] and not c.work.exists())
            for v in sample:
                self.assertEqual(set(d['per'][v]), {'dedicated', 'espalier', *M.DESIGNS[1:]})
                for n, points in d['per'][v].items():
                    self.assertGreaterEqual(points[-1]['recall'], .97, f'{n} {v}')
                    self.assertTrue(all(p['ref_ms'] > 0 and len(p['ms']) == 3 for p in points))
            self.assertEqual({f.name for f in (t / 'save/t').iterdir()}, set(M.EXTERNAL))

    def reload(self, name, index, x, spine, vers, q, t):
        """A saved index that is read back returns the same results."""
        to = t / 'saved'
        to.mkdir()
        index.save(to)
        gids, L, h = np.load(to / 'gids.npy'), index.L, index.h
        if name == 'rewind':
            L.rw_load.argtypes, L.rw_load.restype = [M.C.c_char_p, M.P, M.I, M.I, M.I], M.P
            new = L.rw_load(str(to / 'index.bin').encode(), gids.ctypes.data, len(gids), len(spine), x.shape[1])
        elif name == 'acorn':
            L.ac_load.argtypes, L.ac_load.restype = [M.C.c_char_p], M.P
            new = L.ac_load(str(to / 'index.faiss').encode())
        else:
            new = L.dk_load(str(to / 'idx/index').encode(), x.shape[1], 1, max(M.GRID))
        self.assertTrue(new, name)
        for v in (spine[0], spine[5], spine[-1]):
            b, c = M.Buffers(q), M.Buffers(q)
            old = index.search(v, b)(64).copy()
            index.h = new
            same = index.search(v, c)(64)
            index.h = h
            np.testing.assert_array_equal(old, same, f'{name} {v}')
        print(name, 'saved and read back')


if __name__ == '__main__':
    unittest.main()
