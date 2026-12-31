"""Recall-latency curves of six designs on the spine versions of one history.

One process per (scope, design), or --design all: one process that builds the six designs, saves the reusable indexes and
sweeps all designs in turns on every version, so that a slow machine slows them alike. Every design answers the same held-out queries on the same sampled versions at every
width of one fixed grid, single thread on one core. No operating point is selected: a point is (ef, recall, ms).
Each process also times the dedicated graph at one fixed width (the anchor), which
shows whether the machine drifted between processes."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import subprocess
import threading
import time

import numpy as np

from rewind import BASELINES, build_rewind, replay, require
import common as R
from common import B2, BS

GRID = [10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512,
        768, 1024, 1536, 2048, 3072, 4096, 6144, 8192]
STOP = .995        # a version's sweep ends at the first width that reaches this recall
LONG_S = float(os.environ.get('CURVES_LONG_S', 2))    # a batch at least this slow is timed once, not three times
ANCHOR = 64
GRID_ALL = [10, 16, 24, 40, 64, 96, 160, 256, 512, 1024, 2048, 4096, 8192]      # --design all
STOP_ALL = .99
K = 10
DESIGNS = ('own', 'rewind', 'tanns', 'acorn', 'diskann')
EXTERNAL = ('rewind', 'acorn', 'diskann')      # saved; the TANNS code cannot write its index
P, I = C.c_void_p, C.c_int


class Buffers:
    def __init__(self, q):
        self.q, self.n = np.ascontiguousarray(q, dtype=np.float32), len(q)
        self.ids = np.empty((self.n, K), np.int32)
        self.dist = np.empty((self.n, K), np.float32)
        self.nd, self.qs = np.empty(self.n, np.uint64), np.empty(self.n)

    def tail(self):
        return (self.ids.ctypes.data_as(B2.c_i32), self.dist.ctypes.data_as(B2.c_f),
                self.nd.ctypes.data_as(B2.c_u64), self.qs.ctypes.data_as(B2.c_d))


def to_gid(ids, gids):
    return np.where(ids >= 0, gids[np.maximum(ids, 0)], -1)


def sweep(fns, gt, grid=GRID, stop=STOP, long_s=LONG_S, clock=time.perf_counter, timer=R.time_loop_ms, ref=None):
    """fns: name -> (search(ef) -> global ids, number of queries). Widths ascend; designs interleave at each width.
    ref: (callable, number of queries) timed once at every width, stored in each point as ref_ms."""
    out, live = {a: [] for a in fns}, dict(fns)
    for i, ef in enumerate(grid):
        rows, reps = {}, {}
        ref_ms = timer(ref[0], ref[1]) if ref else None
        for a, (fn, nq) in live.items():       # recall, which also warms the caches
            t = clock()
            ids = fn(ef)
            wall = clock() - t
            reps[a] = 0 if wall >= long_s else 3      # a slow batch is its own single repetition
            rows[a] = dict(ef=ef, recall=float(R.recall_at_k(ids, gt, K)), ms=[1e3 * wall / nq] if wall >= long_s else [])
        names = list(live)
        for rep in range(3):
            shift = (i + rep) % len(names)
            for a in names[shift:] + names[:shift]:
                if rep < reps[a]:
                    fn, nq = live[a]
                    rows[a]['ms'].append(timer(lambda: fn(ef), nq))
        for a, row in rows.items():
            if ref:
                row['ref_ms'] = ref_ms
            out[a].append(row)
            if row['recall'] >= stop:
                del live[a]
        if not live:
            break
    return out


def spine_ops(spine, vers):
    """The order of TANNS: within a version, deletions first, then insertions."""
    slot = np.full(1 + max(int(vers[v].max()) for v in spine), -1, np.int64)
    gids, ops, ts, n, done, prev = [], [], {}, 0, 0, np.empty(0, np.int32)
    for v in spine:
        cur = vers[v]
        add, dele = np.setdiff1d(cur, prev), np.setdiff1d(prev, cur)
        ops.append(-slot[dele] - 1)
        slot[dele] = -1
        require(np.all(slot[add] < 0), 'insert of a live vector')
        slot[add] = np.arange(n, n + len(add))
        ops.append(slot[add].copy())
        gids.append(add)
        n += len(add)
        done += len(add) + len(dele)
        ts[v] = done - 1        # the version is the state after its last operation
        prev = cur
    return np.concatenate(gids).astype(np.int32), np.concatenate(ops).astype(np.int64), ts


class Tanns:
    def __init__(s, x, spine, vers, a, work):
        L = s.L = C.CDLL(str(BASELINES / 'shim_tanns.so'))
        L.tg_build.argtypes = [I, P, P, I, P, C.c_int64, I, I, I, P, C.c_int64]
        L.tg_build.restype = P
        L.tg_run_gid.argtypes = [P, P, I, C.c_int64, I, I, I, P, P, P, P]
        L.tg_free.argtypes = [P]
        gids, ops, s.ts = spine_ops(spine, vers)
        secs = np.zeros(2)
        s.h = L.tg_build(1, x.ctypes.data, gids.ctypes.data, len(gids), ops.ctypes.data, len(ops), x.shape[1], 16, 128,
                         secs.ctypes.data, max(1, len(ops) // 10))
        require(s.h, 'TANNS build failed')
        s.info = dict(variant='comp', M=16, efC=128, threads=1, elements=len(gids), ops=len(ops))

    def search(s, v, b):
        def fn(ef):
            s.L.tg_run_gid(s.h, b.q.ctypes.data, b.n, s.ts[v], ef, K, 1, *b.tail())
            return b.ids
        return fn


class Rewind:
    def __init__(s, x, spine, vers, a, work):
        s.L, s.h, parts = build_rewind(x, spine, vers, 'main')
        s.t = {v: i for i, v in enumerate(spine)}
        s.info, s.n = parts, parts['nodes']
        s.gids = replay(spine, vers)[0]

    def search(s, v, b):
        bad = np.zeros(1, np.int64)
        def fn(ef):
            s.L.rw_run_gid(s.h, b.q.ctypes.data, b.n, s.t[v], ef, K, 1, *b.tail(), bad.ctypes.data)
            require(bad[0] == 0, 'expired version')
            return b.ids
        return fn


    def save(s, to):
        s.L.rw_save.argtypes, s.L.rw_save.restype = [P, C.c_char_p], C.c_int64
        size = s.L.rw_save(s.h, str(to / 'index.bin').encode())
        require(size > 0 and size == (to / 'index.bin').stat().st_size, 'Rewind save failed')
        np.save(to / 'gids.npy', s.gids)


class Local:
    """Filtered indexes hold only the vectors of the spine, under local ids."""
    def compact(s, x, spine, vers):
        s.gids = np.unique(np.concatenate([vers[v] for v in spine])).astype(np.int32)
        s.vers = vers
        return np.ascontiguousarray(x[s.gids], dtype=np.float32)


class Acorn(Local):
    def __init__(s, x, spine, vers, a, work):
        L = s.L = C.CDLL(str(BASELINES / 'shim_acorn.so'))
        L.ac_build.argtypes = [P, P, I, I, I, I, I, I, I, P]
        L.ac_build.restype = P
        L.ac_run_i32.argtypes = [P, P, I, P, I, I, I, P, P, P, P]
        xs = s.compact(x, spine, vers)
        lid, secs, n = np.arange(len(xs), dtype=np.int32), np.zeros(1), len(xs)
        s.h = L.ac_build(xs.ctypes.data, lid.ctypes.data, n, x.shape[1], 32, 8, 64, 32, n + 10, secs.ctypes.data)
        require(s.h, 'ACORN build failed')
        s.info = dict(M=32, gamma=8, M_beta=64, threads=32, n=n, build_s=float(secs[0]))

    def save(s, to):
        s.L.ac_save.argtypes = [P, C.c_char_p]
        require(s.L.ac_save(s.h, str(to / 'index.faiss').encode()), 'ACORN save failed')
        np.save(to / 'gids.npy', s.gids)

    def search(s, v, b):
        mask = np.zeros(len(s.gids), np.uint8)
        mask[np.searchsorted(s.gids, s.vers[v])] = 1
        require(np.array_equal(s.gids[mask == 1], np.sort(s.vers[v])), 'wrong filter')
        def fn(ef):
            s.L.ac_run_i32(s.h, b.q.ctypes.data, b.n, mask.ctypes.data, ef, K, 1, *b.tail())
            return to_gid(b.ids, s.gids)
        return fn


class Diskann(Local):
    def __init__(s, x, spine, vers, a, work):
        L = s.L = C.CDLL(str(BASELINES / 'shim_diskann.so'))
        L.dk_load.argtypes, L.dk_load.restype = [C.c_char_p, I, I, I], P
        L.dk_run_i32.argtypes = [P, P, I, I, C.c_char_p, I, I, I, I, P, P, P, P]
        xs = s.compact(x, spine, vers)
        s.n, s.dim = xs.shape
        with open(work / 'data.bin', 'wb') as f:
            np.array(xs.shape, np.int32).tofile(f)
            xs.tofile(f)
        del xs
        s.label = {v: i + 1 for i, v in enumerate(spine)}
        labs = [[] for _ in range(s.n)]
        for v in spine:
            t = str(s.label[v])
            for i in np.searchsorted(s.gids, vers[v]).tolist():
                labs[i].append(t)
        with open(work / 'labels.txt', 'w') as f:
            f.writelines(','.join(l) + '\n' for l in labs)
        del labs
        (work / 'idx').mkdir()
        pre = str(work / 'idx/index')
        cmd = [str(a.ext / 'DiskANN-cpp/build/apps/build_memory_index'), '--data_type', 'float', '--dist_fn', 'l2',
               '--data_path', str(work / 'data.bin'), '--index_path_prefix', pre, '--label_file', str(work / 'labels.txt'),
               '-R', '64', '-L', '100', '--FilteredLbuild', '100', '--alpha', '1.2', '-T', '32']
        t = time.perf_counter()
        with open(work / 'build.log', 'w') as log:
            subprocess.run(cmd, stdout=log, stderr=log, check=True)
        s.info = dict(R=64, L=100, alpha=1.2, threads=32, n=s.n, build_s=time.perf_counter() - t)
        s.h = L.dk_load(pre.encode(), s.dim, 1, max(GRID))
        require(s.h, 'DiskANN load failed')
        s.idx = work / 'idx'

    def save(s, to):
        shutil.copytree(s.idx, to / 'idx')
        np.save(to / 'gids.npy', s.gids)
        (to / 'labels.json').write_text(json.dumps(s.label))

    def search(s, v, b):
        lab = str(s.label[v]).encode()
        def fn(ef):
            s.L.dk_run_i32(s.h, b.q.ctypes.data, b.n, s.dim, lab, ef, K, s.n, 1, *b.tail())
            return to_gid(b.ids, s.gids)
        return fn


class Espalier:
    def __init__(s, x, spine, vers, arm, graph):
        s.x, s.L = x, B2.lib()
        unions, routes, branches, mapping = R.route_versions_to_spans(arm['seg_spans'], spine, {}, vers)
        graphs, metas = [], []
        for i, g in enumerate(unions):
            gp, order = graph(g, f'seg{i}')
            graphs.append(gp)
            metas.append(B2.build_adaptive_meta(routes[i], branches[i], vers, order))
        s.rt = B2.build_routing_table_cpp(spine, mapping, metas)
        ptr = C.c_void_p * len(graphs)
        s.gs, s.vs = ptr(*graphs), ptr(*(m['vis_ptr'] for m in metas))
        s.keep = graphs, metas
        s.info = dict(segments=len(graphs))

    def search(s, v, b):
        def fn(ef):
            s.L.espalier_routing_search_vid(s.gs, s.vs, s.rt['rt_ptr'], s.x.ctypes.data_as(B2.c_f), s.rt['ver_to_vid'][v],
                                            b.q.ctypes.data_as(B2.c_f), b.n, ef, K, 1, *b.tail())
            return b.ids
        return fn


def prepare(a, grid, stop):
    tag = R.safe_fname(a.scope)
    path = a.out / f'{tag}-{a.design}.json'
    require(not path.exists(), 'result exists')
    refpath = a.refs / f'r1_{tag}_d384.json'
    ref = json.loads(refpath.read_text())
    arm = ref['arms']['Espalier_MM_1.20' + ('_spine' if a.scope in ('w2', 'w1a_dag:pandas') else '')]
    fp = ref['manifest']
    scope = R.load_scope_R(a.data, a.scope, dim=384)
    vers, samp = scope['vers'], scope['samp']
    spine = scope.get('spine') or BS.decompose_dag(scope['name'], scope['order'], vers)[0]
    sample = [v for v in samp if v in spine]
    require(sample == ref['spine_samp'], 'sample mismatch')
    splits = R.get_or_create_qsplits(a.splits, scope, samp)
    gt = R.load_or_compute_gts(scope, samp, R.gt_cache_dir_R(a.data))
    manifest = R.build_run_manifest('R-curves', scope, splits, samp, dict(design=a.design, grid=grid, stop=stop), gt)
    for k in ('data_fingerprint', 'split_fingerprint', 'gt_fingerprint'):
        require(manifest[k] == fp[k], f'{k} mismatch')
    x = np.ascontiguousarray(scope['X'], dtype=np.float32)
    work = Path(a.work) / f'{tag}-{a.design}'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    d = dict(scope=a.scope, design=a.design, manifest=manifest, sample=sample, grid=grid, anchor_ef=ANCHOR,
             graphs={}, per={}, anchor={}, complete=False)

    def graph(gids, label):
        gp, order, meta, hit = R.get_or_build_cached_graph(a.cache, a.scope, 384, manifest['data_fingerprint'], x, gids,
                                                           threads=32)
        require(np.array_equal(np.sort(order), np.sort(gids)), f'{label} graph GID mismatch')
        d['graphs'][label] = dict(sha=meta['graph_digest'], hit=hit)
        return gp, order

    return SimpleNamespace(tag=tag, path=path, arm=arm, scope=scope, vers=vers, spine=spine, sample=sample, splits=splits,
                           gt=gt, x=x, work=work, d=d, graph=graph)


def rss_gb():
    for l in Path('/proc/self/status').read_text().splitlines():
        if l.startswith('VmRSS'):
            return round(int(l.split()[1]) / 2 ** 20, 2)


def run_all(a):
    c = prepare(a, GRID_ALL, STOP_ALL)
    d, x, spine, vers = c.d, c.x, c.spine, c.vers
    index, wall, failed = {}, {}, []
    d.update(build_wall_s=wall, info={}, rss_gb={})

    def build(name):
        t = time.perf_counter()
        try:
            w = c.work / name
            w.mkdir()
            index[name] = (Espalier(x, spine, vers, c.arm, c.graph) if name == 'own' else
                           dict(rewind=Rewind, tanns=Tanns, acorn=Acorn, diskann=Diskann)[name](x, spine, vers, a, w))
        except BaseException as e:
            failed.append(f'{name}: {e!r}')
            raise
        wall[name] = time.perf_counter() - t
        print(a.scope, name, 'built', round(wall[name], 1), 's, RSS', rss_gb(), 'GB', flush=True)

    # TANNS builds on one thread and takes longest, so the other builds run beside it. Nothing is timed until all are done.
    side = threading.Thread(target=build, args=('tanns',), daemon=True)
    side.start()
    for name in ('own', 'rewind', 'acorn', 'diskann'):
        build(name)
    for name in EXTERNAL:
        to = a.save / c.tag / name
        to.mkdir(parents=True)
        index[name].save(to)
    subprocess.run(['sync'], check=True)
    print(a.scope, 'indexes saved', flush=True)
    side.join()
    require(not failed, str(failed))
    subprocess.run(['sync'], check=True)
    d['info'] = {n: i.info for n, i in index.items()}
    d['rss_gb'] = rss_gb()
    R.atomic_save_json(str(c.path), d)
    cpus = os.sched_getaffinity(0)
    for v in c.sample:
        uk, _ = c.graph(vers[v], 'uk:' + v)
        _, qt, _, gt_test = R.get_version_queries_and_gt(c.scope, v, c.splits[v], c.gt[v])
        bufs = {n: Buffers(qt) for n in (*index, 'dedicated', 'ref')}
        def dedicated(b):
            def fn(ef):
                R.run_uk_search_once(uk, x, b.q, ef, K, b.ids, b.dist, b.nd, b.qs, 1)
                return b.ids
            return fn
        fns = {'dedicated': (dedicated(bufs['dedicated']), len(qt))}
        for n in index:
            fns['espalier' if n == 'own' else n] = (index[n].search(v, bufs[n]), len(qt))
        ref = dedicated(bufs['ref'])
        os.sched_setaffinity(0, {min(cpus)})
        try:
            t = time.perf_counter()
            ref(ANCHOR)
            d['per'][v] = sweep(fns, gt_test, GRID_ALL, STOP_ALL, ref=(lambda: ref(ANCHOR), len(qt)))
        finally:
            os.sched_setaffinity(0, cpus)
            B2.lib().l3_graph_free(uk)
        R.atomic_save_json(str(c.path), d)
        print(a.scope, v, {n: (len(p), round(p[-1]['recall'], 3)) for n, p in d['per'][v].items()},
              round(time.perf_counter() - t, 1), 's', flush=True)
    d['complete'] = True
    R.atomic_save_json(str(c.path), d)
    shutil.rmtree(c.work, ignore_errors=True)
    print('DONE', a.scope, flush=True)


def run(a):
    c = prepare(a, GRID, STOP)
    d, x, spine, vers, arm, graph, work, path = c.d, c.x, c.spine, c.vers, c.arm, c.graph, c.work, c.path
    scope, splits, gt, sample = c.scope, c.splits, c.gt, c.sample
    t = time.perf_counter()
    if a.design == 'own':
        index = Espalier(x, spine, vers, arm, graph)
    else:
        index = dict(rewind=Rewind, tanns=Tanns, acorn=Acorn, diskann=Diskann)[a.design](x, spine, vers, a, work)
    d['build_wall_s'], d['info'] = time.perf_counter() - t, index.info
    print(a.scope, a.design, 'built', round(d['build_wall_s'], 1), 's', flush=True)
    R.atomic_save_json(str(path), d)
    cpus = os.sched_getaffinity(0)
    name = 'espalier' if a.design == 'own' else a.design
    for v in sample:
        uk, _ = graph(vers[v], 'uk:' + v)
        _, qt, _, gt_test = R.get_version_queries_and_gt(scope, v, splits[v], gt[v])
        b, u = Buffers(qt), Buffers(qt)
        def dedicated(ef):
            R.run_uk_search_once(uk, x, u.q, ef, K, u.ids, u.dist, u.nd, u.qs, 1)
            return u.ids
        fns = {name: (index.search(v, b), b.n)}
        if a.design == 'own':
            fns['dedicated'] = (dedicated, u.n)
        os.sched_setaffinity(0, {min(cpus)})
        try:
            t = time.perf_counter()
            dedicated(ANCHOR)
            before = R.time_loop_ms(lambda: dedicated(ANCHOR), u.n)
            d['per'][v] = sweep(fns, gt_test)
            d['anchor'][v] = [before, R.time_loop_ms(lambda: dedicated(ANCHOR), u.n)]
        finally:
            os.sched_setaffinity(0, cpus)
            B2.lib().l3_graph_free(uk)
        R.atomic_save_json(str(path), d)
        last = d['per'][v][name][-1]
        print(a.scope, a.design, v, len(d['per'][v][name]), 'points, last', last['ef'], round(last['recall'], 4),
              round(last['ms'][-1], 3), 'ms;', round(time.perf_counter() - t, 1), 's', flush=True)
    d['complete'] = True
    R.atomic_save_json(str(path), d)
    shutil.rmtree(work, ignore_errors=True)
    print('DONE', a.scope, a.design, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('data', 'cache', 'splits', 'work'):
        p.add_argument('--' + key, required=True)
    for key in ('refs', 'out', 'ext'):
        p.add_argument('--' + key, type=Path, required=key != 'ext', default=BASELINES.parent / 'third_party')
    p.add_argument('--scope', required=True)
    p.add_argument('--design', choices=(*DESIGNS, 'all'), required=True)
    p.add_argument('--save', type=Path, help='directory that keeps the built indexes (--design all)')
    a = p.parse_args()
    if a.design == 'all':
        require(a.save, '--save is required')
        run_all(a)
    else:
        run(a)
