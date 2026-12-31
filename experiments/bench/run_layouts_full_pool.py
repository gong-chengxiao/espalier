"""Latency on the complete query pool of every sampled version, for the layouts of one run_layouts.py result. All designs are
timed in turns on one core at the smallest ef that reaches the recall target.
"""
import argparse
import ctypes as C
import hashlib
import json
import os
import resource
from pathlib import Path
import sys
import time

import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('bench', 'src')]
import common as R
from common import B2, BS
from ef_search import calibrate
from rewind import require


def timed_version(queries, gt, searches, seeds, index, threads):
    n = len(queries)
    rows, calls = {}, {}
    # Separate buffers stay live across the three rotated measurements.
    buffers = {}
    for arm in searches:
        ids = np.empty((n, 10), np.int32)
        buffers[arm] = (ids, np.empty_like(ids, dtype=np.float32),
                        np.empty(n, np.uint64), np.empty(n, np.float64))
        digests = {}

        def evaluate(ef):
            searches[arm](queries, ef, threads, *buffers[arm])
            digests[ef] = hashlib.sha256(ids.tobytes()).hexdigest()
            return R.recall_at_k(ids, gt)

        start = time.monotonic()
        row = rows[arm] = calibrate(evaluate, seeds[arm], start_in_window=True)
        row.update(nq=n, cal_s=time.monotonic()-start, ids=digests[row['ef']], ms=[])
        calls[arm] = lambda a=arm: searches[a](queries, rows[a]['ef'], 1, *buffers[a])

    cpus = os.sched_getaffinity(0)
    try:
        cpu = min(cpus)
        os.sched_setaffinity(0, {cpu})
        arms = list(searches)
        for arm in arms:
            calls[arm]()
            ids = buffers[arm][0]
            row = rows[arm]
            row.update(cpu=cpu, ndist_med=float(np.median(buffers[arm][2])), replay=hashlib.sha256(ids.tobytes()).hexdigest(),
                       replay_recall=R.recall_at_k(ids, gt))
            require(row['replay']==row['ids'] and row['replay_recall']==row['recall'], 'replay')
        for rep in range(3):
            k = (rep+index) % len(arms)
            for arm in arms[k:]+arms[:k]:
                rows[arm]['ms'].append(R.time_loop_ms(calls[arm], n))
                require(hashlib.sha256(buffers[arm][0].tobytes()).hexdigest()==rows[arm]['ids'],
                        'timed result mismatch')
    finally:
        os.sched_setaffinity(0, cpus)
    return rows


def routed_search(lib, x, rt, graphs, metas, version):
    ptrs = C.c_void_p*len(graphs)
    gs = ptrs(*graphs)
    vs = ptrs(*(m['vis_ptr'] for m in metas))
    vid = rt['ver_to_vid'][version]

    def search(q, ef, threads, ids, ds, nd, qs):
        lib.espalier_routing_search_vid(gs, vs, rt['rt_ptr'], x.ctypes.data_as(R.c_f),
            vid, q.ctypes.data_as(R.c_f), len(q), ef, 10, threads, ids.ctypes.data_as(R.c_i32),
            ds.ctypes.data_as(R.c_f), nd.ctypes.data_as(R.c_u64), qs.ctypes.data_as(R.c_d))
    return search


def run(a):
    start = time.monotonic()
    ref = json.loads(a.ref.read_text())
    name, dim, sample = ref['scope'], ref['dim'], ref['samp']
    names = dict(A2='A2_inline', MM='Espalier_MM_1.20', WDP='Espalier_WDP_1.20',
                 D1=ref['selections']['1.20']['D1_best'], D2=ref['selections']['1.20']['D2_tuned'])
    layouts = {k: names[k] for k in a.layouts.split(',')}
    require(all(layouts.values()), 'no layout within the memory bound')
    cap = ref['selections']['1.20']['cap_bytes']
    # The search for ef starts from the value that run_layouts.py found on the calibration queries.
    seeds = {(name, dim, v): {**{k: ref['arms'][n]['per'][v]['ef'] for k, n in layouts.items()}, 'UK': ref['U_k'][v]['ef']}
             for v in sample}
    path = a.out/a.ref.name
    require(not path.exists(), 'existing output')
    a.out.mkdir(parents=True, exist_ok=True)
    print(name, dim, 'checking inputs', flush=True)
    scope = R.load_scope_R(a.data_root, name, dim)
    x, vers = scope['X'], scope['vers']
    require(ref['complete'] and sample==scope['samp'] and x.flags.c_contiguous and
            x.dtype==np.float32, 'sampled versions')
    if 'spine' in scope:
        spine, branches = scope['spine'], scope['branches_of']
    else:
        spine, branches, _ = BS.decompose_dag(name, scope['order'], vers)
    split = R.get_or_create_qsplits(a.splits_dir, scope, sample)
    gt = R.load_or_compute_gts(scope, sample, R.gt_cache_dir_R(a.data_root))
    manifest = R.build_run_manifest('layouts-full-pool', scope, split, sample,
                                    dict(threads=a.threads,full_queries=True,reps=3), gt)
    for k in ('scope','dim','data_fingerprint','split_fingerprint','gt_fingerprint'):
        require(manifest[k]==ref['manifest'][k], f'{k} mismatch')
    lib = B2.lib()
    doc = dict(scope=name, dim=dim, sample=sample, manifest=manifest, ref_sha=R.file_sha256(str(a.ref)),
               complete=False, per={}, arms={}, setup_s=time.monotonic()-start)

    def save():
        doc['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        doc['elapsed_s'] = time.monotonic()-start
        R.atomic_save_json(str(path), doc)

    def graph(gids, arm, label):
        gp, order, meta, hit = R.get_or_build_cached_graph(a.graph_cache_dir, name, dim,
                                  manifest['data_fingerprint'], x, gids, threads=a.threads)
        require(np.array_equal(np.sort(order), np.sort(gids)), 'membership')
        doc['arms'][arm]['graphs'].append(dict(label=label, hit=hit, sha=meta['graph_digest'],
            gids=meta['gids_sha256'], slots=R.gids_digest(order), n=len(order), build_s=meta['build_s'],
            distances=meta['build_dist_comps'], parts=meta['afull_parts']))
        return gp, order

    routes = {}
    shares = {}
    for arm, key in layouts.items():
        layout = ref['arms'][key]
        require(set(layout['per'])==set(sample), 'reference layout')
        spans = layout['seg_spans']
        info = doc['arms'][arm] = dict(name=key, spans=spans, graphs=[], cap=cap)
        print(name, dim, 'building', arm, len(spans), flush=True)
        save()
        unions, assigned, br, mapping = R.route_versions_to_spans(spans, spine, branches, vers)
        graphs, metas = [], []
        for i, gids in enumerate(unions):
            gp, order = graph(gids, arm, i)
            graphs.append(gp)
            metas.append(B2.build_adaptive_meta(assigned[i], br[i], vers, order))
            save()
        rt = B2.build_routing_table_cpp(scope['order'], mapping, metas)
        shares[arm] = {v:len(vers[v])/len(unions[mapping[v]]) for v in sample}
        info['afull'] = B2.account_afull_cpp(len(x), dim, 4, graphs,
                        [m['total_meta_bytes'] for m in metas], rt['routing_bytes'])
        info['bytes'] = info['afull']['total_bytes']
        routes[arm] = (rt, graphs, metas)
        del unions
    doc['arms']['UK'] = dict(graphs=[])
    save()
    for index, v in enumerate(sample):
        print(name, dim, 'version', index+1, v, flush=True)
        uk, _ = graph(vers[v], 'UK', v)

        def dedicated(q, ef, threads, ids, ds, nd, qs):
            R.run_uk_search_once(uk, x, q, ef, 10, ids, ds, nd, qs, threads)

        searches = {k:routed_search(lib,x,*route,v) for k,route in routes.items()}
        searches['UK'] = dedicated
        pool = scope['Q_by_month'][v][:500] if 'Q_by_month' in scope else scope['Q']
        q = np.ascontiguousarray(pool, dtype=np.float32)
        require(len(q)==len(gt[v])==split[v]['nq']>0, 'pool size')
        doc['per'][v] = timed_version(q,gt[v],searches,seeds[name,dim,v],index,a.threads)
        for arm, row in doc['per'][v].items():
            row['share'] = 1.0 if arm == 'UK' else shares[arm][v]
        lib.l3_graph_free(uk)
        save()
    for rt, graphs, metas in routes.values():
        B2.free_routing_table(rt)
        for gp,m in zip(graphs,metas):
            B2.free_meta(m)
            lib.l3_graph_free(gp)
    doc['complete'] = True
    save()
    print(name, dim, 'done', round(doc['elapsed_s'],1), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ref', type=Path, required=True, help='result of run_layouts.py with the 1.20 bound')
    p.add_argument('--data-root', required=True)
    p.add_argument('--splits-dir', required=True)
    p.add_argument('--graph-cache-dir', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--layouts', default='A2,D1,D2,MM,WDP')
    p.add_argument('--threads', type=int, default=32)
    run(p.parse_args())
