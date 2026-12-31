"""One set of graphs, three visibility encodings, the same ef. Without --ref it runs on a small synthetic history.
With --ref it takes the layout and the ef values from a result of run_layouts_full_pool.py.
"""
import argparse
import ctypes as C
import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ("bench", "src", "tests")]
import common as R
from common import B2
from run_layouts_full_pool import routed_search

ARMS = {"adaptive": None, "bitset": "dense", "packed": "twotier16"}


def measure(q, gt, searches, ef, index, threads, min_rep):
    n = len(q)
    buf = {a: (np.empty((n, 10), np.int32), np.empty((n, 10), np.float32),
               np.empty(n, np.uint64), np.empty(n, np.float64)) for a in searches}
    rows, first = {a: dict(ef=ef, ms=[]) for a in searches}, None
    cpus = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(cpus)})
    try:
        def once(a):
            searches[a](q, ef, 1, *buf[a])

        def check(a):
            got = (buf[a][0].tobytes(), buf[a][2].tobytes())
            assert got == first, "encodings must return the same ids and visit the same nodes"
        for a in searches:
            once(a)
            first = first or (buf[a][0].tobytes(), buf[a][2].tobytes())
            check(a)
        names = list(searches)
        for rep in range(6):
            k = (rep+index) % len(names)
            for a in names[k:]+names[:k]:
                rows[a]["ms"].append(R.time_loop_ms(lambda: once(a), n, min_rep_s=min_rep))
                check(a)
    finally:
        os.sched_setaffinity(0, cpus)
    ids, _, nd, _ = buf["adaptive"]
    for a in rows:
        rows[a]["ms_med"] = median(rows[a]["ms"])
        rows[a]["ratio"] = median(x/y for x, y in zip(rows[a]["ms"], rows["bitset"]["ms"]))
    return dict(arms=rows, recall=R.recall_at_k(ids, gt), ndist_med=float(np.median(nd)),
                ids=hashlib.sha256(first[0]).hexdigest())


def run(scope, spans, sample, efs, gts, threads, min_rep):
    lib, x, vers = B2.lib(), scope["X"], scope["vers"]
    spine, branches = ((scope["spine"], scope["branches_of"]) if "spine" in scope
                       else R.BS.decompose_dag(scope["name"], scope["order"], vers)[:2])
    unions, assigned, br, mapping = R.route_versions_to_spans(spans, spine, branches, vers)
    graphs, metas = [], {a: [] for a in ARMS}
    for i, gids in enumerate(unions):
        ix, gp, order, *_ = R.build_graph_cpp(x, gids, threads=threads)
        lib.l3_hnsw_free(ix)
        graphs.append(gp)
        base = B2.build_adaptive_meta(assigned[i], br[i], vers, order)
        for a, mode in ARMS.items():
            # A segment with one version needs no filter under any encoding.
            metas[a].append(base if a == "adaptive" or base["mode"] == "unfiltered" else
                            B2.build_adaptive_meta(assigned[i], br[i], vers, order, force_mode=mode))
    routes = {a: B2.build_routing_table_cpp(scope["order"], mapping, m) for a, m in metas.items()}
    n_union = len(np.unique(np.concatenate(unions)))
    doc = dict(spans=spans, segments=[], bytes={}, per={})
    for i in range(len(unions)):
        doc["segments"].append(dict(nodes=len(unions[i]), spine=len(assigned[i]), versions=metas["adaptive"][i]["n_versions"],
            mode=metas["adaptive"][i]["mode"], bytes={a: int(metas[a][i]["total_meta_bytes"]) for a in ARMS}))
    for a in ARMS:
        doc["bytes"][a] = B2.account_afull_cpp(n_union, scope["dim"], 4, graphs,
            [m["total_meta_bytes"] for m in metas[a]], routes[a]["routing_bytes"])
    q = np.ascontiguousarray(scope["Q"], np.float32)
    for j, v in enumerate(sample):
        searches = {a: routed_search(lib, x, routes[a], graphs, metas[a], v) for a in ARMS}
        doc["per"][v] = dict(measure(q, gts[v], searches, efs[v], j, threads, min_rep),
                             mode=metas["adaptive"][mapping[v]]["mode"], branch=v not in set(spine),
                             segment=int(mapping[v]))
        print(v[:40], doc["per"][v]["mode"], {a: round(r["ratio"], 3) for a, r in doc["per"][v]["arms"].items()}, flush=True)
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ref", type=Path)
    p.add_argument("--root", type=Path)
    a = p.parse_args()
    assert __debug__
    start = time.monotonic()
    if a.ref is None:
        from synthetic import fixture
        scope = fixture(True)
        sample = scope["order"][::9]
        gts = {v: R.DL.compute_exact_gt(scope["X"], scope["Q"], scope["vers"][v], k=10) for v in sample}
        doc = run(scope, [(0, 0), (1, 11), (12, 47)], sample, {v: 64 for v in sample}, gts, 3, .01)
    else:
        ref = json.loads(a.ref.read_text())
        scope = R.load_scope_R(str(a.root/"data"), ref["manifest"]["scope"], 384)
        sample = ref["sample"]
        split = R.get_or_create_qsplits("splits", scope, sample)
        gts = R.load_or_compute_gts(scope, sample, str(a.root/"gt_cache_R"))
        m = R.build_run_manifest("visibility", scope, split, sample, dict(threads=32, reps=6), gts)
        for k in ("data_fingerprint", "gt_fingerprint"):
            assert m[k] == ref["manifest"][k], (k, m[k], ref["manifest"][k])
        doc = run(scope, [tuple(s) for s in ref["arms"]["MM"]["spans"]], sample,
                  {v: ref["per"][v]["MM"]["ef"] for v in sample}, gts, 32, R.MIN_REP_S)
        doc["manifest"] = m
    doc.update(name=scope["name"], elapsed_s=time.monotonic()-start, complete=True)
    with gzip.open(str(a.out)+".tmp", "wt") as f:
        json.dump(doc, f)
    os.replace(str(a.out)+".tmp", a.out)
    print("saved", a.out, round(doc["elapsed_s"], 1), flush=True)


if __name__ == "__main__":
    main()
