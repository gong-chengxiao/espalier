"""Builds Rewind-HNSW over the spine of a history through baselines/shim_rewind.cc."""
import ctypes as C
from pathlib import Path
import signal
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / 'baselines'
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))
import common as R  # noqa: E402


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def replay(spine, vers):
    # Same sorted interval labels as the authors' driver, using dense GID lookup.
    ids = np.full(1 + max(int(np.max(vers[v])) for v in spine), -1, np.int32)
    gids, ops, ends = [], [], []
    prev = np.empty(0, np.int32)
    n = 0
    for v in spine:
        cur = vers[v]
        add = np.setdiff1d(cur, prev)
        delete = np.setdiff1d(prev, cur)
        require(np.all(ids[delete] >= 0) and np.all(ids[add] < 0), 'invalid interval')
        labels = np.arange(n, n + len(add), dtype=np.int64)
        ids[add] = labels
        ops.extend((labels, -1 - ids[delete].astype(np.int64)))
        ids[delete] = -1
        gids.append(add)
        n += len(add)
        ends.append((ends[-1] if ends else 0) + len(add) + len(delete))
        prev = cur
    return np.concatenate(gids).astype(np.int32), np.concatenate(ops), np.array(ends, np.int64)


def memory():
    R.malloc_trim_now()
    return R.read_rss_kb()[0] * 1024


def build_rewind(x, spine, vers, variant):
    lib = C.CDLL(str(BASELINES / 'shim_rewind.so'))
    p, i = C.c_void_p, C.c_int
    lib.rw_build_mode.argtypes = [p, p, i, p, p, i, i, i, i, i, p, i]
    lib.rw_build_mode.restype = p
    lib.rw_run_gid.argtypes = [p, p, i, i, i, i, i, p, p, p, p, p]
    lib.rw_alloc_bytes.argtypes = lib.rw_details.argtypes = [p, p]
    lib.rw_free.argtypes = [p]
    gids, ops, ends = replay(spine, vers)
    unique = len(np.unique(gids))
    secs = np.zeros(2)
    efc = 200 if variant == 'ef200' else 128
    before = memory()
    signal.alarm(3600)
    h = lib.rw_build_mode(x.ctypes.data, gids.ctypes.data, len(gids), ops.ctypes.data,
                          ends.ctypes.data, len(spine), x.shape[1], 16, efc, 32,
                          secs.ctypes.data, variant == 'stable')
    signal.alarm(0)
    require(h, 'failed Rewind build')
    counts = np.zeros(8, np.int64)
    details = np.zeros(6, np.int64)
    lib.rw_alloc_bytes(h, counts.ctypes.data)
    lib.rw_details(h, details.ctypes.data)
    growth = memory() - before
    parts = dict(zip(('level0', 'upper', 'history', 'meta', 'scratch', 'total_bytes',
                      'nodes', 'deltas'), counts.tolist()))
    parts.update(zip(('fixed', 'label_map', 'label_locks', 'link_locks', 'gid_map', 'pool_size'),
                     details.tolist()))
    require(len(gids) == parts['nodes'], 'wrong physical node count')
    parts.update(labels=len(gids), unique=unique, deleted=len(ops)-len(gids),
                 efc=efc, build_seconds=secs.tolist(), rss_growth=growth,
                 rss_ok=growth > 0 and abs(parts['total_bytes'] + parts['scratch'] - growth) <= .15 * growth)
    return lib, h, parts
